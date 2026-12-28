# Architecture

`hrr` is a single-crate Rust library with a thin `clap` CLI. Phases 1–4 (ingestion, BM25, Qwen3 embeddings, exact vector search, weighted hybrid ranking, and evaluation) are implemented. Immutable generation publication (Phase 5) and the `axum` HTTP server (Phase 6) are planned.

See [SPEC.md](SPEC.md) for the full design and roadmap, [CONTEXT.md](CONTEXT.md) for terminology, [BENCHMARKS.md](BENCHMARKS.md) for hardware measurements, and [EXPERIMENTS.md](EXPERIMENTS.md) for Phase 4 tuning results.

## 1. High-level overview

Everything flows through three pipelines backed by three local stores under `--data-dir` (default `.hrr/`):

1. **Ingestion pipeline** parses Markdown and plain text, chunks passages with the pinned BGE tokenizer, and writes original bytes + chunk metadata to `corpus.sqlite3`.
2. **Index build pipelines** derive the Tantivy keyword index (`keyword-index/`, built automatically on ingest/search/eval when stale) and the vector snapshot (`vectors/`, built explicitly via `hrr build-vectors` with `--features embeddings`).
3. **Query and eval pipelines** apply mandatory tenant and optional source filters before scoring, fuse candidate lists with weighted RRF (or optional min-max convex combination), rerank with Nemotron, deduplicate exact text, and pack whole passages into a token budget.

```mermaid
flowchart TD
    subgraph Interfaces["Interfaces"]
        CLI["hrr CLI (clap)"]
        HTTP["axum HTTP (Phase 6, planned)"]
    end

    subgraph Core["Library (src/)"]
        Ingest["1. Ingestion & Chunking"]
        Search["2. Search & Hybrid Fusion"]
        Eval["3. Evaluation Harness"]
    end

    subgraph Stores["Local Data Directory (.hrr/)"]
        DB["corpus.sqlite3 (source of truth)"]
        Tantivy["keyword-index/ (Tantivy BM25)"]
        Vectors["vectors/ (vectors.f32 + vector-map.sqlite3)"]
    end

    CLI --> Ingest
    CLI --> Search
    CLI --> Eval
    HTTP -.-> Search

    Ingest --> DB
    DB -->|"auto-rebuild on stale fingerprint"| Tantivy
    DB -->|"hrr build-vectors (embeddings)"| Vectors

    Search --> Tantivy
    Search --> Vectors
    Search -->|"verify fingerprint & load text"| DB

    Eval --> Search
    Eval -->|"evidence spans & ideal grades"| DB
```

**Design rules across the whole system:**
- `corpus.sqlite3` is the single source of truth for original UTF-8 text, revisions, and byte ranges `[start, end)`.
- Derived indexes store a BLAKE3 fingerprint so stale reads fail closed or trigger a verified rebuild.
- Tenant isolation and optional source filtering happen inside every retrieval path *before* top-`k` selection.
- Search output resolves back to original document bytes, never to generated context prefixes.

## 2. Crate and module layout

The binary delegates directly to the library. Feature-gated modules (`embeddings`) stay isolated so the default build runs ingestion, BM25 search, and keyword evaluation without ONNX Runtime.

```mermaid
flowchart LR
    Main["src/main.rs"] --> CLI["src/cli.rs"]
    CLI --> CLIArgs["args.rs / output.rs"]
    CLI --> CLIE["vector.rs / hybrid.rs *"]

    CLI --> Lib["src/lib.rs"]
    Lib --> Ingest["src/ingest.rs"]
    Lib --> Corpus["src/corpus.rs"]
    Lib --> Search["src/search.rs"]
    Lib --> Eval["src/eval.rs"]

    Ingest --> IMods["discovery.rs / files.rs / parsing.rs / chunking.rs / context.rs"]
    IMods --> Scaff["parsing/scaffolding.rs"]
    Corpus --> CRead["corpus/read.rs"]
    Search --> KW["keyword.rs + bm25.rs + decompose.rs"]
    Search --> Vec["vector.rs + build.rs * + embedding.rs *"]
    Search --> Fusion["fusion.rs + hybrid.rs * + reranker.rs * + packing.rs *"]
    Eval --> EMods["vector.rs * + hybrid.rs *"]
```

`*` Compiled only with `--features embeddings`.

| Layer | Responsibility | Key files |
|---|---|---|
| Binary & CLI | Argument parsing, exit codes, plain-text / JSON formatting | [src/main.rs](../src/main.rs), [src/cli.rs](../src/cli.rs), [src/cli/args.rs](../src/cli/args.rs), [src/cli/output.rs](../src/cli/output.rs), [src/cli/vector.rs](../src/cli/vector.rs), [src/cli/hybrid.rs](../src/cli/hybrid.rs) |
| Ingestion | Source scanning, file integrity checks, structure parsing, scaffolding detection, token-bounded chunking and cached labels | [src/ingest.rs](../src/ingest.rs), [src/ingest/discovery.rs](../src/ingest/discovery.rs), [src/ingest/files.rs](../src/ingest/files.rs), [src/ingest/parsing.rs](../src/ingest/parsing.rs), [src/ingest/parsing/scaffolding.rs](../src/ingest/parsing/scaffolding.rs), [src/ingest/chunking.rs](../src/ingest/chunking.rs), [src/ingest/context.rs](../src/ingest/context.rs) |
| Corpus store | SQLite schema, `corpus_settings` binding, BLAKE3 fingerprinting, occurrence text lookup | [src/corpus.rs](../src/corpus.rs), [src/corpus/read.rs](../src/corpus/read.rs) |
| Retrieval | Tantivy BM25 + reference scorer, exact vector store + Qwen3 ONNX encoder, weighted RRF + optional min-max convex fusion, Nemotron reranking, dedup and packing | [src/search.rs](../src/search.rs), [src/search/keyword.rs](../src/search/keyword.rs), [src/search/keyword/bm25.rs](../src/search/keyword/bm25.rs), [src/search/keyword/decompose.rs](../src/search/keyword/decompose.rs), [src/search/vector.rs](../src/search/vector.rs), [src/search/vector/build.rs](../src/search/vector/build.rs), [src/search/vector/embedding.rs](../src/search/vector/embedding.rs), [src/search/vector/embedding/device.rs](../src/search/vector/embedding/device.rs), [src/search/fusion.rs](../src/search/fusion.rs), [src/search/hybrid.rs](../src/search/hybrid.rs), [src/search/reranker.rs](../src/search/reranker.rs), [src/search/hybrid/packing.rs](../src/search/hybrid/packing.rs) |
| Evaluation | Question loading/validation, Recall@5, Hit@5, MRR, nDCG@5, raw vs. packed hybrid comparison | [src/eval.rs](../src/eval.rs), [src/eval/vector.rs](../src/eval/vector.rs), [src/eval/hybrid.rs](../src/eval/hybrid.rs) |

## 3. Data and freshness model

Each data directory binds one incompatible indexing configuration (via `corpus_settings`, such as `keyword_context`, defaulting to `true` for legacy corpora without the table). Both derived indexes verify against `corpus.sqlite3` using BLAKE3 fingerprints:

| Store | Location | Contents | Freshness guard |
|---|---|---|---|
| Corpus DB | `corpus.sqlite3` | Documents, original UTF-8 bytes, BLAKE3 revisions, chunk rows, `corpus_settings` | Authoritative SQLite transactions |
| Keyword index | `keyword-index/` | Tantivy segments (lowercased simple tokenizer, numbers preserved) | `keyword-index/corpus.blake3` + `keyword-index.lock` (`flock`) + Linux `RENAME_EXCHANGE` |
| Vector snapshot | `vectors/` (or `--snapshot`) | Contiguous little-endian 1,024-d `f32` rows (`vectors.f32`) + row map (`vector-map.sqlite3`) | Corpus + encoder fingerprint checked in the same SQLite read as passage resolution |

> Note: Copied data directories without `keyword-index.lock` need a writable parent directory so the lock file can be created.

## 4. Pipeline deep dives

### 4.1 Ingestion (Phase 1)

Ingestion imports one `(tenant, source, root)` in a single `Immediate` SQLite transaction. One coordinator thread scans and sorts relative paths, reads bounded batches (flushing before crossing 64 files or 16 MiB; oversized single files run alone), and compares each file's BLAKE3 revision and versioned chunking config hash before dispatching any work, so unchanged documents skip parsing and tokenization entirely. Changed files run through a bounded worker pool (up to 8 threads sharing one immutable `tokenizers::Tokenizer` with sequential per-worker tokenization and no nested Rayon pools) that isolates per-file errors. The coordinator writes results in deterministic sorted path order, frees batch buffers before the next batch, verifies the source root still matches, commits SQLite, and rebuilds Tantivy `v3` once afterward. Chunking, context labels, Tantivy BM25 `v3`, and vector builds share one canonical scaffolding-stripped body path (`CachedDocScaffolding`). If a file changes mid-read or the source root moves, the transaction rolls back.

```mermaid
flowchart TD
    Scan["Scan source root (sorted .md/.txt, skip symlinks & .git)"] --> Tx["Begin Immediate SQLite tx & bind canonical root"]
    Tx --> Batch["Read bounded batch (64 files / 16 MiB)"]
    Batch --> Check{"Revision + config hash unchanged?"}

    Check -->|Yes| Skip["Count unchanged, skip parse/tokenize"]
    Check -->|No| Pool["Bounded worker pool (shared Tokenizer): parse & section-plan"]
    Batch -->|File error| Retain["Report failure, keep prior revision"]
    Batch -->|Changed mid-read| Abort["Abort & roll back"]

    Pool -->|Prepared chunks| Write["Coordinator writes in sorted path order"]
    Pool -->|Per-file error| Retain
    Pool -->|Missing/invalid label| Abort

    Skip --> Next{"More batches?"}
    Write --> Next
    Retain --> Next
    Next -->|Yes| Batch
    Next -->|No| Verify["Verify root still matches & commit tx"]
    Verify --> Index["Rebuild Tantivy v3 index once"]
```

### 4.2 Parsing and chunking

The parser keeps introductory prose, headings, and following code examples as separate byte ranges. [scaffolding.rs](../src/ingest/parsing/scaffolding.rs) identifies leading YAML frontmatter and narrow HTML scaffolding (complete comments, empty `id` anchors, bare `<dl>`, `</dl>`, `</Listing>` wrappers). Scaffolding is filtered *before* section planning, trimmed from chunk edges, and excluded from index text assembly and token budgeting while keeping contiguous original UTF-8 ranges for citations.

Default settings: `512` max tokens (`CHUNKER_VERSION = 5`, including trimmed context prefix capped at 25% and special tokens), `0` overlap, and heading context indexed for **both BM25 and vectors** (`--no-keyword-context` opts BM25 out).

With `--context-labels`, the [context module](../src/ingest/context.rs) applies frozen labels after 464-token base chunking. It stores the accepted label with the heading context in `context_prefix`, recounts the full input against 512 tokens, and updates both input hashes before writing a chunk. The optional `chunk_questions` rows share the chunk’s tenant, source, revision, path and index. They cascade on deletion. Questions affect vector freshness and labels affect keyword freshness. [Local generation](../scripts/generate-context-labels.py) runs separately from the SQLite write transaction.

```mermaid
flowchart LR
    Doc["Original Markdown / text"] --> Parse["Parser: title, headings, block ranges, scaffolding"]
    Parse --> Filter["Pre-plan filter: drop/trim HTML scaffolding"]
    Filter --> Plan["Section planner: cache prefixes, bundle intro + code, include local heading in chunk 1"]
    Plan --> Split{"Oversized block?"}
    Split -->|No| Batch["Sequential encode_batch_serial check + overflow repair"]
    Split -->|Yes| Bal["Balanced split (ceil(tokens / usable_budget)): sentences or blank-lines/lines/UTF-8 tokens"]
    Bal --> Batch
    Batch --> Cite["Citation: revision, full heading path, contiguous range"]
    Batch --> Input["Heading and passage"]
    Input --> Keyword["BM25 with optional search label"]
    Input --> Vector["Passage vector and optional three question vectors"]
```

### 4.3 Keyword search (Phase 2)

Ingest and the CLI search and evaluation paths rebuild the Tantivy index under the publication lock when the format or corpus fingerprint is stale. The builder reads the fitted label and heading context from the stored prefix. It distinguishes contextual ingestion using the document configuration and input hash, which also preserves headings containing line breaks. The query applies mandatory tenant and optional source restrictions as zero-score filters. A single Tantivy query sums the passage field score, including heading context when enabled, and `0.25` times the separate label field score.

```mermaid
flowchart LR
    DB["corpus.sqlite3 (read snapshot)"] --> FP["Compute corpus BLAKE3 fingerprint"]
    FP --> Check{"Current index format and corpus fingerprint?"}
    Check -->|No| Rebuild["Lock, stage Tantivy index, verify, RENAME_EXCHANGE"]
    Check -->|Yes| Open["Open pinned ReloadPolicy::Manual reader"]
    Rebuild --> Open
    Open --> Filter["Apply mandatory tenant + optional source filter"]
    Filter --> Rank["Score BM25 (body + 0.75 × heading_context + 0.25 × label)"]
```

Standalone BM25 uses Tantivy index format `3:`, storing body (+ code language) in `index_text`, headings in a separate `heading_context` field (separate `avgdl` and `df`, default weight `0.75`), and optional context labels in `search_label` (default weight `0.25`). By default, all terms use weight `1.0` (`bm25_function_word_weight` remains opt-in for experiments). Clearly separable multi-intent queries are automatically split by `src/search/keyword/decompose.rs` (up to 4 subqueries, preserving shared topic/context and bailing out on comparisons, lists, quotes/code, and orphan pronouns) and merged with xQuAD-inspired greedy selection (`lambda = 0.7`, `gamma = 0.8`) anchored on the original query. Each list is max-normalized independently and filtered by the same tenant and source scope. Hybrid retrieval continues to call single-query BM25 (`KeywordSearchOptions::baseline()`, using the same `heading_context` field weight without splitting).

For standalone BM25, `--explain` opens a pinned (`ReloadPolicy::Manual`) snapshot (rebuilding if missing or stale), ranks and scores each analyzed term against the returned documents with the same Tantivy `Searcher`, and verifies the pinned fingerprint inside the read-only SQLite transaction that loads passage text and indexing metadata. Concurrent corpus changes fail clearly with a stale-snapshot error. The `heading_context` and `search_label` contributions already include their weights.

### 4.4 Embeddings and vector search (Phase 3)

With `--features embeddings`, `QwenPassageEncoder` loads the pinned `tokenizer.json` and ONNX export via `ort`. The encoder uses Qwen3-Embedding-0.6B with its own tokenizer and a 1,024-token input limit. The WordPiece tokenizer used in chunking and context packing stays independent. The [setup script](../scripts/setup-assets.sh) prepares a graph that returns only the final token vector per input. See the [inference contract](SPEC.md#local-inference).

```mermaid
flowchart TD
    subgraph Encode["Qwen3 Encoding (ort)"]
        Passages["Passage batch"] --> Tok["Tokenize with special tokens & validate length"]
        Query["Single query"] --> Instr["Prepend Qwen3 retrieval instruction"]
        Instr --> Tok
        Tok --> Pad["Left-pad and build IDs, masks and positions"]
        Pad --> Run["Run ONNX model (CPU or CUDA)"]
        Run --> Pool["Last-token pooling (EOS) + L2 normalize (1,024-d)"]
    end

    subgraph Device["Execution Provider Selection"]
        Choice["--device"] -->|cpu| CPU["CPU session"]
        Choice -->|cuda / auto| Warm["Profile synthetic warm-up"]
        Warm -->|CUDA kernels ran| GPU["CUDA session"]
        Warm -->|Unavailable in auto| CPU
        GPU -->|OOM: halve batch down to 1| CPU
    end
```

`hrr build-vectors` streams chunks from one SQLite read transaction, groups similar byte lengths within bounded windows, embeds context + passage text in batches of 8 by default, and writes a fresh `vectors.f32` and `vector-map.sqlite3`. Search loads and validates rows, filters eligible tenant/source occurrences *before* scoring, computes dot products on CPU (cosine similarity for unit vectors), and keeps the top 50 in a bounded heap.

```mermaid
flowchart LR
    SQL["SQLite chunks (1 read tx)"] --> Batch["Embed in batches"]
    Batch --> Snap["Write vectors.f32 + vector-map.sqlite3"]
    Snap --> Load["Load & validate finite 1,024-d rows"]
    Load --> Scope["Filter tenant & optional sources"]
    QVec["Query vector"] --> Dot["CPU dot product over eligible rows"]
    Scope --> Dot
    Dot --> Best["Maximum score per occurrence"]
    Best --> Top["Bounded heap (top 50)"]
    Top --> Res["Verify fingerprint & load original bytes"]
```

For question-enriched chunks the mapping stores the first row and three question texts. The heading and passage vector excludes the BM25 label. Three consecutive question vectors follow it. The highest score wins before top-50 selection. For standalone vector search, `--explain` identifies the winning question when applicable, loads passage metadata alongside the text and reports how far each similarity falls below the best match. A small gap means the model scored two passages similarly. It says nothing about whether either contains the answer.

### 4.5 Hybrid ranking and packing (Phase 4)

Hybrid search runs BM25 and exact vector search independently under the same scope, merges candidates by chunk occurrence ID using weighted RRF by default (`weight / (k + rank)`, default `k = 60`, weights `1.0`) or `--fusion minmax` (`alpha * norm(bm25) + (1 - alpha) * norm(vector)`, default `alpha = 0.5`), verifies both indexes against one corpus read, reranks the first 20 fused candidates with Nemotron (override with `--rerank-depth`), deduplicates identical passage text while retaining all citations, and packs whole passages into `--budget` (default `1024`, skipping any passage that does not fit).

```mermaid
flowchart TD
    Q["Query (one tenant, optional sources)"] --> KW["BM25 (top 50)"]
    Q --> Vec["Embed query + exact vector search (top 50)"]
    KW --> Fuse["RRF (or min-max convex) by occurrence ID"]
    Vec --> Fuse
    Fuse --> Verify["Verify both fingerprints & load passage bytes"]
    Verify --> Rerank["Nemotron reranking (top 20 by default)"]
    Rerank --> Group["Deduplicate exact text, retain all citations"]
    Group --> Pack["Pack whole passages into --budget tokens"]
```

Hybrid search and eval require `--features embeddings`. Nemotron scores the query and each original passage as a single sequence using NVIDIA's `question:{query} \n \n passage:{text}` template. The Nemotron tokenizer caps the combined input at 1,024 tokens. The model processes similar lengths together in left-padded batches of up to two, longest first. The scorer maps the logits back to the original occurrences and stably sorts only the requested prefix. The chunking tokenizer counts packed context tokens.

[Asset setup](../scripts/setup-reranker.py) keeps the tokenizer, FP32 graph and external weights under `${XDG_DATA_HOME:-$HOME/.local/share}/hrr/models/llama-nemotron-rerank-1b-v2/`. The CUDA graph uses FP16 embedding and projection weights with FP32 attention, normalization, pooling and scoring. The reranker limits its CUDA memory arena to 3,840 MiB. Other GPU allocations, including Qwen3 and the CUDA runtime, are separate. The Rust loader verifies each artifact by BLAKE3 and profiles a synthetic CUDA warm-up before processing real text.

### 4.6 Evaluation harness (Phases 2–4)

`hrr eval` hashes and parses `questions.jsonl` once, reads evidence documents, corpus fingerprints, and ideal DCG grades from one short SQLite snapshot, then runs the requested retrieval modes against pinned readers. Hybrid evaluation scores both the reranked list before packing and the deduplicated, budget-packed output to track evidence requirements lost or gained during packing. Each requirement is a single span or a group of interchangeable spans. Coverage combines same-revision citations across whitespace and parser-recognized Markdown scaffolding.

```mermaid
flowchart LR
    Inputs["questions.jsonl + SQLite grades & fingerprints"] --> BM25["BM25"]
    Inputs --> Vec["Vector (CPU/CUDA query embed + CPU score)"]
    BM25 --> Metrics["Metrics: Recall@5, Hit@5, MRR, nDCG@5"]
    Vec --> Metrics
    BM25 --> Fuse["Hybrid fusion (raw)"]
    Vec --> Fuse
    Fuse --> Rank["Nemotron reranking"]
    Rank --> Metrics
    Rank --> Pack["Dedup & token pack"]
    Pack --> Metrics
    Metrics --> Out["Text / JSON report + latency & duplicate_slots"]
```

The [isolated Cargo evaluation](SPEC.md#isolated-cargo-evaluation) and its [harder multi-fact tier](SPEC.md#harder-multi-fact-tier) build temporary indexes and read raw rankings from this same JSON report. Their Python runners score required facts (and merge arms in the hard tier) separately from the CLI’s span metrics.

## 5. Planned architecture (Phases 5–6)

These components are specified in [SPEC.md](SPEC.md) but not yet implemented:

- **Phase 5 — Updates & recovery:** Incremental ingestion with tenant-local embedding reuse, `hrr sync` for safe deletion after a complete scan, immutable generation directories switched via a WAL SQLite catalog commit, and lock-guarded cleanup of unreferenced generations.
- **Phase 6 — Serving & scale:** Single-process `axum` HTTP server (`POST /v1/search`, `GET /health`, `GET /ready`) sharing the same library calls with bounded `spawn_blocking` concurrency, structured tracing (no query/document text in logs), and 100k–1M chunk benchmarks.
