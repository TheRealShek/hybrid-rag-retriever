# Hybrid RAG retriever

Given a question, a tenant and a token budget, `hrr` returns ranked passages from that tenant’s documents. Each passage points back to its source. The caller decides how to answer the question.

This is the implementation plan. See the [glossary](CONTEXT.md) for terminology and the [architecture diagrams](ARCHITECTURE.md) for walkthroughs. Numeric tuning defaults are starting points for experiments. Record changes alongside the baseline that motivated them.

## What we want to learn

Suppose someone searches for `E0382`. Someone else asks why they can’t use a value after passing it to a function. Both may need the same passage. Can we find it both ways? If combining the rankings pushes that passage out of the top five, can we explain why?

We’ll spend roughly 60% of the project on retrieval and 40% on operating it reliably. A useful result is knowing which questions each method handles well, what it costs and how it fails. Hybrid search can lose a comparison.

## Workload and deployment

Start with a few thousand chunks from real technical documentation. Use the Rust Book, Cargo Book and Rust Reference as the reference workload. The engine accepts Markdown and plain text without relying on Rust-specific conventions.

Target 100,000 chunks on one Linux machine with local storage. Stress-test at one million. These are experiment sizes, not measured capacity. At 1,024 dimensions, one million vectors of 32-bit floats take 4.096 GB before text, indexes, model weights or concurrent updates.

A Rust library owns ingestion, search and evaluation. Build the `hrr` CLI with clap first. Add an axum HTTP service in a single process once the library works. Both interfaces use the same retrieval code.

## Workspaces and sources

Start with two engineering workspaces. Both contain the Rust Book. Give one the Rust Reference and the other Tokio documentation so we can test overlapping and exclusive material.

Each workspace represents one tenant. The engine accepts an opaque `tenant_id` from a trusted caller. The caller checks authorization before invoking the engine. Multiple applications can use the same workspace.

Use shared indexes. Every search covers exactly one tenant and optionally a subset of its sources. Apply both restrictions in each retrieval path before selecting candidates. A source filter can only narrow the tenant scope.

Test that updating or deleting the Rust Book in one workspace leaves the other copy intact. Data isolation is required. Measure ranking and latency separately by growing one workspace while repeating fixed queries in the other. Shared BM25 statistics and resource contention may affect those results.

## Ingestion

Each source initially maps to a local directory. Identify a document by tenant, source and normalized relative path. Editing preserves identity. A rename creates a new document and leaves the old path for synchronization to remove.

- `hrr ingest` adds and updates discovered documents. It leaves missing paths alone.
- `hrr sync` also removes missing paths within that source after a complete directory scan. An incomplete scan never authorizes deletion.

If a listed file fails to parse, report the failure and retain its last published version if one exists. Publish successful changes together in one atomic update. A failed file with no prior version stays out of search.

Bind each source ID to its canonical root on first successful import. Reject a different root for that ID. Walk regular UTF-8 `.md` and `.txt` files recursively in relative path order, skipping symlinks and `.git`. Keep case and use slash-separated relative paths. Reject paths outside the root. Keep the data directory outside source trees. Use a separate data directory for each incompatible indexing configuration and ingest every source into it before switching.

Abort publication if the root is unavailable, traversal fails or files change during a read. A complete scan can still see an empty mount. Require `sync --allow-empty` before removing the last documents from a previously populated source. Report additions, updates, unchanged files, deletions and per-file failures. A file that cannot be read or decoded retains its previous version under the same rules as a parse failure.

### Processing a document

1. Parse documents and split them into chunks using document structure. Keep the original text and its source location.
2. Extract the document title and enclosing headings where available. Build index text separately for keyword and vector search so we can test context independently.
3. Hash chunk content with BLAKE3. Compare the inputs to each indexing step with the last successful run. Reuse unchanged work.
4. Embed all indexed passages locally with Qwen3-Embedding-0.6B on each snapshot build. Store metadata in SQLite through rusqlite, keyword entries in Tantivy and vectors in our own exact search store.
5. Publish the updated corpus only when all three stores agree. Searches already in progress continue to use one consistent version.

Store original UTF-8 bytes and half-open byte ranges `[start, end)` for citations and labels. Use the file hash as its revision. Identify a chunk occurrence by tenant, source, relative path, revision and range. Keep generated prefixes separate from original ranges. Hash length-delimited inputs and version the parser, chunker, context policy, tokenizer and model settings so cache keys change with behavior.

### Chunk boundaries

Use [pulldown-cmark’s offset iterator](https://docs.rs/pulldown-cmark/latest/pulldown_cmark/struct.Parser.html#method.into_offset_iter) for Markdown headings, paragraphs, lists and code blocks. Treat blank lines as paragraph breaks in plain text. Prefer the first level-one heading for the title, otherwise use the filename. Preserve code and punctuation in the original text.

Use [Hugging Face tokenizers](https://docs.rs/tokenizers/latest/tokenizers/fn.from_file.html) with the tracked WordPiece `tokenizer.json` for chunking and packing. Disable automatic truncation. Count each assembled input again after splitting. Use tokenizer offsets on valid UTF-8 boundaries for hard splits. Reserve at most 25% of the chunk limit for context, trimming even the nearest heading if necessary. Avoid repeating the title.

**Current default:** structure-aware, section-planned chunking (`CHUNKER_VERSION = 5`) with `512` max tokens (including title, heading path, and special tokens), `0` overlap, and heading context indexed for both BM25 and vectors (pass `--no-keyword-context` for body-only BM25). Legacy data directories created without `corpus_settings` also default to `keyword_context = true`. Historical ablation comparisons (including the earlier `256`-token + both-index baseline and Phase 4's vector-only heading-context ablation) live in [EXPERIMENTS.md](EXPERIMENTS.md).

Section planning runs per heading/rule-delimited section after filtering parser-confirmed HTML scaffolding spans (edge-trimmed from contiguous citation ranges and excluded from index text assembly and token budgeting):

- Context prefixes are cached per `heading_path` and capped at 25% of `max_tokens`.
- Fitting code blocks are bundled with their immediately preceding intro paragraph (including inside oversized lists and blockquotes, preserving any intervening nested headings or content). Trailing `outro` bundling is disabled because ablation showed it hurt `dev` Recall@5 (`-2.69 pp`) and nDCG@5 (`-0.47 pp`). Standalone pre-heading `r[...]` rule markers carry forward to their following heading (emitting separately if the heading+body does not fit or has no body), and tiny (`< 36`-token) trailing prose remarks merge into the preceding chunk without swallowing separate code blocks.
- When possible, chunk 1 includes the literal local heading bytes inside its body range while keeping the full `heading_path` in `context_prefix` (still deduplicating matching document title occurrences). Keeping the full `heading_context` on chunk 1 prevents BM25 `v3`'s boosted (`0.75`) `heading_context` field from starving chunk 1 behind chunks 2+ in the same section.
- Oversized prose and code blocks split around balanced `ceil(tokens / usable_budget)` targets (sentence boundaries for prose; blank-line breaks, then line boundaries, then UTF-8-safe token offsets for code, keeping opening fences on fragment 1, `code_language` labels on continuations, and rebalancing closing-fence tails). Optional `--overlap-tokens` applies to consecutive prose chunks only and never crosses code blocks (including unlabeled oversized code fragments).
- A single sequential `encode_batch_serial` pass verifies every assembled input (including context, language labels, and special tokens) and repairs any non-additive boundary-merge overflow so the `max_tokens` ceiling is never exceeded.

Ingestion scans and sorts relative paths on one coordinator thread, reads bounded batches (flushing before crossing 64 files or 16 MiB; oversized single files run alone), skips unchanged documents by BLAKE3 revision and config hash before dispatching parse/tokenize work, processes changed files in a bounded worker pool (up to 8 threads sharing one immutable `tokenizers::Tokenizer` using sequential per-worker tokenization to avoid nested Rayon pools, with per-file error isolation), writes SQLite in deterministic sorted path order inside one `Immediate` transaction, and frees batch buffers before the next batch. Tantivy `v3` rebuilds once after commit (accepting both canonical and legacy raw-text hashes so older databases never misclassify headings as search labels). Chunking, `Chunk::index_text()` (preserving plain-text literals via `has_scaffolding`), context labels, Tantivy BM25 `v3`, BM25 `--explain`, and vector snapshot builds (`hrr-vector-v3`) all share the same canonical scaffolding-stripped body text (`CachedDocScaffolding`).

When space is tight, preserve the nearest heading first and shorten the rest of the indexed path. Keep the full path for citations.

Split oversized code blocks between lines. Keep the language label on each fragment and count it toward the token limit (default 512 tokens). Split a line at a token boundary only if it cannot fit in a fresh fragment after accounting for context and the label.

Use fixed-size chunks as a comparison. Later, consider semantic chunking with the existing embedding model to detect topic changes. Compare retrieval quality and ingestion time against the structure-aware default before adopting it.

### Deferred cleanup notes

- **Embedded HTML comments next to prose or directives:** Kept in Phase 1 so passages and citations stay unchanged; revisit in Phase 4 by comparing stripped vs. raw index text with frozen ranges.
- **Rust Reference `r[...]` rule markers:** Kept in Phase 1 because users search by rule ID and markers can precede headings or paragraphs; revisit in Phase 4 by attaching IDs as metadata and evaluating exact-ID queries.
- **`.md` filename fallback on H2/H3-first chapters:** Kept in Phase 1 to follow the H1-or-filename rule above; revisit in Phase 4 by comparing filename stems or heading-only prefixes with frozen ranges.
- **Lone `|` table delimiter (`appendix-02-operators.md`):** Deferred because a global lone-pipe filter risks erasing real punctuation or code; revisit if a table-aware splitter is added for table-heavy docs.

### What counts as a change?

| Input | Expected behavior |
|---|---|
| Same files and settings | No duplicate results, re-embedding or new searchable version |
| Document shrinks from ten chunks to eight | The two obsolete chunks disappear when the update becomes visible |
| Heading changes but the passage stays the same | Refresh every index input that includes the changed heading |
| Same passage appears in two documents or tenants | Preserve both source associations and their tenant boundaries |
| Model or chunking settings change | Recompute affected outputs and keep incompatible vectors out of the same search |
| Ingestion crashes before publication | The previous version remains searchable after restart |

Reuse embeddings only within a tenant when the complete embedding input, model revision and preprocessing settings match. Keep each occurrence linked to its own source location even when several occurrences share an embedding.

### Contextual ingestion

A passage saying “the value is dropped when the last owner goes away” may never mention `Rc<T>`. If the heading names `Rc<T>`, include that heading in the index text. Return the original passage with its source. Count the prefix against the embedding model’s input limit.

Use `--context-labels` with a cache generated from the same 464-token base chunks. Local Ollama runs `qwen3.5:4b` on one passage at a time, producing a short BM25 label and three standalone questions in one structured response. The generator retries malformed output and resumes matching cache rows for the same model and prompt recipe.

BM25 indexes the original body, headings and fitted label in separate fields. It never indexes the questions. The label is trimmed at word boundaries to fit a 512-token WordPiece budget including the heading, body and code framing. Ingest rejects missing labels and labels that cannot fit.

With `questions`, vector indexing embeds the heading and passage together without the label, then each question separately without a query instruction. The highest of the four cosine scores gives the passage one rank. Ties favor the passage, then the earlier question. Legacy label-only records keep one vector with the label prepended. Reranking, packing and citations use the original text.

Rebuild the one-book test index in a fresh data directory after [asset setup](../README.md#vector-and-hybrid-search). Keep the generated JSONL for offline ingestion.

```bash
source "${XDG_DATA_HOME:-$HOME/.local/share}/hrr/env.sh"
cargo build --release --locked --features embeddings
target/release/hrr --data-dir .hrr/context-base ingest corpora/rust-lang-book --tenant workspace-a --source rust-book --max-tokens 464
ollama pull qwen3.5:4b
python3 scripts/generate-context-labels.py --db .hrr/context-base/corpus.sqlite3 --out .hrr/rust-book/labels.jsonl
target/release/hrr --data-dir .hrr/rust-book ingest corpora/rust-lang-book --tenant workspace-a --source rust-book --context-labels .hrr/rust-book/labels.jsonl
target/release/hrr --data-dir .hrr/rust-book build-vectors --device auto
```

Each JSONL row carries `source_id`, `relative_path`, `start_byte`, `end_byte`, `content_hash` (hex BLAKE3 of the body), `heading` (the full heading path joined with ` > `, or the base prefix for headingless text), a single-line `label`, and optionally `questions` (three distinct single-line questions in beginner, technical and practical order). Identical prompt inputs can share a label across tenants. Label and question changes invalidate the document’s ingest configuration. With question triples, a label change affects only keyword freshness and a question change affects only vector freshness. Corpus fingerprints reflect the final rendered text. BM25 index freshness also checks the index format, so a single-field index rebuilds automatically from SQLite on the next CLI ingest, BM25 or hybrid search, or evaluation that uses BM25. For corpus-wide comparisons, use a separate data directory and pass the cache on each scope’s ingest.

The [full-corpus benchmark](EXPERIMENTS.md#cached-llm-search-labels) compares matched boundaries and the 512-token heading-only default.

## Storage and publication

### Current storage (Phases 1–4)

Use one local data directory per indexing configuration. A `corpus_settings` table binds per-directory indexing settings (such as `keyword_context`, defaulting to `true` for legacy corpora without the table) and rejects mixed settings in the same data directory.

Vectors are stored as contiguous little-endian 1,024-element `f32` rows in `vectors.f32`, with a separate SQLite occurrence mapping (`vector-map.sqlite3`) holding tenant IDs, source IDs, and chunk locations in a fresh directory (`vectors/` by default). The library accepts already-computed embeddings or streams chunks from one SQLite read transaction to build a snapshot in bounded batches. Search loads rows and eligible references per tenant/source into memory, fetches original passage text only for selected results, and rejects invalid offsets, wrong dimensions, missing references, and non-finite values. Both `hrr search` and `hrr eval` verify the snapshot’s corpus + encoder fingerprint against the same SQLite read used to load passages or evidence labels.

### Planned publication model (Phase 5)

A small SQLite catalog will record active and previous generation IDs. Each generation will be an immutable directory containing its own SQLite metadata and original text, Tantivy index, vector file, and manifest (schema/config versions, model identity, counts, file sizes, and checksums).

#### Publishing an update (Phase 5, planned)

1. Take an exclusive writer file lock for the data directory. Reject a second writer as busy. Read the active generation and stage changes under a fresh ID. Skip publication when nothing changed.
2. Reuse unchanged text and embeddings, including those from untouched sources and tenants. Build a complete new snapshot and rebuild Tantivy from its entries. This costs extra disk space and indexing time on each changed run. Measure both before optimizing. A model or preprocessing change that affects every vector requires a complete compatible rebuild. Abort if any required input cannot be rebuilt.
3. Commit and close the staged databases and index. Reopen and validate checksums, counts and occurrence mappings across all stores. Flush files and directories to disk, including the [parent directory](https://man7.org/linux/man-pages/man2/fsync.2.html).
4. Under a short exclusive publication lock, switch the active and previous IDs in one [SQLite transaction](https://www.sqlite.org/transactional.html) with [WAL and synchronous FULL](https://www.sqlite.org/pragma.html#pragma_synchronous). This commit makes the generation visible. SQLite alone cannot roll back writes to the other stores.
5. Readers take the shared publication lock while reading the pointer and acquiring a shared generation file lock. Release the publication lock before searching. Pin the generation for the entire search or evaluation, including text lookup. Cache opened snapshots by ID and release retired handles after the last reader.
6. Under the writer and publication locks, remove only unreferenced generation directories for which a nonblocking exclusive generation lock succeeds. Retain the active and previous versions. Retry skipped cleanup on a later writer run. Deletion removes material from search immediately on publication, while older snapshots may still contain its bytes.

On restart, use only the committed active ID. Ignore abandoned staging directories. If the active snapshot fails validation, fail closed and report the damaged generation. Rebuild all sources in a separate data directory, verify the rebuilt corpus and restart with that directory before serving again. Never silently serve a previous snapshot that might contain deleted material.

## Search

1. Select one published corpus version and establish the tenant scope.
2. Run BM25 through Tantivy and exact vector search independently. Each path restricts candidates to the tenant before choosing its top results. Otherwise, another tenant’s matches can crowd out every eligible result.
3. Combine the ranked lists using weighted reciprocal rank fusion by default (`weight / (k + rank)`, starting at rank 1, default `k = 60` and both weights `1.0`). Use `--fusion minmax` for convex fusion (`alpha * norm(bm25) + (1 - alpha) * norm(vector)`, default `alpha = 0.5`). A missing chunk contributes zero.
4. Rescore the first 20 fused occurrences with Nemotron before deduplication. Keep the original fusion order on ties and leave the remaining occurrences in place for backfill and alternate citations.
5. Deduplicate results and fit the selected passages into the caller’s token budget. Preserve source attribution.
6. With `--explain`:
   - **BM25** reports analyzed query terms, per-term real scorer contributions (separating `index_text` and boosted `search_label` scores without inventing split scores inside `index_text`), absent terms, heading/context/body/code-language presence, whether keyword context was indexed, and `keyword_ms`.
   - **Vector** reports the winning `matched_question` (null when the passage wins), exact cosine similarity, `gap_from_top`, stored headings, vector `context_prefix`, optional `code_language`, stored WordPiece `token_count` including any fitted label, byte length, `embedding_ms`, and `vector_ms` (no fabricated per-term semantic attribution).
   - **Hybrid** shows each result’s source, rank in each list, fusion score and token count. Report time spent embedding the query, searching each index and combining results.

Implement a small reference BM25 scorer to learn how term frequency, document frequency and length normalization affect ranking. Use Tantivy for the serving path.

### Ranking defaults

- For BM25, use Tantivy’s simple tokenizer with lowercase filtering for both text and queries. Preserve numbers, skip stemming and stop-word removal, and test how identifiers such as `Arc<T>` split. Match any distinct query term as literal text. Index format `3:` stores body (+ optional code language) in `index_text`, heading context in a separate `heading_context` field (default boost `0.75`, configurable via `bm25_heading_weight`), and optional context labels in `search_label` (boost `0.25`). Default term weighting is `1.0` for all terms (query-time function-word weighting remains available as opt-in `bm25_function_word_weight`, leaving pure function-word and single-token quoted/backticked literals at `1.0`). For clearly separable multi-intent natural-language queries, split into up to 4 extractive subqueries preserving shared topic context (skipping comparisons, lists, quotes/code, negations across `and`, and orphan pronouns) and select results with xQuAD-inspired greedy selection (`lambda = 0.7`, `gamma = 0.8`) anchored on the original query using per-list max-normalized scores and deterministic tie breaking. Standalone BM25 `--explain` reports per-term `weight`, field contributions (`index_text_score`, `heading_context_score`, `search_label_score`), `score_kind` (`"bm25"` or `"xquad_merged"`), derived `subqueries`, and per-hit merge provenance. Hybrid retrieval keeps single-query BM25 (`KeywordSearchOptions::baseline()`). Avoid interpreting user input as query syntax. Apply tenant and source restrictions as required [zero-score filters](https://docs.rs/tantivy/latest/tantivy/query/struct.ConstScoreQuery.html). Compare the reference scorer with [Tantivy’s BM25 implementation](https://docs.rs/tantivy/latest/src/tantivy/query/bm25.rs.html) on a small hand-calculated corpus, allowing for field length quantization.
- For exact search, compute a dot product over L2-normalized vectors, equivalent to cosine similarity. Scan only eligible occurrences, retaining the best 50 in a bounded heap. Shared vectors keep separate occurrence IDs.
- Take 50 candidates per method. Default to `--fusion rrf` with finite nonnegative weights via `--bm25-weight` and `--vector-weight` (default 1, at least one positive) and positive finite `--rrf-k` (default 60). Select min-max with `--fusion minmax` or `--alpha` alone. Min-max uses `--alpha 0.5` by default (`alpha` in `0.0..=1.0`, weight on BM25, vector gets `1 - alpha`). Normalize scores within each list to `[0, 1]` using its min and max. Single-item or constant-score lists map every hit to `1.0`, and missing hits contribute `0.0`. Reject mixing RRF and min-max flags. A zero-weight list contributes no candidates. Merge by occurrence ID. Order each list by descending score, then ascending source ID, relative path and byte range, including ties at the cutoff. Compare depths 10, 50 and 100 on development questions.
- Save the ranked lists before deduplication for evaluation. For delivery, keep the highest-ranked occurrence of identical original text and attach other eligible citations from the fused candidate list. Do not merge passages merely because they overlap.
- Walk the deduplicated list until the result limit or candidate list is exhausted. Skip whole passages that do not fit and try later ones. Count the joined original passages separated by two newlines with the pinned tokenizer, without model special tokens. Return that text and its count. Citations and transport metadata are separate. This budget uses the same WordPiece tokenizer as chunking. A downstream generator must check its own tokenizer. Return an empty list when nothing fits.

Hybrid search and hybrid eval require `--features embeddings` and the Nemotron assets. Override the prefix size with `--rerank-depth` (1 to 100, capped by the available candidates). Reranked results use raw relevance logits for `score` and retain `fusion_score`. Unscored backfill retains its original score. Scores from these two groups are on different scales. Eval measures the new order before and after packing and includes text resolution and reranking in raw reranked latency.

## Local inference

The optional `embeddings` library feature verifies the Qwen tokenizer, graph and external weights by BLAKE3, then encodes passage batches and individual queries on CPU or CUDA. See [reference tests](../README.md#reference-tests) and [CUDA inference](../README.md#cuda-inference) for artifact setup and verification commands.

Use ONNX Runtime directly through Rust’s `ort` crate. Handle tokenization, batching, tensor inputs, pooling when the model requires it and normalization in the embedding pipeline.

The CLI accepts `--device cpu|cuda|auto` on `build-vectors`, vector or hybrid search, and eval when it requests vector or hybrid retrieval. CPU inference works without CUDA. Exact vector scoring runs on CPU. The device setting does not affect snapshot compatibility.

[Asset setup](../scripts/setup-assets.sh) pins the [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) and [FP16 ONNX export](https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX/tree/c25a394dd583836952667c12f008335071b3f43d/onnx). It removes the unused decoder cache and selects the last hidden state at the final token. Set `HRR_QWEN_MODEL` to the resulting `encoder.onnx`. The encoder prepends `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:` to queries only, with a literal newline before `Query:`. The tokenizer appends EOS. Reject inputs exceeding 1,024 Qwen tokens, including the instruction and EOS. Left-pad batches, mask the padding and count positions from zero for real tokens. L2-normalize each 1,024-element output and reject invalid shapes, zero norms and non-finite results. Compare CPU and CUDA outputs to PyTorch references.

Snapshots use `hrr-vector-v3` and bind the corpus, graph, weights, tokenizer and query instruction. Rebuild older snapshots in a fresh directory. The builder sorts windows of up to 16 batches (at most 1,024 passages or 4,096 embedding inputs) by input byte length to limit padding. Each vector retains its original tenant, source, revision and byte range.

Default to CPU. For CUDA, check [runtime compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), enable [registration errors](https://docs.rs/ort/latest/ort/ep/struct.ExecutionProviderDispatch.html#method.error_on_failure) and verify GPU execution with a profiled warm-up. Report actual placement, including mixed execution. Explicit `cuda` fails if acceleration is unavailable. In `auto`, warn and retry on CPU if CUDA is unavailable. Vector builds default to batches of 8 and accept `--batch-size` from 1 to 64. On GPU memory exhaustion halve the failed batch down to one, then fall back only in `auto`. Fail other inference errors without publishing. Never label a fallback run as a GPU benchmark.

Prepare the [Nemotron reranker](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) with `uv run scripts/setup-reranker.py`. The script verifies the [pinned ONNX export](https://huggingface.co/cstr/llama-nemotron-rerank-1b-v2-ONNX/tree/95ac12933280c08073233eccd72cb8f7c8c040de) and prepares mixed precision for CUDA. CPU uses FP32. Both use one session per command and follow the same device selection and fallback rules as Qwen3. Missing or corrupt assets fail the requested rerank. No corpus or vector snapshot changes are needed.

Benchmark on the development machine with an i7-12650H, 16 GB RAM and an RTX 3060 Laptop GPU with 6 GB VRAM. Verify runtime compatibility before testing CUDA. Compare cold starts, warm single-query latency, ingestion throughput, peak RAM and VRAM, numerical differences and retrieval quality. Try batches of 1, 8, 16, 32 and 64 where memory permits.

## CLI and HTTP contracts

Use one Rust package. Keep shared behavior and typed errors in the library, CLI and HTTP adapters in focused modules and startup in a thin binary. Apply the `rust-conventions` skill throughout. `ingest`, `build-vectors`, `search`, and `eval` are implemented; `sync` (Phase 5) and `serve` (Phase 6) are planned.

```sh
# Implemented
hrr ingest ./book/src --tenant rust --source book
hrr build-vectors --device cpu
hrr search "Why did my value move?" --tenant rust --source book --mode hybrid --limit 5 --budget 1024 --explain
hrr eval --config experiments/baseline.toml

# Planned (Phases 5–6)
hrr sync ./book/src --tenant rust --source book
hrr serve --bind 127.0.0.1:8080
```

Use a common `--data-dir` (default `.hrr`) and `--config` for versioned TOML settings, including local artifact paths. Explicit flags override configuration, then built-in defaults apply. Reject unknown keys and incompatible model settings. Support `--json` for machine-readable results on stdout. Send diagnostics to stderr. Exit 0 on success, 1 on operational failure, 2 on invalid input and 3 for a completed scan with document failures.

Use the CLI for writes. Serve only on loopback in the trusted local environment. Do not expose this API directly to untrusted clients. The tenant field selects scope and conveys no proof of access.

| Endpoint | Contract |
|---|---|
| `POST /v1/search` | Accept JSON with required `tenant_id` and `query`. Optional fields are `sources`, `mode`, `limit`, `budget` and `explain`. |
| `GET /health` | Return 200 while the process is alive. |
| `GET /ready` | Return 200 when the active generation and configured search backends are usable, otherwise 503. |

Accept `bm25`, `vector` or `hybrid` (default). Default to five results and 1,024 tokens. Require a limit from 1 to 50 and a budget from 1 to 8,192. Reject blank queries, empty tenant IDs, explicit empty source lists and bodies over 64 KiB. Omitted sources mean all sources within the tenant. Repeat `--source` on the CLI to select several. The current CLI defaults to BM25 and exposes `--budget` in hybrid mode. Unknown scopes produce no matches. Never widen a failed filter.

Return the generation ID, mode, ordered results, joined context and token count. Each result includes original text, score, occurrence ID and citations with source, relative path, revision, heading path and byte range. Add per-method scores, ranks and stage timings on request. A successful search with no matches returns 200. Return a stable error code, safe message and request ID on failure. Use 400 for invalid fields, 413 for oversized bodies, 415 for unsupported content type, 429 for saturation, 503 for unavailable backends and 500 for unexpected failures. Never silently downgrade hybrid search to one method.

### Concurrency and diagnostics

Start with four in-flight searches and one inference batch per process. Reject excess requests promptly. Use bounded [blocking workers](https://docs.rs/tokio/latest/tokio/task/fn.spawn_blocking.html) for synchronous I/O, inference and scoring. Keep permits until work actually finishes, even when clients disconnect. Stop accepting work on shutdown and join active workers. A CLI writer and the service can compete for GPU memory. Include that case in the load test.

Use structured tracing for request ID, generation, stage durations, candidate counts, device fallback, failed updates and overload. Leave query text, document contents and embeddings out of logs.

## Evaluation and acceptance

Build `hrr eval` alongside the first keyword retriever. Use the same labeled questions and corpus revision for BM25, vector and fused runs.

Start with 50 manually verified questions covering identifiers, error codes, concepts, paraphrases, comparisons, procedures, multi-passage questions and unanswerable questions (the repo now uses 150 `human_verified` questions: 105 `dev` and 45 `held_out`). Keep related questions in the same split. Report results by category and treat small samples as exploratory. Report any later human-verified LLM drafts separately.

Mark evidence spans in a specific document revision so the labels survive changes to chunk boundaries. Grade passages from 0 (irrelevant) through 1 (background), 2 (supporting evidence) and 3 (direct answer). Grades 2 and 3 count for Recall@5 and Hit@5. Use all four grades for nDCG@5.

For each question, mark the smallest complete passages that support the answer. Give interchangeable grade 2 or 3 spans the same optional `group` name within a question. Each group counts once when any member is covered. Ungrouped eligible spans count separately, including passages needed for different parts of an answer. The report's `eligible_spans`, `covered_spans`, `lost_spans`, and `gained_spans` fields count these evidence requirements.

For Recall@5, Hit@5, and hybrid packing coverage, combine citation ranges from the first five results within each document revision. Coverage requires all visible bytes of a span. The evaluator bridges internal and edge gaps consisting solely of whitespace or Markdown HTML scaffolding recognized by the ingestion parser. Citations retain their exact byte ranges and repeated results consume ranking slots. MRR records the first rank whose accumulated citations complete any eligible span. nDCG@5 still grades individual chunks by exact containment.

Suppose one required fact has two interchangeable spans and a second fact has one span. Ranks 1 and 3 together cover one alternative, rank 4 repeats it, and the second fact is missing. That gives a hit, recall of 1/2 and reciprocal rank of 1/3.

Recompute coverage using only the text retained after deduplication and token budgeting. In the example, if the final context loses every copy of the second half of the first span, it contains no complete evidence. For questions with no answer in the workspace, return ranked matches and report them separately from answerable questions. Experiment with rejection thresholds later.

| Measure | What we want to know |
|---|---|
| Recall@5 | What fraction of the evidence requirements appears in the first five results? |
| Hit@5 | How often do the first five results cover at least one eligible span in full? |
| MRR (evidence completion) | How early do results first complete an eligible span? |
| nDCG@5 | Do the strongest results rank first when relevance is graded? |
| p50 and p95 latency | How long do typical and slower searches take? |
| Index size and ingestion throughput | What does each configuration cost to build and store? |

For nDCG@5, judge individual chunks against the marked spans. A chunk gets the highest grade of any span it contains in full, or zero. Use the same chunk judgments for all three methods. Compute DCG with `(2^grade - 1) / log2(rank + 1)` and divide by the ideal DCG from the five highest graded chunks in the eligible corpus. Exclude and count questions with zero ideal gain. This measures individual chunk quality. Two fragments can earn a combined hit without either earning graded credit. Report duplicate slots separately and use distinct-span recall for comparisons across chunking strategies.

Use reciprocal rank zero when no eligible span is completed within the recorded candidate list. Average per question and report denominators. Keep unanswerable questions out of relevance averages and report return rates and score distributions for them.

Store one question per JSONL record with ID, split, category, origin, tenant, optional sources, question, answerability and graded evidence ranges keyed by source, path and revision. Reject duplicate IDs or question text, blank categories/origins/source IDs, duplicate source filters, missing revisions, invalid ranges, repeated labels, evidence on unanswerable questions, cross-split document overlap and answerable questions without eligible evidence. Keep evaluation data outside indexed roots. Verify a tiny hand-scored fixture before trusting the report.

For the first keyword-only milestone, mark unavailable modes explicitly and run BM25 without loading ONNX. Once all three methods exist, a comparison requires all three to succeed. Support repeatable runs through `hrr eval --config`. Record the corpus and question set revisions, model, configuration, hardware and per-question results. Store compact, immutable run records under `experiments/results/{bench,eval}/<run-id>.json` (with `<UTC-timestamp>-<git-sha>-<tag>` IDs) and keep raw candidate dumps and scratch snapshots in gitignored `.hrr/runs/<run-id>/`. Summarize milestone baselines in [BENCHMARKS.md](BENCHMARKS.md). An optional future `hrr compare <run-a> <run-b>` CLI command may automate diffing run records and flagging >20% latency regressions. Vary chunk size, overlap, context, candidate depth and fusion settings independently. Inspect individual regressions alongside aggregate scores.

With the `embeddings` feature enabled, an evaluation that requests `vector` or `hybrid` opens a prebuilt vector snapshot, defaulting to `vectors/` under the data directory. It rejects a stale snapshot and limits candidate depth to 200 per method per question (default 50). The comparison shares one SQLite read for evidence, ideal grades, and both index fingerprints. JSON reports the model, device, and vector snapshot fingerprint alongside the existing query-set and corpus metadata. Vector retrieval latency includes query embedding and ranking.

Hybrid evaluation records the fused list and scores it again after packing with the requested budget and fusion weights. Citations of the same retained text count at one rank. Across BM25, vector and hybrid evaluation, `duplicate_slots` counts repeated exact text in the raw top results. Hybrid evaluation tracks evidence requirements lost or gained after packing. Alternate citations can earn coverage without taking an extra slot. The baseline uses the development split.

Verify tenant isolation with competing high-ranking passages from another tenant. Search during updates and interrupt ingestion before publication. Check that every result belongs to one complete version and that recovery preserves the last successful version. Test unchanged runs, edits and deletions against the ingestion table above.

### Isolated Cargo evaluation

The [runner](../evals/isolated/run.py) copies 13 tracked Cargo and Rust Book documents into a temporary directory under `.hrr/`. They have no evidence labels in the main benchmark, though its index includes them. This is a diagnostic set, not an unseen test. After the README’s Qwen3 and Nemotron setup, run from the repository root:

```sh
source "${XDG_DATA_HOME:-$HOME/.local/share}/hrr/env.sh"
cargo build --locked --release --features embeddings
python3 evals/isolated/run.py --chunks
python3 evals/isolated/run.py
```

Each [question pair](../evals/isolated/questions.jsonl) asks for the same facts with technical terms and in everyday language. The 53 passages are numbered from 1 by filename and starting byte. Judge each passage by what it states or demonstrates, including examples and diagrams. If a valid alternative is missed, add its number to the fact and rerun every method. A change to the indexed revisions or ranges stops the runner until the passages are judged again.

For each wording, score 12 questions on the first five raw results, after reranking for hybrid and before packing. A fact counts once when any listed chunk appears. For example, chunk 44 covers the integration test folder, while 42 or 43 covers both folders for the layout question. Complete@5 counts fully answered questions. Coverage@5 averages the fraction of required facts found per question. Completion MRR@5 averages the reciprocal of the first rank covering all facts, with zero for incomplete answers. The unanswerable pair shows retrieved IDs and top scores separately because retrieval has no abstention threshold. Compare scores only within a mode. BM25 scores, vector similarities and reranker logits use different scales.

#### Harder multi-fact tier

The [hard-tier runner](../evals/isolated/hard.py) extends the pilot corpus with 9 overlapping Cargo and Rust Book docs (22 tracked documents, 188 numbered passages, pinned by SHA-256) and evaluates 14 new multi-fact questions in [hard_questions.jsonl](../evals/isolated/hard_questions.jsonl): 12 fully answerable (3–5 required facts with distractors, unequal clauses, and alternative/combined answers) and 2 partially answerable (scored separately so absent facts do not distort the fully answerable denominator).

```sh
source "${XDG_DATA_HOME:-$HOME/.local/share}/hrr/env.sh"
python3 -B evals/isolated/hard.py --chunks
python3 -B evals/isolated/hard.py --device auto
```

In a single batched `hrr eval` run (`candidate_limit = 50`, `result_limit = 50`), it verifies every requested mode succeeded (`status == "ok"`) and compares four arms over the same five raw slots per retriever mode (`bm25`, `vector`, `hybrid` with Nemotron reranking): `original` (full question baseline), `subquery_rrf` (RRF `k = 60`, depth 50 over independent subquery lists), `subquery_rrf_depth5` (RRF `k = 60`, depth 5 sensitivity check over the same lists), and `subquery_coverage` (two-phase coverage-aware merge that first ensures each subquery has a hit from its own top 5, then fills remaining slots round-robin). Subqueries carry validated `extractive_query_only` provenance using only original question words plus grammar, with no answer hints or labels. Reviewable artifacts (`passages.txt`, `results.json` with per-query raw ranks and `questions_sha256`, and `summary.md`) are written under `.hrr/isolated-hard/`.

### Acceptance checks

- Require zero out-of-scope results or citations, zero budget overruns and zero duplicate credit for span recall on the fixtures. Check tied scores, empty indexes, unknown scopes, long headings, Unicode boundaries and code longer than a chunk.
- Compare exact nearest neighbors with a full sorted reference on a small corpus. Compare CPU and available CUDA outputs against the same reference vectors. Start with cosine agreement of at least 0.999 for FP32 and investigate ranking differences separately. Record unavailable hardware as untested.
- Repeat an unchanged import and require zero embedding calls and the same generation ID. Exercise a failed file, unreadable subtree, empty source, rename, concurrent writer, disk-full error and interrupted publication. Kill the writer before and after the catalog commit. After restart, require the old or new version according to the commit, with no mixed results. Hold a reader open across cleanup.
- Run release builds at the small and 100,000-chunk scales. Use 20 warm-up searches followed by at least 200 measured requests per mode at concurrency one and four, with and without ingestion. Repeat three times. Record startup separately, p50 and p95 end-to-end latency, errors, throughput, peak RAM and VRAM, final and peak disk use and one-file update time. Label synthetic scale data separately from relevance results.
- Use the first repeatable measurements as the hardware baseline. Investigate a median run p95 or throughput regression over 20% under matched conditions before accepting a change. This is a review trigger. Set absolute service targets only after measuring. A one-million-chunk stress run may reach a resource limit. Record where and why it stopped.
- Freeze tuning before the held-out run. Report per-question wins and losses against both individual methods and evidence lost during packing. No requirement forces fusion to win. A run is incomplete if required checks were skipped or unexplained failures remain.

## Six-phase roadmap

Resume at the first unchecked item. Before each phase, walk through one example, discuss the tradeoff and decide who writes each part. Check **Done** only after verifying the result against the [acceptance checks](#acceptance-checks). Optional experiments can wait.

### Phase 1. Document ingestion and chunking

- [x] Set up the Rust library and CLI. Import Markdown and text by workspace and source into SQLite.
- [x] Hash documents and chunks, apply token limits and inspect source ranges on a labeled fixture.
- [x] **Done** when repeated Rust Book imports produce identical chunks within budget and every citation resolves to the original text.

### Phase 2. Keyword search and evaluation

- [x] Implement reference BM25 and Tantivy search with mandatory tenant and optional source filters.
- [x] Label 150 questions (105 `dev`, 45 `held_out`) and implement the evaluation metrics in `hrr eval` (`origin: "human_verified"` after audit and correction of all 44 broken spans).
- [x] **Done** when hand-scored fixtures match, filters exclude out-of-scope results and the development baseline reproduces without ONNX.

### Phase 3. Embeddings and vector search

- [x] Run one passage through pinned Qwen3 on CPU and compare its normalized vector with a PyTorch reference.
- [x] Verify padded passage batches and instructed queries against PyTorch on CPU.
- [x] Add optional CUDA inference and test device fallback.
- [x] Persist supplied vectors and run scoped exact search in the library.
- [x] Build a fresh vector snapshot from ingested chunks in bounded batches.
- [x] Connect vector retrieval to CLI search with explicit snapshot builds and stale-snapshot rejection.
- [x] Compare vector retrieval with BM25 on the same development questions.
- [x] **Done** when embeddings match reference vectors within tolerance, neighbors match a full sort and benchmarks identify the hardware actually used. (See [BENCHMARKS.md](BENCHMARKS.md) for the Phase 3 CPU vs. CUDA baseline.)

### Phase 4. Hybrid retrieval

- [x] Fuse rankings with configurable weights, break ties deterministically, and explain each result’s contributing ranks.
- [x] Deduplicate distinct occurrences of identical text among eligible candidates, enforce the hybrid token budget and explain token counts.
- [x] Compare BM25, vector and hybrid retrieval on development questions and report evidence lost or gained during hybrid packing.
- [x] Compare chunk sizes, overlap, context, candidate depth and fusion settings. Optionally test semantic splitting and rejection thresholds. (Sweeps 1-7 recorded in [EXPERIMENTS.md](EXPERIMENTS.md); winning config is `max_tokens=512, overlap=0, vector-only heading context, budget=2048, d=50, k=60, w=1:1` at `0.7258` dev Recall@5.)
- [x] **Done** when the frozen configuration passes budget and citation checks and the held-out report compares all three methods before and after packing. (3-way `held_out` report recorded in [EXPERIMENTS.md](EXPERIMENTS.md): `512 + --no-keyword-context` beat `256 + both` by `+6.4` pts Hybrid R@5 and `+7.7` pts Hit@5. Note: the 150-question labels were subsequently audited and corrected to `human_verified` in Phase 2 closure.)

### Phase 5. Updates and recovery

- [ ] Implement incremental ingestion, tenant-local embedding reuse and safe deletion during sync.
- [ ] Publish immutable generations and test concurrent readers, cleanup, failed writes and restart recovery.
- [ ] **Done** when unchanged imports embed nothing, interrupted updates preserve a complete version and changes stay within the intended workspace and source.

### Phase 6. Serving and scale

- [ ] Serve search and health checks through axum. Verify validation, tracing, overload handling and graceful shutdown.
- [ ] Benchmark 100,000 chunks, stress-test one million and measure how one workspace affects another’s latency and ranking.
- [ ] **Done** when end-to-end checks pass under load and the report records latency, throughput, resource use and limits reached.

Optional experiments in this phase include tenant-specific BM25 statistics, GPU exact search and HNSW. Compare HNSW with exact neighbors and human relevance labels separately.

## Outside the initial scope

Answer generation, GraphRAG, PDF parsing, source-code-specific retrieval, per-query routing, custom GPU kernels, distributed operation, authentication infrastructure, model fine-tuning and a dashboard are out of scope.
