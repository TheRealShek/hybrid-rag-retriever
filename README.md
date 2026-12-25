# Hybrid RAG retriever

`hrr` is a Rust project for learning how retrieval systems find and rank passages from technical documentation. The goal is to compare keyword, vector, and hybrid search and return passages with citations.

Phase 1 is complete and Phase 2 (BM25 keyword search and evaluation) is in progress. The CLI imports Markdown and plain text into SQLite by tenant and source, parses structure with byte ranges (skipping leading YAML frontmatter and standalone HTML scaffolding), chunks passages within the pinned BGE-small-en-v1.5 256-token budget, searches via Tantivy with mandatory tenant and optional source filters, and evaluates BM25 via `hrr eval`. The Phase 3 library can encode chunk text and queries on CPU, build vector snapshots from ingested chunks and run scoped exact search. Build with the `embeddings` feature to use CPU vector search, weighted hybrid search, and evaluation of all three modes from the CLI.

## Try it

From the repository root on Linux:

```sh
cargo run --locked -- ingest ./docs --tenant demo --source project-docs
cargo run --locked -- search "BM25" --tenant demo --source project-docs --explain
```

To reproduce the Phase 2 baseline on the bundled test corpora, ingest both workspaces and run `eval`:

```sh
cargo run --locked -- ingest ./corpora/rust-lang-book --tenant workspace-a --source rust-book
cargo run --locked -- ingest ./corpora/rust-lang-reference --tenant workspace-a --source rust-reference
cargo run --locked -- ingest ./corpora/rust-lang-cargo --tenant workspace-a --source cargo-book
cargo run --locked -- ingest ./corpora/rust-lang-book --tenant workspace-b --source rust-book
cargo run --locked -- ingest ./corpora/tokio-rs-website --tenant workspace-b --source tokio-docs
cargo run --locked -- eval --config experiments/baseline.toml
```

Use `--data-dir` to choose a directory outside the source tree, `--tokenizer` on `ingest` to pass an alternate local `tokenizer.json`, and `--json` for machine-readable output on stdout. Run `ingest` again to see unchanged files counted without creating duplicate documents or chunks. The draft questions in `evals/questions.jsonl` are marked `llm_draft_verified_offsets` until manually reviewed.

## Check the CPU embedding

Download the [pinned BGE ONNX export](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/onnx/model.onnx) and use a trusted ONNX Runtime CPU shared library that supports API 24 (ONNX Runtime 1.24). Set `HRR_BGE_MODEL` to the location of the export and `ORT_DYLIB_PATH` to the shared library. From the repository root, run:

```sh
cargo test --locked --features embeddings --test embedding cpu_embeddings_match_pytorch -- --ignored --nocapture
```

The test checks “Tokio tasks run concurrently.” both on its own and in a batch with “Use a channel to send messages between tasks.” It also checks the query “How do I send messages between tasks?” with BGE’s retrieval instruction. Each 384-element reference vector comes from the same BGE revision’s `model.safetensors` using Transformers 4.57.6 and PyTorch 2.16.0 on CPU, taking and normalizing the first token of `last_hidden_state`. The minimum cosine agreement is `0.999`.

To check vector storage and search independently, run `cargo test --locked --test vector`. The fixtures supply unit-length vectors directly. The tests write and reopen a snapshot, then check tenant and source filtering, ranking and invalid rows.

With the same model and runtime, run the corpus-to-vector integration test:

```sh
cargo test --locked --features embeddings --test vector builds_vector_snapshot_from_ingested_chunks -- --ignored
```

The test ingests a small corpus, builds and reopens a vector snapshot, and resolves the highest-ranked hit to its original passage. Library callers can use `VectorIndex::build_from_sqlite` with an initialized BGE encoder and a fresh destination directory. Build while ingestion is idle and resolve hits against the corpus revision used for the build.

## Build and search a vector snapshot

With the model and runtime environment variables above set, run these from the repository root after ingesting the Tokio docs as shown in the baseline instructions:

```sh
cargo run --locked --features embeddings -- build-vectors
cargo run --locked --features embeddings -- search "How do I send messages between tasks?" --tenant workspace-b --source tokio-docs --mode vector --limit 5 --explain
```

The build embeds the entire corpus and defaults to `.hrr/vectors/` (under the selected `--data-dir`). It writes `vectors.f32` and `vector-map.sqlite3`. The destination must be fresh. After a corpus change, use a new directory with `--snapshot PATH` on both commands. Vector search rejects stale snapshots. Plain-text `--explain` separates citations from passages with blank lines and shows query embedding and ranking times in a separate section, and `--json` includes scores, text, and citation fields. BM25 remains the default search mode.

Inspect the chunk-to-row mapping from a default build:

```sh
sqlite3 -readonly -header -column .hrr/vectors/vector-map.sqlite3 'SELECT tenant_id, source_id, relative_path, start_byte, end_byte, vector_row FROM occurrences ORDER BY vector_row LIMIT 5;'
```

## Try CUDA inference

The default `--device cpu` works with the CPU shared library. For CUDA, point `ORT_DYLIB_PATH` at a CUDA-enabled ONNX Runtime shared library that supports API 24. Its provider libraries must be available alongside it, with matching CUDA and cuDNN libraries visible to the dynamic loader. Check the [CUDA provider compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) for your runtime build.

```sh
cargo run --release --locked --features embeddings -- build-vectors --device cuda --batch-size 16 --snapshot .hrr/vectors-cuda
cargo run --release --locked --features embeddings -- search "How do I send messages between tasks?" --tenant workspace-b --source tokio-docs --mode hybrid --device auto --snapshot .hrr/vectors-cuda --explain
cargo run --release --locked --features embeddings -- eval --config experiments/baseline.toml --device cuda --snapshot .hrr/vectors-cuda --json
cargo test --locked --features embeddings --test embedding cuda_embeddings_match_pytorch -- --ignored --nocapture
```

`cuda` requires the warm-up to execute CUDA kernels. `auto` warns and uses CPU if CUDA is unavailable. On CUDA memory exhaustion, batches are halved down to one. Only `auto` may switch to CPU at that point. Use the CPU-only runtime to exercise the `auto_falls_back_when_cuda_is_unavailable` integration test.

Build, search and eval report the embedding device. `cuda+cpu` means ONNX ran kernels on both providers. `cuda+cpu-fallback` means some embeddings completed on CUDA before the encoder switched to CPU. Search and eval timing fields exclude encoder startup and the CUDA warm-up. Exact vector scoring runs on CPU with all device choices, and CPU and CUDA use the same snapshot format. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for Phase 3 CPU vs. CUDA measurements and `experiments/results/` for saved run records.

## Try weighted hybrid ranking

With a current keyword index and vector snapshot, run:

```sh
cargo run --locked --features embeddings -- search "How do I send messages between tasks?" --tenant workspace-b --source tokio-docs --mode hybrid --bm25-weight 0.5 --vector-weight 2 --budget 1024 --explain
```

Each rank contributes `weight / (60 + rank)`, with ranks starting at 1. Both weights default to `1`, which gives ordinary reciprocal rank fusion. Use finite nonnegative weights with at least one positive weight. A zero weight excludes that ranked list from fusion, though hybrid search still checks both indexes. `--explain` shows the weights, contributing ranks, passage token counts, and timings. Hybrid search shows identical text once and retains every citation for it from the eligible candidates. `--budget` defaults to 1,024 tokens and accepts 1 through 8,192. It skips whole passages that do not fit and tries later ones. `--limit` caps the number of distinct passages returned. Use `--json` for the joined `context`, its total `token_count`, and each passage’s `citations`.

## Compare BM25, vector, and hybrid retrieval

`hrr ingest` defaults to `--max-tokens 512`, `--overlap-tokens 0`, and body-only BM25 (keeping heading context in SQLite for vector embeddings). Pass `--keyword-context` to include heading context in BM25 as well (bound per `--data-dir`). See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the Phase 4 sweeps and 3-way `held_out` results (`512` tokens + vector-only heading context beat the old `256` + both default by `+6.4` pts Hybrid Recall@5 on `held_out`).

With the baseline corpora ingested and a matching vector snapshot built, run:

```sh
cargo run --locked --features embeddings -- eval --config experiments/baseline.toml
```

The development split scores all three modes against the same labeled byte ranges. Hybrid is also scored after deduplication and token packing. Add `--budget`, `--bm25-weight`, or `--vector-weight` to test different hybrid settings. Defaults match hybrid search. The report counts evidence spans lost and gained relative to the raw hybrid top results. Alternate citations from a deduplicated passage share its rank.

Use `--json` for per-question candidates, packed token counts, alternate citations, latency percentiles, and snapshot metadata. Vector latency includes query embedding and ranking. Raw hybrid latency also includes keyword retrieval and fusion. Packed hybrid latency additionally includes reading the selected candidate text and packing it. Startup, fingerprint validation, and metric calculation are outside those measurements. `--snapshot PATH` selects a nondefault vector snapshot. `candidate_limit` applies per retriever and is capped at 50 when vector or hybrid is requested. The default build without `embeddings` still runs the keyword baseline and marks the other two modes unavailable. The bundled labels are drafts, so treat the comparison as exploratory.

## Project docs

- [Specification and roadmap](docs/SPEC.md)
- [Architecture diagrams](docs/ARCHITECTURE.md)
- [Glossary](docs/CONTEXT.md)

## Test corpora

`corpora/` holds Markdown documentation copied from upstream open-source projects solely for local ingestion, retrieval, and evaluation testing in `hrr`. Nothing else is done with them.

| Folder | Upstream source | Commit | License | Files |
|---|---|---|---|---:|
| `corpora/rust-lang-book` | https://github.com/rust-lang/book | `c976903459e37407cfa6964530ea3469957b3549` | Apache-2.0 / MIT | 112 |
| `corpora/rust-lang-reference` | https://github.com/rust-lang/reference | `e88e83147c199adbf35ebf3619278fb20d310037` | Apache-2.0 / MIT | 121 |
| `corpora/rust-lang-cargo` | https://github.com/rust-lang/cargo | `6467ce41c65e55eaef372dbd8bb1ad48fc1988c0` | Apache-2.0 / MIT | 99 |
| `corpora/tokio-rs-website` | https://github.com/tokio-rs/website | `71cdb3858fbb943843e8cf0e8baf547fe22180f7` | MIT | 19 |
