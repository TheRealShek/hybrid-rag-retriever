# Hybrid RAG retriever

`hrr` is a Rust library and CLI for learning how production retrieval systems find and rank passages from technical docs. It compares BM25 keyword search, BGE exact vector search, and weighted hybrid retrieval with byte-accurate citations. Answer generation is out of scope.

**Status:** Phases 1–4 are complete (ingestion, chunking, Tantivy BM25, BGE embeddings with CPU/CUDA support, weighted RRF and optional min-max convex hybrid search, Nemotron reranking of the top 20 hybrid candidates, token packing, and evaluation on 150 `human_verified` questions). Phases 5–6 (immutable generations, `hrr sync`, and `axum` serving) are planned.

## Quickstart

From the repository root on Linux:

```sh
cargo run --locked -- ingest ./docs --tenant demo --source project-docs
cargo run --locked -- search "BM25" --tenant demo --source project-docs --explain
```

Reproduce the keyword baseline on the bundled corpora:

```sh
cargo run --locked -- ingest ./corpora/rust-lang-book --tenant workspace-a --source rust-book
cargo run --locked -- ingest ./corpora/rust-lang-reference --tenant workspace-a --source rust-reference
cargo run --locked -- ingest ./corpora/rust-lang-cargo --tenant workspace-a --source cargo-book
cargo run --locked -- ingest ./corpora/rust-lang-book --tenant workspace-b --source rust-book
cargo run --locked -- ingest ./corpora/tokio-rs-website --tenant workspace-b --source tokio-docs
cargo run --locked -- eval --config experiments/baseline.toml
```

Useful flags: `--data-dir` (default `.hrr/`), `--tokenizer` on `ingest`, `--no-keyword-context` (by default both BM25 and vector indexing include heading context with `512`-token chunks; pass `--no-keyword-context` for body-only BM25), and `--json` for machine-readable output.

BM25 gives offline search labels a separate field with weight `0.25`. For label generation and vector input, see [contextual ingestion](docs/SPEC.md#contextual-ingestion).

## Vector and hybrid search

Build with `--features embeddings`. Set:

- `HRR_BGE_MODEL`: path to the [pinned BGE-small-en-v1.5 ONNX export](https://huggingface.co/BAAI/bge-small-en-v1.5/blob/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/onnx/model.onnx)
- `ORT_DYLIB_PATH`: path to an ONNX Runtime shared library supporting API 24 (1.24)

```sh
# Build a fresh vector snapshot under .hrr/vectors/ (pass --snapshot PATH after corpus changes)
cargo run --locked --features embeddings -- build-vectors

# Vector search
cargo run --locked --features embeddings -- search "How do I send messages between tasks?" --tenant workspace-b --source tokio-docs --mode vector --limit 5 --explain

# Required once for hybrid search and eval (uv, curl, about 7.5 GB)
uv run scripts/setup-reranker.py

# Hybrid search defaults to equal-weight RRF (k=60) and Nemotron reranking (depth 20)
cargo run --locked --features embeddings -- search "How do I send messages between tasks?" --tenant workspace-b --source tokio-docs --mode hybrid --budget 1024 --explain

# Give BM25 more weight in RRF
cargo run --locked --features embeddings -- search "How do I send messages between tasks?" --tenant workspace-b --source tokio-docs --mode hybrid --bm25-weight 1 --vector-weight 0.7 --budget 1024 --explain

# Evaluate all three modes (BM25, vector, raw + packed hybrid)
cargo run --locked --features embeddings -- eval --config experiments/baseline.toml

# CUDA dev evaluation with a deeper reranking pass
cargo run --release --locked --features embeddings -- eval --config experiments/baseline.toml --device cuda --rerank-depth 50 --budget 2048
```

### CUDA inference

Pass `--device cuda` or `--device auto` with a CUDA-enabled ONNX Runtime shared library (see the [CUDA provider compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)):

```sh
cargo run --release --locked --features embeddings -- build-vectors --device cuda --batch-size 16 --snapshot .hrr/vectors-cuda
```

`auto` falls back to CPU when CUDA is unavailable or exhausts memory at batch size 1. Exact vector scoring always runs on CPU, so CPU and CUDA share the same snapshot format.

### Reference tests

```sh
# Unit/storage check (no ONNX required)
cargo test --locked --test vector

# PyTorch reference checks (requires HRR_BGE_MODEL and ORT_DYLIB_PATH)
cargo test --locked --features embeddings --test embedding cpu_embeddings_match_pytorch -- --ignored --nocapture
cargo test --locked --features embeddings --test embedding cuda_embeddings_match_pytorch -- --ignored --nocapture
cargo test --locked --features embeddings --test vector builds_vector_snapshot_from_ingested_chunks -- --ignored
```

## Documentation

- [Architecture and diagrams](docs/ARCHITECTURE.md)
- [Specification and roadmap](docs/SPEC.md)
- [Phase 3 CPU vs. CUDA benchmarks](docs/BENCHMARKS.md)
- [Phase 4 retrieval experiments](docs/EXPERIMENTS.md)
- [Isolated Cargo evaluation](docs/SPEC.md#isolated-cargo-evaluation) (pilot and [harder multi-fact tier](docs/SPEC.md#harder-multi-fact-tier))
- [Glossary](docs/CONTEXT.md)

## Test corpora

`corpora/` holds upstream Markdown docs used solely for local ingestion, retrieval, and evaluation testing.

| Folder | Upstream source | Commit | License | Files |
|---|---|---|---|---:|
| `corpora/rust-lang-book` | https://github.com/rust-lang/book | `c976903459e37407cfa6964530ea3469957b3549` | Apache-2.0 / MIT | 112 |
| `corpora/rust-lang-reference` | https://github.com/rust-lang/reference | `e88e83147c199adbf35ebf3619278fb20d310037` | Apache-2.0 / MIT | 121 |
| `corpora/rust-lang-cargo` | https://github.com/rust-lang/cargo | `6467ce41c65e55eaef372dbd8bb1ad48fc1988c0` | Apache-2.0 / MIT | 99 |
| `corpora/tokio-rs-website` | https://github.com/tokio-rs/website | `71cdb3858fbb943843e8cf0e8baf547fe22180f7` | MIT | 19 |
