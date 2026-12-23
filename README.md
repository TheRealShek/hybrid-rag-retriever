# Hybrid RAG retriever

`hrr` is a Rust project for learning how retrieval systems find and rank passages from technical documentation. The goal is to compare keyword, vector, and hybrid search and return passages with citations.

Phase 1 is complete and Phase 2 (BM25 keyword search and evaluation) is in progress. The CLI imports Markdown and plain text into SQLite by tenant and source, parses structure with byte ranges (skipping leading YAML frontmatter and standalone HTML scaffolding), chunks passages within the pinned BGE-small-en-v1.5 256-token budget, searches via Tantivy with mandatory tenant and optional source filters, and evaluates BM25 via `hrr eval`. The Phase 3 library can encode chunk text and queries on CPU, persist vectors and run scoped exact search. Wiring vector search into the CLI and combining it with BM25 are planned.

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
