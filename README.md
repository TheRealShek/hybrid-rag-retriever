# Hybrid RAG retriever

`hrr` is a Rust project for learning how retrieval systems find and rank passages from technical documentation. The goal is to compare keyword, vector, and hybrid search and return passages with citations.

Phase 1 is in progress. The CLI imports Markdown and plain text into SQLite by tenant and source, parses structure with byte ranges, chunks passages within the pinned BGE-small-en-v1.5 256-token budget, and stores chunk metadata and BLAKE3 input hashes. Search is planned.

## Try it

From the repository root on Linux, import the project docs:

```sh
cargo run --locked -- ingest ./docs --tenant demo --source project-docs
```

The command verifies the pinned tokenizer at `models/bge-small-en-v1.5/tokenizer.json` and writes to `.hrr/corpus.sqlite3`. Run it again to see unchanged files counted without creating duplicate documents or chunks. Use `--data-dir` to choose a directory outside the source tree and `--tokenizer` to pass an alternate local `tokenizer.json`.

## Project docs

- [Specification and roadmap](docs/SPEC.md)
- [Architecture diagrams](docs/ARCHITECTURE.md)
- [Glossary](docs/CONTEXT.md)
