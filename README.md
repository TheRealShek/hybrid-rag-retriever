# Hybrid RAG retriever

`hrr` is a Rust project for learning how retrieval systems find and rank passages from technical documentation. The goal is to compare keyword, vector, and hybrid search and return passages with citations.

Phase 1 is in progress. The CLI imports Markdown and plain text into SQLite by tenant and source. The library parser tracks byte ranges in the original files. Chunking and search are planned.

## Try it

From the repository root on Linux, import the project docs:

```sh
cargo run --locked -- ingest ./docs --tenant demo --source project-docs
```

The command writes to `.hrr/corpus.sqlite3`. Run it again to see unchanged files counted without creating duplicate rows. Use `--data-dir` to choose a directory outside the source tree.

## Project docs

- [Specification and roadmap](docs/SPEC.md)
- [Architecture diagrams](docs/ARCHITECTURE.md)
- [Glossary](docs/CONTEXT.md)
