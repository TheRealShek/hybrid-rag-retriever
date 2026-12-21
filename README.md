# Hybrid RAG retriever

`hrr` is a Rust project for learning how retrieval systems find and rank passages from technical documentation. The goal is to compare keyword, vector, and hybrid search and return passages with citations.

Phase 1 is complete. The CLI imports Markdown and plain text into SQLite by tenant and source, parses structure with byte ranges (skipping leading YAML frontmatter and standalone HTML scaffolding), chunks passages within the pinned BGE-small-en-v1.5 256-token budget, and stores chunk metadata and BLAKE3 input hashes. Phase 2 (keyword search and evaluation) is next.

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

## Test corpora

`corpora/` holds Markdown documentation copied from upstream open-source projects solely for local ingestion, retrieval, and evaluation testing in `hrr`. Nothing else is done with them.

| Folder | Upstream source | Commit | License | Files |
|---|---|---|---|---:|
| `corpora/rust-lang-book` | https://github.com/rust-lang/book | `c976903459e37407cfa6964530ea3469957b3549` | Apache-2.0 / MIT | 112 |
| `corpora/rust-lang-reference` | https://github.com/rust-lang/reference | `e88e83147c199adbf35ebf3619278fb20d310037` | Apache-2.0 / MIT | 121 |
| `corpora/rust-lang-cargo` | https://github.com/rust-lang/cargo | `6467ce41c65e55eaef372dbd8bb1ad48fc1988c0` | Apache-2.0 / MIT | 99 |
| `corpora/tokio-rs-website` | https://github.com/tokio-rs/website | `71cdb3858fbb943843e8cf0e8baf547fe22180f7` | MIT | 19 |
