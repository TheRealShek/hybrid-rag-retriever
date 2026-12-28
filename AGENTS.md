# Hybrid RAG retriever

I’m building `hrr` in Rust to learn how production RAG systems retrieve and rank passages from real documents. Answer generation is out of scope.

Follow [docs/SPEC.md](docs/SPEC.md) as the source of truth. Read and apply the `rust-conventions` skill for all Rust work. Also use learn-by-building skill throughout.

Keep all project documentation up to date. In the same change, update any affected README sections, specs, architecture diagrams, examples, and glossary entries. Verify that commands and links still work and that the docs distinguish current behavior from planned work.

Documentation rules:
- Keep [README.md](README.md) concise: status line, quickstart commands, required env vars, reference tests, doc links, and the corpora table. Put internals, formulas, and experiment notes in `docs/`.
- Keep docs binary and simple: state **current** behavior directly and label unbuilt work **Planned (Phase N)**. When behavior changes, replace outdated defaults instead of layering old and new prose together; move historical notes and ablations to [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).
- Keep [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) strictly top-down: high-level overview, crate/module layout, data/freshness model, pipeline deep dives in execution order, and planned work last. Update existing sections and diagrams when behavior changes instead of appending chronological phase dumps.
- Keep Mermaid diagrams clean: use `flowchart` with `subgraph` grouping where it clarifies boundaries, quote labels containing parentheses or brackets, and avoid HTML tags.
- Keep docs and code structurally aligned (without bloating): sync the module layout table against `src/`, CLI status, config defaults, and [docs/CONTEXT.md](docs/CONTEXT.md) terms; mark `--features embeddings` explicitly; and validate relative links and heading anchors before finishing.

Before each milestone, explain the main tradeoff. I’ll decide which parts to code myself and which to delegate.

Default retrieval experiments and test ingestions to one book, [The Rust Programming Language](corpora/rust-lang-book), under `workspace-a` / `rust-book`. Use only development questions explicitly scoped to that tenant and source. Keep experiment data separate from the main indexes. Expand to other corpora or held-out questions only when requested. This does not limit the automated Rust test suite.

Runtime assets:
- Run [scripts/setup-assets.sh](scripts/setup-assets.sh) once per machine and `source "${XDG_DATA_HOME:-$HOME/.local/share}/hrr/env.sh"` before vector/hybrid commands. Do not commit model weights or shared libraries to the repo, and do not store runtime assets in `/tmp/`.
- Keep the prepared Qwen3 encoder, external weights and tokenizer under `${XDG_DATA_HOME:-$HOME/.local/share}/hrr/models/qwen3-embedding-0.6b/`. `models/bge-small-en-v1.5/tokenizer.json` stays tracked for chunking and packing; `ORT_DYLIB_PATH` reuses the installed ONNX Runtime library (currently `/usr/lib/voxtype/cuda-13/libonnxruntime.so`); CUDA also needs system `libcudnn.so.9` (CPU works without it).
- Before editing [scripts/setup-assets.sh](scripts/setup-assets.sh), keep it idempotent and locked (`flock`), download atomically via temp file + `mv -fT` with `EXIT` cleanup, leave unchanged `env.sh` untouched (`cmp -s`), keep download revisions, sizes and SHA-256 checks in sync with the runtime BLAKE3 pins in `src/search/vector/embedding.rs` and `src/ingest/chunking.rs`, and verify with `bash -n scripts/setup-assets.sh`, `shellcheck scripts/setup-assets.sh`, and two consecutive runs.
