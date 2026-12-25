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
