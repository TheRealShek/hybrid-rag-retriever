# Hybrid RAG retriever architecture

See the [specification](SPEC.md) for the full implementation plan.

## Code layout

- [CLI startup](../src/main.rs) parses [arguments](../src/cli/args.rs), dispatches to [command handlers](../src/cli.rs) and returns the exit status. The handlers use the library and format [text or JSON output](../src/cli/output.rs).
- [Ingestion](../src/ingest.rs) reads source files and passes chunks to the [corpus](../src/corpus.rs), which owns the SQLite schema and original text. [Corpus reads](../src/corpus/read.rs) expose one chunk identity for looking up text by tenant, source, document revision and byte range.
- [Keyword retrieval](../src/keyword.rs) builds and searches Tantivy from a corpus snapshot. The [reference BM25 scorer](../src/keyword/bm25.rs) lives alongside it.
- [Vector retrieval](../src/vector.rs) owns its vector file, row mapping and exact search. The [BGE encoder](../src/vector/embedding.rs) lives alongside it under the optional `embeddings` feature.
- [Search ordering](../src/search.rs) is shared by both retrieval methods. A vector hit and keyword hit can use the same corpus lookup. The CLI currently runs the keyword path.

## Phase 1 SQLite import

The importer stores original UTF-8 bytes, a BLAKE3 revision, and derived chunk rows under `tenant + source + relative path`. Before parsing or chunking, it compares both the document revision and the versioned chunking configuration hash so unchanged runs skip work. A file-level read, UTF-8, or chunking failure leaves any prior revision and its chunks in place while successful changes commit in the same run. Before committing, the importer verifies that the source root still points to the scanned directory. If every file failed, it returns the failure report and rolls back.

```mermaid
flowchart TD
    Scan["Scan the requested source in path order"] --> Transaction["Begin SQLite transaction and bind source root"]
    Transaction --> Read["Read each file and check revision + config hash"]
    Read -->|Unchanged| Skip["Count unchanged and skip re-chunking"]
    Read -->|New or changed| Chunk["Parse structure and chunk with pinned BGE tokenizer"]
    Chunk -->|Valid| Save["Save document, replace chunks and update config state"]
    Read -->|File error| Retain["Report failure and retain any prior revision"]
    Chunk -->|Error| Retain
    Read -->|Changed during read| Abort["Abort and roll back"]
    Skip --> Verify["Verify root and finish the transaction"]
    Save --> Verify
    Retain --> Verify
```

## Parsing and chunking

The parser exposes the ranges of an introduction and its code example separately, while `src/parsing/scaffolding.rs` detects leading YAML frontmatter and narrow HTML scaffolding spans (complete comments, empty `id` anchors, and bare `<dl>`, `</dl>`, `</Listing>` wrappers). The chunker uses both ranges to keep the pair together in a fresh chunk when they fit within 256 tokens including the trimmed context prefix (capped at 25%) and special tokens, and suppresses emitted chunks whose non-whitespace bytes are entirely parser-confirmed scaffolding. Citations keep the full heading path and point into the original document bytes, while index inputs prepend the context prefix (and code language label on split code fragments) separately.

```mermaid
flowchart TD
    Source["Original Markdown or plain text"] --> Blocks["Parser: title, headings and block byte ranges"]
    Blocks --> Fit{"Does the group fit in 256 tokens with context?"}
    Fit -->|Yes| Keep["Keep the group together"]
    Fit -->|No| Split["Split at block, sentence, code-line or token boundaries"]
    Keep --> Chunk["Chunker: recount final tokens and hash inputs with BLAKE3"]
    Split --> Chunk
    Chunk --> Citation["Citation: revision, full heading path and original byte range"]
    Chunk --> Index["Index input: context prefix, optional code label and passage"]
```

## Keyword search and evaluation (Phase 2)

After a committed import, `hrr ingest` compares the BLAKE3 corpus fingerprint stored alongside `keyword-index/` against `corpus.sqlite3` and rebuilds the Tantivy index if stale or missing (serialized with `flock`, built from one read-only SQLite snapshot into a unique staging directory, verified, and exchanged atomically on Linux via `RENAME_EXCHANGE`). `hrr search` performs the same freshness check before applying mandatory tenant and optional source filters. `hrr eval` hashes and parses `questions.jsonl` from a single read, reads evidence validation, the corpus fingerprint, and ideal DCG grades from one short SQLite snapshot before releasing the read transaction, then opens a pinned (`ReloadPolicy::Manual`) Tantivy reader, fingerprint, and directory size together under a shared publication lock (if stale, rebuilding and opening under the exclusive lock and returning `ConcurrentUpdate` if that post-rebuild fingerprint still differs from the SQLite snapshot). A copied data directory that omits `keyword-index.lock` needs a writable parent directory so the lock file can be created. Unavailable modes (`vector`, `hybrid`) are reported explicitly until Phases 3 and 4 land.

```mermaid
flowchart TD
    DB["corpus.sqlite3 (one read snapshot)"] --> FP["Compute corpus BLAKE3 fingerprint"]
    FP --> Check{"keyword-index/corpus.blake3 matches?"}
    Check -->|No| Build["Lock, stage Tantivy index, verify, atomic exchange"]
    Check -->|Yes| Open["Open Tantivy keyword-index"]
    Build --> Open
    Open --> Query["hrr search / hrr eval (tenant + optional source filter)"]
    Query --> Score["Rank BM25 (ties broken deterministically)"]
    Score --> Eval["Score Recall@5, Hit@5, MRR, nDCG@5 vs pinned SQLite grades"]
```

## CPU passage and query embeddings (Phase 3)

The optional `embeddings` feature exposes a library encoder that loads the pinned BGE tokenizer and ONNX artifact into a CPU session. Passage batches are padded to their longest sequence and return vectors in input order. The query path prepends BGE’s retrieval instruction before tokenization and length validation. Ingestion and search still follow the Phase 1 and 2 paths above.

```mermaid
flowchart TD
    Passages["Passage batch"] --> Tokens["Tokenize with special tokens and check each length"]
    Query["One query"] --> Instruction["Prepend the retrieval instruction"]
    Instruction --> Tokens
    Tokens --> Pad["Right-pad to the longest sequence"]
    Pad --> Inputs["Build input IDs, attention masks and token type IDs"]
    Inputs --> Model["Run BGE on CPU"]
    Model --> CLS["Take the first token from each sequence's last hidden state"]
    CLS --> Vector["L2-normalize each 384-element vector"]
```

## Exact vector search (Phase 3)

The library stores a supplied set of chunk embeddings in a fresh directory as fixed-width rows in `vectors.f32`, with occurrence-to-row mappings in `vector-map.sqlite3`. It reopens both files and validates the rows and references. The loaded index groups references by tenant and source. A search scans only eligible references, scores each by dot product, and retains up to 50 candidates. Corpus-to-vector builds and CLI search are the next integration step.

```mermaid
flowchart LR
    Snapshot["Vector file and SQLite mapping"] --> Open["Load and validate rows"]
    Open --> Filter["Select tenant and sources"]
    Query["Query vector"] --> Score["Score eligible rows"]
    Filter --> Score
    Score --> Heap["Keep the best 50"]
```

## Planned hybrid search

The planned hybrid path (Phases 3 and 4) adds dense BGE vectors alongside the implemented BM25 path and applies the same tenant and optional source scope to both rankings before either method takes its top results. Immutable multi-generation publication lands in Phase 5.

```mermaid
flowchart TD
    Query["Pin one corpus version and scope the query"]
    Query --> Keyword["BM25 over eligible chunks"]
    Query --> Vector["Embed the query and score eligible vectors"]
    Keyword -->|Top 50| Fuse["Fuse ranks by occurrence ID using RRF"]
    Vector -->|Top 50| Fuse
    Fuse --> Pack["Merge identical passages and pack within budget"]
    Pack --> Result["Ranked passages, citations and token count"]
```
