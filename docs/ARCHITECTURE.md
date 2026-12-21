# Hybrid RAG retriever architecture

See the [specification](SPEC.md) for the full implementation plan.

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

## Planned hybrid search

The planned hybrid path applies the same tenant and optional source scope to both rankings before either method takes its top results.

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
