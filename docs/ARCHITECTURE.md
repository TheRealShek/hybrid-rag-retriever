# Hybrid RAG retriever architecture

See the [specification](SPEC.md) for the full implementation plan.

## Phase 1 SQLite import

The initial importer stores original UTF-8 bytes and a BLAKE3 revision under `tenant + source + relative path`. A file-level failure can leave its prior revision in place while successful changes commit in the same run. Before committing, the importer verifies that the source root still points to the scanned directory. If every file failed, it returns the failure report and rolls back.

```mermaid
flowchart TD
    Scan["Scan the requested source in path order"] --> Transaction["Begin SQLite transaction and bind source root"]
    Transaction --> Read["Read and validate each file"]
    Read -->|Valid| Save["Compare revision and save changes"]
    Read -->|File error| Retain["Report failure and retain any prior revision"]
    Read -->|Changed during read| Abort["Abort and roll back"]
    Save --> Verify["Verify root and finish the transaction"]
    Retain --> Verify
```

## Parsing and planned chunking

The parser exposes the ranges of an introduction and its code example separately. The chunker will use both ranges to decide whether the pair can travel together. The citation points into the original document, and the indexed input can add context.

```mermaid
flowchart TD
    Source["Original Markdown or plain text"] --> Blocks["Standalone parser: title, headings and block byte ranges"]
    Blocks --> Fit{"Does the group fit in 256 tokens with context?"}
    Fit -->|Yes| Keep["Keep the group together"]
    Fit -->|No| Split["Split at block, sentence or code-line boundaries"]
    Keep --> Chunk["Planned chunker: verify final token count"]
    Split --> Chunk
    Chunk --> Citation["Citation: document revision and original byte range"]
    Chunk --> Index["Index input: passage plus selected title and headings"]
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
