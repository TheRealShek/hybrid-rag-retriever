# Hybrid RAG retriever architecture

See the [specification](SPEC.md) for the full implementation plan.

## Code layout

- [CLI startup](../src/main.rs) parses [arguments](../src/cli/args.rs), dispatches to [command handlers](../src/cli.rs) and returns the exit status. The handlers use the library and format [text or JSON output](../src/cli/output.rs).
- [Ingestion](../src/ingest.rs) owns [discovery](../src/ingest/discovery.rs), [parsing](../src/ingest/parsing.rs) and [chunking](../src/ingest/chunking.rs). It passes chunks to the [corpus](../src/corpus.rs), which owns the SQLite schema and original text. [Corpus reads](../src/corpus/read.rs) expose one chunk identity for looking up text by tenant, source, document revision and byte range.
- [Search](../src/search.rs) groups [keyword retrieval](../src/search/keyword.rs) with its [reference BM25 scorer](../src/search/keyword/bm25.rs), and [vector retrieval](../src/search/vector.rs) with its optional [BGE encoder](../src/search/vector/embedding.rs). Both methods share result ordering and can use the same corpus lookup. The CLI defaults to keyword search and offers exact vector search and weighted hybrid ranking with the `embeddings` feature.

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

The parser exposes the ranges of an introduction and its code example separately, while [scaffolding detection](../src/ingest/parsing/scaffolding.rs) identifies leading YAML frontmatter and narrow HTML scaffolding spans (complete comments, empty `id` anchors, and bare `<dl>`, `</dl>`, `</Listing>` wrappers). The chunker uses both ranges to keep the pair together in a fresh chunk when they fit within the token budget (default 512 tokens) including the trimmed context prefix (capped at 25%) and special tokens, and suppresses emitted chunks whose non-whitespace bytes are entirely parser-confirmed scaffolding. Citations keep the full heading path and point into the original document bytes, while index inputs keep heading context for vector embeddings (and only prepend it to BM25 when `--keyword-context` is passed).

```mermaid
flowchart TD
    Source["Original Markdown or plain text"] --> Blocks["Parser: title, headings and block byte ranges"]
    Blocks --> Fit{"Does the group fit in the token budget (default 512) with context?"}
    Fit -->|Yes| Keep["Keep the group together"]
    Fit -->|No| Split["Split at block, sentence, code-line or token boundaries"]
    Keep --> Chunk["Chunker: recount final tokens and hash inputs with BLAKE3"]
    Split --> Chunk
    Chunk --> Citation["Citation: revision, full heading path and original byte range"]
    Chunk --> Index["Index input: context prefix, optional code label and passage"]
```

## Keyword search and evaluation (Phase 2)

After a committed import, `hrr ingest` compares the BLAKE3 corpus fingerprint stored alongside `keyword-index/` against `corpus.sqlite3` and rebuilds the Tantivy index if stale or missing (serialized with `flock`, built from one read-only SQLite snapshot into a unique staging directory, verified, and exchanged atomically on Linux via `RENAME_EXCHANGE`). `hrr search` performs the same freshness check before applying mandatory tenant and optional source filters. `hrr eval` hashes and parses `questions.jsonl` from a single read, reads evidence validation, the corpus fingerprint, and ideal DCG grades from one short SQLite snapshot before releasing the read transaction, then opens a pinned (`ReloadPolicy::Manual`) Tantivy reader, fingerprint, and directory size together under a shared publication lock (if stale, rebuilding and opening under the exclusive lock and returning `ConcurrentUpdate` if that post-rebuild fingerprint still differs from the SQLite snapshot). A copied data directory that omits `keyword-index.lock` needs a writable parent directory so the lock file can be created. Evaluation also runs vector and hybrid retrieval with the `embeddings` feature.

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

## Passage and query embeddings (Phase 3)

The optional `embeddings` feature exposes a library encoder that loads the pinned BGE tokenizer and ONNX artifact into an ONNX Runtime session. CPU is the default. CUDA modes profile a synthetic warm-up and report whether kernels ran on CUDA alone or on both providers. A CUDA allocation failure during inference halves the batch and retries in order. In `auto`, an unavailable provider or an allocation failure at batch size one switches the encoder to CPU. Passage batches are padded to their longest sequence and return vectors in input order. The query path prepends BGE’s retrieval instruction before tokenization and length validation. Ingestion follows the Phase 1 and 2 paths above. Vector snapshots are built explicitly.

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

```mermaid
flowchart LR
    Device["Device choice"] -->|"cpu"| CPU["CPU session"]
    Device -->|"cuda or auto"| Warmup["Profile a synthetic warm-up"]
    Warmup -->|"CUDA kernels observed"| GPU["CUDA session"]
    Warmup -->|"Unavailable in auto"| CPU
    GPU -->|"Memory exhausted at batch size one in auto"| CPU
```

## Exact vector search (Phase 3)

The library stores a supplied set of chunk embeddings in a fresh directory as fixed-width rows in `vectors.f32`, with occurrence-to-row mappings in `vector-map.sqlite3`. It reopens both files and validates the rows and references. The loaded index groups references by tenant and source. A search scans only eligible references, scores each by dot product, and retains up to 50 candidates. The snapshot builder streams ingested chunks from a single SQLite read transaction, embeds context and passage text in batches, and writes them to a fresh snapshot. The CLI builds into a fresh directory and opens that snapshot for vector search. The snapshot stores a fingerprint of the corpus and encoder in the mapping database. The CLI checks it against the live corpus and pinned encoder in the same read transaction that resolves result passages.

```mermaid
flowchart LR
    Corpus["SQLite chunks"] --> Batches["Embed context and text in batches"]
    Batches --> Snapshot["Vector file and SQLite mapping"]
    Snapshot --> Open["Load and validate rows"]
    Open --> Filter["Select tenant and sources"]
    Query["Query vector"] --> Score["Score eligible rows"]
    Filter --> Score
    Score --> Heap["Keep the best 50"]
    Heap --> Resolve["Check corpus fingerprint and load passage bytes"]
```

## Comparing retrieval modes

Evaluation captures the dev questions, evidence grades, and both fingerprints before opening the requested snapshots. The vector fingerprint is bound to the pinned encoder and the same SQLite read used to validate the evidence. Hybrid keeps both indexes pinned. It checks the corpus revision again when resolving fused candidates and releases that read before tokenizing.

```mermaid
flowchart LR
    Data["Questions and corpus snapshot"] --> BM25["BM25 candidates"]
    Data --> Vector["Embed query and score vectors on CPU"]
    BM25 --> Metrics["Shared evidence metrics"]
    Vector --> Metrics
    BM25 --> Fusion["Hybrid ranking"]
    Vector --> Fusion
    Fusion --> Metrics
    Fusion --> Packing["Pack and retain citation groups"]
    Packing --> Metrics
    Metrics --> Report["Raw and packed metrics"]
```

## Weighted hybrid ranking

Both searches apply the same tenant and source scope. Weighted reciprocal rank fusion merges candidates by chunk identity, with independent BM25 and vector weights defaulting to 1. Before returning passages, hybrid search verifies both indexes against a single corpus read. Hybrid search groups exact text matches from the fused candidates and keeps their citations. It packs whole passages into the budget by tokenizing the joined original text without model special tokens and skipping passages that do not fit. Immutable generation publication is planned.

```mermaid
flowchart TD
    Query["Pin one corpus version and scope the query"]
    Query --> Keyword["BM25 over eligible chunks"]
    Query --> Vector["Embed the query and score eligible vectors"]
    Keyword -->|Top 50| Fuse["Fuse ranks by occurrence ID using weighted RRF"]
    Vector -->|Top 50| Fuse
    Fuse --> Resolve["Verify snapshots and load passage text"]
    Resolve --> Group["Group identical text and retain citations"]
    Group --> Pack["Pack whole passages into the token budget"]
```
