# Document retrieval

A caller asks a question within one tenant and receives ranked passages with their sources.

## Language

**Tenant** is the boundary that determines which documents a search may retrieve.

**Workspace** is the tenant in our reference workload. Several applications can search the same workspace when authorized.

**Source** is a collection of documents managed together within one tenant. Each source can be synchronized independently.

**Ingestion** adds new documents and updates existing ones. **Synchronization** also removes documents confirmed missing from a source.

**Corpus** is the collection of documents available for retrieval within a given scope.

**Published version** is the complete state of the corpus visible to a search. A search reads one version even if an update finishes while it runs.

**Document** is a source item that can change over time. Two documents can contain identical text.

**Chunk** is a passage taken from a particular document. Identical wording in two places can represent two distinct chunks.

**Structure-aware chunking** uses headings, paragraphs and other document boundaries to keep related material together.

**Semantic chunking** uses changes in meaning between nearby passages to choose where to split.

**Context** is the document title and enclosing headings that help explain a passage in isolation.

**Term contribution** is the amount an analyzed query term adds to a BM25 result's score, including any weighted search label match.

**Similarity gap** (`gap_from_top`) is the highest vector score for a query minus the current result's score. The first result and any ties have a gap of zero.

**Search label** is a short generated phrase about a chunk’s topic and developer task. Contextual ingestion reads frozen labels. Only legacy caches without questions prepend the label to the vector input. BM25 indexes the fitted label in a separate field weighted at `0.25`.

**Index text** is the text a retrieval method uses to find a chunk. It can include context alongside the original passage.

**Question vectors** represent three generated questions per passage. Each competes with the passage vector for a single result slot. The winning question appears in vector `--explain` as `matched_question`.

**Embedding** is a numeric vector produced by a model from text. Vector search compares embeddings to rank passages by similarity.

**Vector snapshot** stores embedding rows (`vectors.f32`) and their chunk locations (`vector-map.sqlite3`) for one read of the corpus. The locations let search results resolve to the original passages. Search and evaluation check the snapshot’s corpus and encoder fingerprint before scoring, regardless of whether embeddings ran on CPU or CUDA.

**Last-token pooling** uses the hidden state at the final end-of-sequence token (EOS) to represent the input. Qwen3 produces 1,024 values per passage or query.

**L2 normalization** scales a vector to length one, so the dot product between two normalized vectors equals their cosine similarity.

**Execution provider** is the ONNX Runtime backend that runs a model operation. A CUDA session can run some operations on CPU. A profiled warm-up records the provider used by each executed kernel.

**Padding** fills unused token slots so passages of different lengths can share a batch. The attention mask tells the model which slots to ignore.

**Retrieval instruction** is the text prefix Qwen3 uses on queries so it can encode them for passage retrieval.

**Exact vector search** scores every eligible occurrence to find the highest-scoring vectors.

**Candidate** is a chunk a retrieval method selects for possible inclusion in the final results.

**Token budget** is the maximum number of tokens the caller allows for joined passage text. Hybrid search counts the text with the pinned tokenizer and skips whole passages that would exceed the budget.

**Relevant evidence** is source material that helps answer a particular question. A question may require evidence from several passages.

**Evidence span** is a passage marked in a specific document revision for evaluating a question. Its location stays fixed when chunk boundaries change. An **evidence requirement** is satisfied by covering an ungrouped span or any one span in a named group of interchangeable passages. Hybrid evaluation tracks which requirements are covered before and after packing.

**Required fact** is one part of an answer in the [isolated evaluation](SPEC.md#isolated-cargo-evaluation). Any listed passage can supply it. One passage can supply several facts.

**Coverage-aware merge** combines independent subquery rankings for a fixed slot budget by first picking one unseen hit covering each subquery (skipping subqueries already represented by a selected hit in their own top 5), then filling remaining slots round-robin.

**Unanswerable question** is a question whose answer is absent from the searchable material in the selected workspace.

**Min-max convex fusion** normalizes each retriever's returned scores to `[0, 1]` using its own min and max (mapping single-item or constant lists to `1.0` and missing hits to `0.0`), then combines them as `alpha * norm(bm25) + (1 - alpha) * norm(vector)` (default `alpha = 0.5`).

**Cross-encoder reranking** scores a query and a candidate passage together. Hybrid search and eval rerank the top 20 fused candidates by default. Nemotron returns a raw relevance score (logit) for each pair. A higher score ranks earlier within the rescored prefix. The reranker can promote a retrieved passage but cannot recover one missing from that prefix.

**Weighted reciprocal rank fusion (RRF)** combines rankings by adding `weight / (60 + rank)` for each list that contributes a chunk. This is the default fusion method. Both weights default to 1.

**Corpus fingerprint** is the BLAKE3 hash summarizing the indexed corpus state (and encoder identity for vector snapshots). Derived indexes store it so stale reads fail closed or trigger a verified rebuild.

**Occurrence ID** identifies a specific chunk occurrence by tenant, source, relative path, document revision, and byte range `[start, end)`.

**Scaffolding** is non-content markup detected by the parser (leading YAML frontmatter, complete HTML comments, empty `id` anchors, and bare `<dl>`, `</dl>`, `</Listing>` wrappers). Chunks containing only scaffolding are suppressed without modifying original document bytes.

**Duplicate slots** counts repeated exact passage text appearing in raw top evaluation results before deduplication.

**Generation** *(Phase 5, planned)* is an immutable directory holding a complete published snapshot (SQLite DB, Tantivy index, vectors, and manifest), switched atomically by updating the active pointer.
