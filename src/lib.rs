mod corpus;
mod eval;
mod ingest;
mod search;

pub use corpus::{ChunkLocation, CorpusReadError, load_chunk_texts};
pub use eval::{
    CategorySummary, EvalConfig, EvalError, EvalQuestion, EvalReport, EvidenceSpan, ModeReport,
    QuestionMetrics, RankedSpan, load_questions, run_eval, score_question,
};
#[cfg(feature = "embeddings")]
pub use eval::{
    HybridEvalError, HybridEvalOptions, HybridEvalReport, HybridPackingReport, QuestionPacking,
    RerankReport, VectorEvalError, VectorEvalMetadata, VectorEvalReport, run_eval_with_hybrid,
    run_eval_with_vectors,
};
pub use ingest::{
    BlockKind, Chunk, ChunkError, Chunker, DEFAULT_MAX_TOKENS, DEFAULT_TOKENIZER_BLAKE3,
    DEFAULT_TOKENIZER_PATH, DiscoveredSource, DiscoveryError, DocumentBlock, DocumentFailure,
    DocumentFormat, IngestError, IngestReport, ParsedDocument, TOKENIZER_ID, TOKENIZER_REVISION,
    discover_source, ingest, ingest_with_chunker, ingest_with_context_labels, parse_document,
};
pub use search::{
    Bm25Document, Bm25Hit, DEFAULT_BM25_B, DEFAULT_BM25_K1, DEFAULT_CANDIDATE_LIMIT,
    DEFAULT_CONVEX_ALPHA, DEFAULT_FUNCTION_WORD_WEIGHT, DEFAULT_HEADING_CONTEXT_WEIGHT,
    DEFAULT_RRF_K, DEFAULT_XQUAD_GAMMA, DEFAULT_XQUAD_LAMBDA, EMBEDDING_DIMENSIONS,
    ENGLISH_FUNCTION_WORDS, FusedHit, Fusion, InvalidConvexAlpha, InvalidRrfRankConstant,
    InvalidRrfWeights, KEYWORD_INDEX_DIR, KeywordDocument, KeywordError, KeywordHit,
    KeywordHitExplanation, KeywordIndex, KeywordMergeHitExplanation, KeywordPassageContext,
    KeywordSearchExplanation, KeywordSearchOptions, KeywordTermExplanation, MAX_SUBQUERIES,
    MergedHitScore, MinMaxConvex, ReferenceBm25, SIMPLE_LOWER_TOKENIZER, VectorDocument,
    VectorError, VectorHit, VectorIndex, VectorOccurrence, WeightedRrf, is_function_word,
    split_multi_intent_query, tokenize_simple,
};
#[cfg(feature = "embeddings")]
pub use search::{
    DEFAULT_CONTEXT_BUDGET, EmbeddingDevice, EmbeddingError, HybridError, HybridPassage,
    HybridSearch, MAX_CONTEXT_BUDGET, Nemotron, PackedContext, PackedPassage, PackingError,
    QwenPassageEncoder, VectorBuildError, VectorCorpusError, VectorPassageDetail, search_hybrid,
};
