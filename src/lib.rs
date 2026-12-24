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
pub use eval::{VectorEvalError, VectorEvalMetadata, VectorEvalReport, run_eval_with_vectors};
pub use ingest::{
    BlockKind, Chunk, ChunkError, Chunker, DEFAULT_MAX_TOKENS, DEFAULT_TOKENIZER_BLAKE3,
    DEFAULT_TOKENIZER_PATH, DiscoveredSource, DiscoveryError, DocumentBlock, DocumentFailure,
    DocumentFormat, IngestError, IngestReport, ParsedDocument, TOKENIZER_ID, TOKENIZER_REVISION,
    discover_source, ingest, ingest_with_chunker, parse_document,
};
#[cfg(feature = "embeddings")]
pub use search::{BgePassageEncoder, EmbeddingError, VectorBuildError, VectorCorpusError};
pub use search::{
    Bm25Document, Bm25Hit, DEFAULT_BM25_B, DEFAULT_BM25_K1, DEFAULT_CANDIDATE_LIMIT,
    KEYWORD_INDEX_DIR, KeywordDocument, KeywordError, KeywordHit, KeywordIndex, ReferenceBm25,
    SIMPLE_LOWER_TOKENIZER, VectorDocument, VectorError, VectorHit, VectorIndex, VectorOccurrence,
    tokenize_simple,
};
