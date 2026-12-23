mod bm25;
mod chunking;
mod discovery;
#[cfg(feature = "embeddings")]
mod embedding;
mod eval;
mod ingest;
mod keyword;
mod parsing;

pub use bm25::{
    Bm25Document, Bm25Hit, DEFAULT_BM25_B, DEFAULT_BM25_K1, ReferenceBm25, tokenize_simple,
};
pub use chunking::{
    Chunk, ChunkError, Chunker, DEFAULT_MAX_TOKENS, DEFAULT_TOKENIZER_BLAKE3,
    DEFAULT_TOKENIZER_PATH, TOKENIZER_ID, TOKENIZER_REVISION,
};
pub use discovery::{DiscoveredSource, DiscoveryError, discover_source};
#[cfg(feature = "embeddings")]
pub use embedding::{BgePassageEncoder, EmbeddingError};
pub use eval::{
    CategorySummary, EvalConfig, EvalError, EvalQuestion, EvalReport, EvidenceSpan, ModeReport,
    QuestionMetrics, RankedSpan, load_questions, run_eval, score_question,
};
pub use ingest::{DocumentFailure, IngestError, IngestReport, ingest, ingest_with_chunker};
pub use keyword::{
    DEFAULT_CANDIDATE_LIMIT, KEYWORD_INDEX_DIR, KeywordDocument, KeywordError, KeywordHit,
    KeywordIndex, SIMPLE_LOWER_TOKENIZER,
};
pub use parsing::{BlockKind, DocumentBlock, DocumentFormat, ParsedDocument, parse_document};
