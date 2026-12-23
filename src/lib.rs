mod chunking;
mod corpus;
mod discovery;
mod eval;
mod ingest;
mod keyword;
mod parsing;
mod search;
mod vector;

pub use chunking::{
    Chunk, ChunkError, Chunker, DEFAULT_MAX_TOKENS, DEFAULT_TOKENIZER_BLAKE3,
    DEFAULT_TOKENIZER_PATH, TOKENIZER_ID, TOKENIZER_REVISION,
};
pub use corpus::{ChunkLocation, CorpusReadError, load_chunk_texts};
pub use discovery::{DiscoveredSource, DiscoveryError, discover_source};
pub use eval::{
    CategorySummary, EvalConfig, EvalError, EvalQuestion, EvalReport, EvidenceSpan, ModeReport,
    QuestionMetrics, RankedSpan, load_questions, run_eval, score_question,
};
pub use ingest::{DocumentFailure, IngestError, IngestReport, ingest, ingest_with_chunker};
pub use keyword::{
    Bm25Document, Bm25Hit, DEFAULT_BM25_B, DEFAULT_BM25_K1, KEYWORD_INDEX_DIR, KeywordDocument,
    KeywordError, KeywordHit, KeywordIndex, ReferenceBm25, SIMPLE_LOWER_TOKENIZER, tokenize_simple,
};
pub use parsing::{BlockKind, DocumentBlock, DocumentFormat, ParsedDocument, parse_document};
pub use search::DEFAULT_CANDIDATE_LIMIT;
#[cfg(feature = "embeddings")]
pub use vector::{BgePassageEncoder, EmbeddingError};
pub use vector::{VectorDocument, VectorError, VectorHit, VectorIndex, VectorOccurrence};
