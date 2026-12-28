mod fusion;
#[cfg(feature = "embeddings")]
mod hybrid;
mod keyword;
#[cfg(feature = "embeddings")]
mod reranker;
#[cfg(feature = "embeddings")]
pub use reranker::Nemotron;
mod vector;

pub use fusion::{
    DEFAULT_CONVEX_ALPHA, DEFAULT_RRF_K, FusedHit, Fusion, InvalidConvexAlpha,
    InvalidRrfRankConstant, InvalidRrfWeights, MinMaxConvex, WeightedRrf,
};
#[cfg(feature = "embeddings")]
pub use hybrid::{
    DEFAULT_CONTEXT_BUDGET, HybridError, HybridPassage, HybridSearch, MAX_CONTEXT_BUDGET,
    PackedContext, PackedPassage, PackingError, search_hybrid,
};
#[cfg(feature = "embeddings")]
pub(crate) use hybrid::{HybridRanking, load_context_tokenizer, rank_hybrid};
pub use keyword::{
    Bm25Document, Bm25Hit, DEFAULT_BM25_B, DEFAULT_BM25_K1, DEFAULT_FUNCTION_WORD_WEIGHT,
    DEFAULT_HEADING_CONTEXT_WEIGHT, DEFAULT_XQUAD_GAMMA, DEFAULT_XQUAD_LAMBDA,
    ENGLISH_FUNCTION_WORDS, KEYWORD_INDEX_DIR, KeywordDocument, KeywordError, KeywordHit,
    KeywordHitExplanation, KeywordIndex, KeywordMergeHitExplanation, KeywordPassageContext,
    KeywordSearchExplanation, KeywordSearchOptions, KeywordTermExplanation, MAX_SUBQUERIES,
    MergedHitScore, ReferenceBm25, SIMPLE_LOWER_TOKENIZER, is_function_word,
    split_multi_intent_query, tokenize_simple,
};
pub(crate) use keyword::{IndexSnapshot, build_and_open_snapshot, open_snapshot};
pub use vector::{
    EMBEDDING_DIMENSIONS, VectorDocument, VectorError, VectorHit, VectorIndex, VectorOccurrence,
};
#[cfg(feature = "embeddings")]
pub use vector::{
    EmbeddingDevice, EmbeddingError, QwenPassageEncoder, VectorBuildError, VectorCorpusError,
    VectorPassageDetail,
};

/// Default candidate depth per retrieval method (from `docs/SPEC.md`).
pub const DEFAULT_CANDIDATE_LIMIT: usize = 50;

/// Shared deterministic ranking order from `docs/SPEC.md`: descending score, then
/// ascending source ID, relative path, start byte, and end byte.
fn compare_ranked_hits(
    left: (f32, &str, &str, usize, usize),
    right: (f32, &str, &str, usize, usize),
) -> std::cmp::Ordering {
    right
        .0
        .total_cmp(&left.0)
        .then_with(|| {
            left.1
                .cmp(right.1)
        })
        .then_with(|| {
            left.2
                .cmp(right.2)
        })
        .then_with(|| {
            left.3
                .cmp(&right.3)
        })
        .then_with(|| {
            left.4
                .cmp(&right.4)
        })
}
