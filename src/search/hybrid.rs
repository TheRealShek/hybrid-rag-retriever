mod packing;
pub(crate) use packing::load_context_tokenizer;

pub use packing::{
    DEFAULT_CONTEXT_BUDGET, MAX_CONTEXT_BUDGET, PackedContext, PackedPassage, PackingError,
};

use std::path::Path;
use std::time::{Duration, Instant};

use super::vector::EMBEDDING_DIMENSIONS;
use super::{
    DEFAULT_CANDIDATE_LIMIT, FusedHit, Fusion, KeywordError, KeywordIndex, VectorCorpusError,
    VectorError, VectorIndex, open_snapshot,
};
use crate::{ChunkLocation, CorpusReadError, corpus};

/// Errors from searching and resolving a hybrid ranking.
#[derive(Debug, thiserror::Error)]
pub enum HybridError {
    #[error("reranking hybrid results")]
    Rerank(#[from] super::EmbeddingError),
    #[error("keyword index is missing or stale; run BM25 search to refresh it")]
    KeywordSnapshot,
    #[error(transparent)]
    Keyword(#[from] KeywordError),
    #[error(transparent)]
    Vector(#[from] VectorError),
    #[error(transparent)]
    VectorSnapshot(#[from] VectorCorpusError),
    #[error(transparent)]
    Corpus(#[from] CorpusReadError),
}

/// A ranked chunk and its original corpus text.
pub struct HybridPassage {
    pub hit: FusedHit,
    pub text: String,
    pub rerank_score: Option<f32>,
}

impl HybridPassage {
    /// Return the logit for reranked passages or the fusion score for untouched candidates.
    pub fn score(&self) -> f64 {
        self.rerank_score
            .map_or(
                self.hit
                    .score,
                f64::from,
            )
    }
}

/// Hybrid results and the time spent in each ranking stage.
pub struct HybridSearch {
    pub passages: Vec<HybridPassage>,
    pub keyword_time: Duration,
    pub vector_time: Duration,
    pub fusion_time: Duration,
    pub rerank_time: Duration,
}

/// Retrieve, fuse and rerank up to 50 candidates from each scoped index.
///
/// # Errors
///
/// Returns an error if retrieval or corpus reads fail, or the indexes do not
/// match the same current corpus and encoder.
pub fn search_hybrid(
    data_dir: &Path,
    vector_index: &VectorIndex,
    query: &str,
    query_vector: &[f32; EMBEDDING_DIMENSIONS],
    scope: (&str, &[&str]),
    fusion: Fusion,
    reranker: &mut super::Nemotron,
) -> Result<HybridSearch, HybridError> {
    let keyword_snapshot = open_snapshot(data_dir)?.ok_or(HybridError::KeywordSnapshot)?;
    let ranking = rank_hybrid(
        &keyword_snapshot.index,
        vector_index,
        query,
        query_vector,
        scope,
        fusion,
        DEFAULT_CANDIDATE_LIMIT,
    )?;

    // Validate both ranked snapshots and resolve citations from the same read.
    let mut connection = corpus::open_for_read(data_dir).map_err(CorpusReadError::from)?;
    let transaction = connection
        .transaction()
        .map_err(CorpusReadError::from)?;
    if corpus::corpus_fingerprint(&transaction).map_err(CorpusReadError::from)?
        != keyword_snapshot.fingerprint
    {
        return Err(HybridError::KeywordSnapshot);
    }
    vector_index.verify_fingerprint(
        &VectorIndex::fingerprint_corpus(&transaction).map_err(CorpusReadError::from)?,
    )?;
    let mut results = ranking.resolve(&transaction)?;
    drop(transaction);

    let started = Instant::now();
    reranker.rerank(query, &mut results.passages)?;
    results.rerank_time = started.elapsed();
    Ok(results)
}

/// Owns ranked locations so evaluation can resolve them after all queries have run.
pub(crate) struct HybridRanking {
    hits: Vec<FusedHit>,
    keyword_time: Duration,
    vector_time: Duration,
    fusion_time: Duration,
}

pub(crate) fn rank_hybrid(
    keyword_index: &KeywordIndex,
    vector_index: &VectorIndex,
    query: &str,
    query_vector: &[f32; EMBEDDING_DIMENSIONS],
    scope: (&str, &[&str]),
    fusion: Fusion,
    candidate_limit: usize,
) -> Result<HybridRanking, HybridError> {
    let (tenant, sources) = scope;

    let started = Instant::now();
    // Preserve unweighted single-query BM25 for hybrid retrieval.
    let bm25 = keyword_index.search_with_options(
        query,
        tenant,
        (!sources.is_empty()).then_some(sources),
        candidate_limit,
        &crate::search::KeywordSearchOptions::baseline(),
    )?;
    let keyword_time = started.elapsed();
    let started = Instant::now();
    let vectors = vector_index.search_with_limit(query_vector, tenant, sources, candidate_limit)?;
    let vector_time = started.elapsed();

    let started = Instant::now();
    let fused = fusion.fuse_scored(
        bm25.iter()
            .map(|hit| (hit.location(), f64::from(hit.score))),
        vectors
            .iter()
            .map(|hit| {
                (
                    hit.occurrence
                        .borrowed(),
                    f64::from(hit.score),
                )
            }),
    );
    let fusion_time = started.elapsed();

    let hits = fused
        .into_iter()
        .map(|hit| {
            let FusedHit {
                location,
                score,
                bm25_rank,
                vector_rank,
            } = hit;
            FusedHit {
                location: ChunkLocation {
                    tenant_id: location
                        .tenant_id
                        .to_owned(),
                    source_id: location
                        .source_id
                        .to_owned(),
                    relative_path: location
                        .relative_path
                        .to_owned(),
                    revision: location.revision,
                    start_byte: location.start_byte,
                    end_byte: location.end_byte,
                },
                score,
                bm25_rank,
                vector_rank,
            }
        })
        .collect();
    Ok(HybridRanking {
        hits,
        keyword_time,
        vector_time,
        fusion_time,
    })
}

impl HybridRanking {
    pub(crate) fn resolve(
        self,
        connection: &rusqlite::Connection,
    ) -> Result<HybridSearch, CorpusReadError> {
        let texts = corpus::load_chunk_texts_from(
            connection,
            self.hits
                .iter()
                .map(|hit| {
                    hit.location
                        .borrowed()
                }),
        )?;
        let passages = self
            .hits
            .into_iter()
            .zip(texts)
            .map(|(hit, text)| HybridPassage {
                hit,
                text,
                rerank_score: None,
            })
            .collect();
        Ok(HybridSearch {
            passages,
            keyword_time: self.keyword_time,
            vector_time: self.vector_time,
            fusion_time: self.fusion_time,
            rerank_time: Duration::ZERO,
        })
    }
}
