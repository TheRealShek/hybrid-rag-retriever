mod packing;

pub use packing::{
    DEFAULT_CONTEXT_BUDGET, MAX_CONTEXT_BUDGET, PackedContext, PackedPassage, PackingError,
};

use std::path::Path;
use std::time::{Duration, Instant};

use super::vector::EMBEDDING_DIMENSIONS;
use super::{
    DEFAULT_CANDIDATE_LIMIT, FusedHit, KeywordError, VectorCorpusError, VectorError, VectorIndex,
    WeightedRrf, open_snapshot,
};
use crate::{ChunkLocation, CorpusReadError, corpus};

/// Errors from searching and resolving a hybrid ranking.
#[derive(Debug, thiserror::Error)]
pub enum HybridError {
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
}

/// Hybrid results and the time spent in each ranking stage.
pub struct HybridSearch {
    pub passages: Vec<HybridPassage>,
    pub keyword_time: Duration,
    pub vector_time: Duration,
    pub fusion_time: Duration,
}

/// Retrieve and fuse up to 50 candidates from each scoped index.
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
    fusion: WeightedRrf,
    limit: usize,
) -> Result<HybridSearch, HybridError> {
    let keyword_snapshot = open_snapshot(data_dir)?.ok_or(HybridError::KeywordSnapshot)?;
    let (tenant, sources) = scope;

    let started = Instant::now();
    let bm25 = keyword_snapshot
        .index
        .search(
            query,
            tenant,
            (!sources.is_empty()).then_some(sources),
            DEFAULT_CANDIDATE_LIMIT,
        )?;
    let keyword_time = started.elapsed();
    let started = Instant::now();
    let vectors = vector_index.search(query_vector, tenant, sources)?;
    let vector_time = started.elapsed();

    let started = Instant::now();
    let mut fused = fusion.fuse(
        bm25.iter()
            .map(super::KeywordHit::location),
        vectors
            .iter()
            .map(|hit| {
                hit.occurrence
                    .borrowed()
            }),
    );
    fused.truncate(limit);
    let fusion_time = started.elapsed();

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
    let texts = corpus::load_chunk_texts_from(
        &transaction,
        fused
            .iter()
            .map(|hit| {
                hit.location
                    .clone()
            }),
    )?;

    let passages = fused
        .into_iter()
        .zip(texts)
        .map(|(hit, text)| {
            let FusedHit {
                location,
                score,
                bm25_rank,
                vector_rank,
            } = hit;
            HybridPassage {
                hit: FusedHit {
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
                },
                text,
            }
        })
        .collect();

    Ok(HybridSearch {
        passages,
        keyword_time,
        vector_time,
        fusion_time,
    })
}
