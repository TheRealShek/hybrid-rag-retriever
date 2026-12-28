use super::{
    EvalConfig, EvalDataset, EvalError, EvalQuestion, EvalReport, ModeReport, RankedSpan,
    aggregate_mode_report, evaluate_modes, evaluate_questions,
};
use crate::search::{
    EmbeddingError, QwenPassageEncoder, VectorCorpusError, VectorError, VectorIndex,
};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Serialize;

/// Errors from an evaluation that includes CPU vector retrieval.
#[derive(Debug, thiserror::Error)]
pub enum VectorEvalError {
    #[error(transparent)]
    Eval(#[from] EvalError),
    #[error("opening vector snapshot at {path}; use hrr build-vectors to create one")]
    Snapshot {
        path: PathBuf,
        #[source]
        source: VectorError,
    },
    #[error(transparent)]
    Corpus(#[from] VectorCorpusError),
    #[error("embedding evaluation question {id}")]
    Query {
        id: String,
        #[source]
        source: EmbeddingError,
    },
    #[error("ranking evaluation question {id}")]
    Ranking {
        id: String,
        #[source]
        source: VectorError,
    },
}

/// A retrieval evaluation with vector snapshot details.
#[derive(Clone, Debug, Serialize)]
pub struct VectorEvalReport {
    #[serde(flatten)]
    pub report: EvalReport,
    pub vector: VectorEvalMetadata,
}

/// Reproducibility information for CPU vector evaluation.
#[derive(Clone, Debug, Serialize)]
pub struct VectorEvalMetadata {
    pub model: &'static str,
    pub model_revision: &'static str,
    pub device: &'static str,
    pub snapshot_fingerprint: String,
}

/// Evaluate the requested modes using a prebuilt CPU vector snapshot.
///
/// # Errors
///
/// Returns an error for invalid inputs, missing or stale snapshots, or retrieval
/// failures. Vector evaluation supports up to 50 candidates per question.
pub fn run_eval_with_vectors(
    config: &EvalConfig,
    snapshot: &Path,
    encoder: &mut QwenPassageEncoder,
) -> Result<VectorEvalReport, VectorEvalError> {
    if !config
        .modes
        .iter()
        .any(|mode| mode == "vector")
    {
        return Err(EvalError::InvalidInput(
            "vector evaluation requires modes to include vector".into(),
        )
        .into());
    }
    let dataset = EvalDataset::load(config, true)?;
    let (index, fingerprint) = open_eval_vector(&dataset, snapshot)?;
    let vector_report = evaluate_vector_questions(config, &dataset, &index, encoder)?;

    Ok(VectorEvalReport {
        report: evaluate_modes(config, dataset, vec![vector_report], None)?,
        vector: VectorEvalMetadata::new(fingerprint, encoder.device()),
    })
}

impl VectorEvalMetadata {
    pub(super) fn new(snapshot_fingerprint: String, device: &'static str) -> Self {
        Self {
            model: "onnx-community/Qwen3-Embedding-0.6B-ONNX",
            model_revision: "c25a394dd583836952667c12f008335071b3f43d",
            device,
            snapshot_fingerprint,
        }
    }
}

pub(super) fn open_eval_vector(
    dataset: &EvalDataset,
    snapshot: &Path,
) -> Result<(VectorIndex, String), VectorEvalError> {
    let fingerprint = dataset
        .vector_digest
        .as_deref()
        .ok_or(VectorCorpusError::StaleSnapshot)?;
    let index = VectorIndex::open(snapshot).map_err(|source| VectorEvalError::Snapshot {
        path: snapshot.to_owned(),
        source,
    })?;
    index.verify_fingerprint(fingerprint)?;
    Ok((index, fingerprint.to_owned()))
}

pub(super) fn evaluate_vector_questions(
    config: &EvalConfig,
    dataset: &EvalDataset,
    index: &VectorIndex,
    encoder: &mut QwenPassageEncoder,
) -> Result<ModeReport, VectorEvalError> {
    // Time query embedding and ranking together, excluding index startup and scoring.
    let mut per_question = evaluate_questions(dataset, config.result_limit, |question| {
        let started = Instant::now();
        let query = encoder
            .embed_query(&question.question)
            .map_err(|source| VectorEvalError::Query {
                id: question
                    .id
                    .clone(),
                source,
            })?;
        let candidates = search_vector_candidates(index, question, &query, config.candidate_limit)?;
        let latency_ms = started
            .elapsed()
            .as_secs_f64()
            * 1000.0;
        Ok::<_, VectorEvalError>((candidates, latency_ms))
    })?;
    super::populate_text_duplicate_slots(
        &config.data_dir,
        dataset,
        &mut per_question,
        config.result_limit,
    )
    .map_err(VectorEvalError::from)?;

    Ok(aggregate_mode_report("vector", per_question))
}

pub(super) fn evaluate_preembedded_vector_questions(
    config: &EvalConfig,
    dataset: &EvalDataset,
    index: &VectorIndex,
    embedded: &[([f32; crate::EMBEDDING_DIMENSIONS], Duration)],
) -> Result<ModeReport, VectorEvalError> {
    let mut index_iter = embedded.iter();
    let mut per_question = evaluate_questions(dataset, config.result_limit, |question| {
        let (query, embed_time) = index_iter
            .next()
            .ok_or_else(|| {
                EvalError::InvalidInput("missing pre-embedded vector for question".into())
            })?;
        let started = Instant::now();
        let candidates = search_vector_candidates(index, question, query, config.candidate_limit)?;
        let latency_ms = (*embed_time + started.elapsed()).as_secs_f64() * 1000.0;
        Ok::<_, VectorEvalError>((candidates, latency_ms))
    })?;
    super::populate_text_duplicate_slots(
        &config.data_dir,
        dataset,
        &mut per_question,
        config.result_limit,
    )
    .map_err(VectorEvalError::from)?;

    Ok(aggregate_mode_report("vector", per_question))
}

fn search_vector_candidates(
    index: &VectorIndex,
    question: &EvalQuestion,
    query: &[f32; crate::EMBEDDING_DIMENSIONS],
    candidate_limit: usize,
) -> Result<Vec<RankedSpan>, VectorEvalError> {
    let sources: Vec<_> = question
        .sources
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(String::as_str)
        .collect();
    let hits = index
        .search_with_limit(query, &question.tenant, &sources, candidate_limit)
        .map_err(|source| VectorEvalError::Ranking {
            id: question
                .id
                .clone(),
            source,
        })?;

    Ok(hits
        .into_iter()
        .map(|hit| {
            let location = hit.occurrence;
            RankedSpan {
                source: location
                    .source_id
                    .clone(),
                path: location
                    .relative_path
                    .clone(),
                revision: blake3::Hash::from_bytes(location.revision)
                    .to_hex()
                    .to_string(),
                start_byte: location.start_byte,
                end_byte: location.end_byte,
                score: hit.score,
            }
        })
        .collect())
}
