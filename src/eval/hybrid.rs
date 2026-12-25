use std::collections::HashSet;
use std::path::Path;
use std::time::{Duration, Instant};

use serde::Serialize;

use super::vector::{
    VectorEvalMetadata, evaluate_vector_questions, open_eval_vector, validate_candidate_depth,
};
use super::{
    EvalConfig, EvalDataset, EvalError, EvalQuestion, ModeReport, RankedSpan, VectorEvalError,
    VectorEvalReport, aggregate_mode_report, covered_ranges, evaluate_modes, is_source_allowed,
    is_span_covered, open_bm25_snapshot, score_question, score_with_citations,
};
use crate::search::{
    BgePassageEncoder, DEFAULT_CONTEXT_BUDGET, HybridError, HybridRanking, HybridSearch,
    MAX_CONTEXT_BUDGET, PackedContext, PackingError, VectorIndex, WeightedRrf,
    load_context_tokenizer, rank_hybrid,
};
use crate::{ChunkLocation, CorpusReadError, corpus};

/// The same fusion and packing settings used by hybrid CLI search.
#[derive(Clone, Copy, Debug)]
pub struct HybridEvalOptions {
    pub fusion: WeightedRrf,
    pub budget: usize,
}

impl Default for HybridEvalOptions {
    fn default() -> Self {
        Self {
            fusion: WeightedRrf::default(),
            budget: DEFAULT_CONTEXT_BUDGET,
        }
    }
}

/// Errors when evaluating hybrid retrieval and packing.
#[derive(Debug, thiserror::Error)]
pub enum HybridEvalError {
    #[error(transparent)]
    Eval(#[from] EvalError),
    #[error(transparent)]
    Vector(#[from] VectorEvalError),
    #[error(transparent)]
    Corpus(#[from] CorpusReadError),
    #[error("retrieving evaluation question {id}")]
    Ranking {
        id: String,
        #[source]
        source: HybridError,
    },
    #[error(transparent)]
    Packing(#[from] PackingError),
}

/// Evaluation with the raw hybrid ranking in `modes` and packed metrics alongside it.
#[derive(Clone, Debug, Serialize)]
pub struct HybridEvalReport {
    #[serde(flatten)]
    pub retrieval: VectorEvalReport,
    pub hybrid: HybridPackingReport,
}

/// Packing settings, after-packing metrics, and evidence changes at the result limit.
#[derive(Clone, Debug, Serialize)]
pub struct HybridPackingReport {
    pub budget: usize,
    pub bm25_weight: f32,
    pub vector_weight: f32,
    pub packed: ModeReport,
    pub lost_spans: usize,
    pub gained_spans: usize,
    pub per_question: Vec<QuestionPacking>,
}

/// Evidence coverage changes and alternate citations retained at each packed rank.
#[derive(Clone, Debug, Serialize)]
pub struct QuestionPacking {
    pub id: String,
    pub token_count: usize,
    pub lost_spans: usize,
    pub gained_spans: usize,
    pub alternate_citations: Vec<Vec<RankedSpan>>,
}

/// Evaluate hybrid before and after packing using the same frozen corpus as the
/// requested standalone retrievers.
///
/// # Errors
///
/// Returns an error for invalid settings, stale snapshots, corpus changes during
/// evaluation, or inference, ranking, and packing failures.
pub fn run_eval_with_hybrid(
    config: &EvalConfig,
    snapshot: &Path,
    encoder: &mut BgePassageEncoder,
    options: HybridEvalOptions,
) -> Result<HybridEvalReport, HybridEvalError> {
    if !config
        .modes
        .iter()
        .any(|mode| mode == "hybrid")
    {
        return Err(EvalError::InvalidInput(
            "hybrid evaluation requires modes to include hybrid".into(),
        )
        .into());
    }
    validate_candidate_depth(config)?;
    if !(1..=MAX_CONTEXT_BUDGET).contains(&options.budget) {
        return Err(PackingError::InvalidBudget.into());
    }

    let dataset = EvalDataset::load(config, true)?;
    let keyword = open_bm25_snapshot(&config.data_dir, &dataset.corpus_digest)?;
    let (vector, fingerprint) = open_eval_vector(&dataset, snapshot)?;

    // Keep inference outside SQLite transactions. Resolve every ranking against
    // one verified corpus read, then pack and score after releasing that read.
    let mut rankings = Vec::with_capacity(
        dataset
            .questions
            .len(),
    );
    for question in &dataset.questions {
        let started = Instant::now();
        let query = encoder
            .embed_query(&question.question)
            .map_err(|source| VectorEvalError::Query {
                id: question
                    .id
                    .clone(),
                source,
            })?;
        let sources: Vec<_> = question
            .sources
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(String::as_str)
            .collect();
        let hits = rank_hybrid(
            &keyword.index,
            &vector,
            &question.question,
            &query,
            (&question.tenant, &sources),
            options.fusion,
            config.candidate_limit,
        )
        .map_err(|source| HybridEvalError::Ranking {
            id: question
                .id
                .clone(),
            source,
        })?;
        rankings.push((hits, started.elapsed()));
    }
    let resolved = resolve_rankings(config, &dataset, &fingerprint, rankings)?;
    let (raw, hybrid) = evaluate_packing(config, &dataset, &resolved, options)?;

    let mut reports = vec![raw];
    if config
        .modes
        .iter()
        .any(|mode| mode == "vector")
    {
        reports.push(evaluate_vector_questions(
            config, &dataset, &vector, encoder,
        )?);
    }
    Ok(HybridEvalReport {
        retrieval: VectorEvalReport {
            report: evaluate_modes(config, dataset, reports, Some(keyword))?,
            vector: VectorEvalMetadata::new(fingerprint, encoder.device()),
        },
        hybrid,
    })
}

struct ResolvedRanking {
    search: HybridSearch,
    retrieval_time: Duration,
    resolve_time: Duration,
}

fn resolve_rankings(
    config: &EvalConfig,
    dataset: &EvalDataset,
    vector_fingerprint: &str,
    rankings: Vec<(HybridRanking, Duration)>,
) -> Result<Vec<ResolvedRanking>, HybridEvalError> {
    let mut connection = corpus::open_for_read(&config.data_dir).map_err(EvalError::from)?;
    let transaction = connection
        .transaction()
        .map_err(EvalError::from)?;
    if corpus::corpus_fingerprint(&transaction).map_err(EvalError::from)? != dataset.corpus_digest
        || VectorIndex::fingerprint_corpus(&transaction).map_err(EvalError::from)?
            != vector_fingerprint
    {
        return Err(EvalError::ConcurrentUpdate.into());
    }

    rankings
        .into_iter()
        .map(|(ranking, retrieval_time)| {
            let started = Instant::now();
            let search = ranking.resolve(&transaction)?;
            Ok(ResolvedRanking {
                search,
                retrieval_time,
                resolve_time: started.elapsed(),
            })
        })
        .collect()
}

fn evaluate_packing(
    config: &EvalConfig,
    dataset: &EvalDataset,
    rankings: &[ResolvedRanking],
    options: HybridEvalOptions,
) -> Result<(ModeReport, HybridPackingReport), PackingError> {
    let tokenizer = load_context_tokenizer()?;
    let mut raw = Vec::with_capacity(rankings.len());
    let mut packed_metrics = Vec::with_capacity(rankings.len());
    let mut per_question = Vec::with_capacity(rankings.len());
    for ((question, grades), ranking) in dataset
        .questions
        .iter()
        .zip(&dataset.corpus_grades_by_question)
        .zip(rankings)
    {
        let candidates: Vec<_> = ranking
            .search
            .passages
            .iter()
            .map(|passage| {
                ranked_span(
                    &passage
                        .hit
                        .location,
                    passage
                        .hit
                        .score,
                )
            })
            .collect();
        let mut before = score_question(question, &candidates, grades, config.result_limit);
        before.latency_ms = milliseconds(ranking.retrieval_time);
        let mut seen_text = HashSet::new();
        before.duplicate_slots = ranking
            .search
            .passages
            .iter()
            .take(config.result_limit)
            .filter(|passage| {
                !seen_text.insert(
                    passage
                        .text
                        .as_str(),
                )
            })
            .count();

        let started = Instant::now();
        let packed = ranking
            .search
            .pack_with_tokenizer(&tokenizer, config.result_limit, options.budget)?;
        let packed_time = ranking.retrieval_time + ranking.resolve_time + started.elapsed();

        let (primaries, aliases) = packed_spans(&packed);
        let mut after =
            score_with_citations(question, &primaries, &aliases, grades, config.result_limit);
        after.latency_ms = milliseconds(packed_time);
        let (lost_spans, gained_spans) = evidence_changes(
            question,
            &candidates[..candidates
                .len()
                .min(config.result_limit)],
            &primaries,
            &aliases,
        );
        per_question.push(QuestionPacking {
            id: question
                .id
                .clone(),
            token_count: packed.token_count,
            lost_spans,
            gained_spans,
            alternate_citations: aliases,
        });
        raw.push(before);
        packed_metrics.push(after);
    }
    let (bm25_weight, vector_weight) = options
        .fusion
        .weights();
    Ok((
        aggregate_mode_report("hybrid", raw),
        HybridPackingReport {
            budget: options.budget,
            bm25_weight,
            vector_weight,
            packed: aggregate_mode_report("hybrid_packed", packed_metrics),
            lost_spans: per_question
                .iter()
                .map(|question| question.lost_spans)
                .sum(),
            gained_spans: per_question
                .iter()
                .map(|question| question.gained_spans)
                .sum(),
            per_question,
        },
    ))
}

fn ranked_span(location: &ChunkLocation, score: f64) -> RankedSpan {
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
        score: score as f32,
    }
}

fn packed_spans(packed: &PackedContext<'_>) -> (Vec<RankedSpan>, Vec<Vec<RankedSpan>>) {
    packed
        .passages
        .iter()
        .map(|item| {
            let hit = &item
                .passage
                .hit;
            let primary = ranked_span(&hit.location, hit.score);
            let alternate_citations = item
                .citations
                .iter()
                .skip(1)
                .map(|location| ranked_span(location, hit.score))
                .collect();
            (primary, alternate_citations)
        })
        .unzip()
}

/// Counts coverage changes by evidence identity, even if gains and losses cancel out.
fn evidence_changes(
    question: &EvalQuestion,
    before: &[RankedSpan],
    after: &[RankedSpan],
    aliases: &[Vec<RankedSpan>],
) -> (usize, usize) {
    if !question.answerable {
        return (0, 0);
    }
    let before = covered_ranges(before, &[]);
    let after = covered_ranges(after, aliases);
    let mut lost = 0;
    let mut gained = 0;
    for span in &question.evidence {
        if span.grade < 2 || !is_source_allowed(question, &span.source) {
            continue;
        }
        let was_covered = is_span_covered(span, &before);
        let is_covered = is_span_covered(span, &after);
        lost += usize::from(was_covered && !is_covered);
        gained += usize::from(!was_covered && is_covered);
    }
    (lost, gained)
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EvidenceSpan;

    #[test]
    fn alternate_citations_share_a_rank_and_losses_are_counted_by_identity() {
        let hit = |path: &str| RankedSpan {
            source: "docs".into(),
            path: path.into(),
            revision: "revision".into(),
            start_byte: 0,
            end_byte: 10,
            score: 1.0,
        };
        let evidence = |path: &str| EvidenceSpan {
            source: "docs".into(),
            path: path.into(),
            revision: "revision".into(),
            start_byte: 0,
            end_byte: 10,
            grade: 3,
        };
        let question = EvalQuestion {
            id: "q".into(),
            split: "dev".into(),
            category: "concept".into(),
            origin: "manual".into(),
            tenant: "project".into(),
            sources: None,
            question: "What is the answer?".into(),
            answerable: true,
            evidence: vec![evidence("lost"), evidence("alternate")],
        };
        let before = [hit("lost")];
        let after = [hit("primary")];
        let aliases = [vec![hit("alternate")]];
        let metrics = score_with_citations(&question, &after, &aliases, &[3, 3], 1);
        assert_eq!(metrics.returned_count, 1);
        assert_eq!(metrics.mrr, Some(1.0));
        assert_eq!(metrics.ndcg_at_k, Some(1.0));
        assert_eq!(metrics.covered_spans, 1);
        assert_eq!(
            evidence_changes(&question, &before, &after, &aliases),
            (1, 1)
        );
    }
}
