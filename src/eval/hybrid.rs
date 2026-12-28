use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use serde::Serialize;

use super::vector::{VectorEvalMetadata, evaluate_preembedded_vector_questions, open_eval_vector};
use super::{
    EvalConfig, EvalDataset, EvalError, EvalQuestion, EvidenceDocs, ModeReport, RankedSpan,
    VectorEvalError, VectorEvalReport, aggregate_mode_report, count_duplicate_texts,
    covered_ranges, covers_any_span, evaluate_modes, evidence_groups, is_source_allowed,
    open_bm25_snapshot, score_with_citations_and_docs,
};
use crate::search::{
    DEFAULT_CONTEXT_BUDGET, Fusion, HybridError, HybridRanking, HybridSearch, MAX_CONTEXT_BUDGET,
    PackedContext, PackingError, QwenPassageEncoder, VectorIndex, load_context_tokenizer,
    rank_hybrid,
};
use crate::{ChunkLocation, CorpusReadError, corpus};

/// The same fusion and packing settings used by hybrid CLI search.
#[derive(Clone, Copy, Debug)]
pub struct HybridEvalOptions {
    pub fusion: Fusion,
    pub budget: usize,
}

impl Default for HybridEvalOptions {
    fn default() -> Self {
        Self {
            fusion: Fusion::default(),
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
    #[error("reranking question {id}")]
    Rerank {
        id: String,
        #[source]
        source: crate::EmbeddingError,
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
    pub reranker: RerankReport,
}

/// Reranker used for both raw and packed hybrid metrics.
#[derive(Clone, Debug, Serialize)]
pub struct RerankReport {
    pub model: &'static str,
    pub depth: usize,
    pub device: &'static str,
    pub total_ms: f64,
}

/// Packing settings, after-packing metrics, and evidence changes at the result limit.
#[derive(Clone, Debug, Serialize)]
pub struct HybridPackingReport {
    pub budget: usize,
    pub fusion: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    pub bm25_weight: f64,
    pub vector_weight: f64,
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
    encoder: &mut QwenPassageEncoder,
    options: HybridEvalOptions,
    model: &mut crate::Nemotron,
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
    if !(1..=MAX_CONTEXT_BUDGET).contains(&options.budget) {
        return Err(PackingError::InvalidBudget.into());
    }

    let dataset = EvalDataset::load(config, true)?;
    let keyword = open_bm25_snapshot(&config.data_dir, &dataset.corpus_digest)?;
    let (vector, fingerprint) = open_eval_vector(&dataset, snapshot)?;

    // Keep inference outside SQLite transactions. Resolve every ranking against
    // one verified corpus read, then pack and score after releasing that read.
    let needs_vector = config
        .modes
        .iter()
        .any(|mode| mode == "vector");
    let mut rankings = Vec::with_capacity(
        dataset
            .questions
            .len(),
    );
    let mut embedded = Vec::with_capacity(if needs_vector {
        dataset
            .questions
            .len()
    } else {
        0
    });
    for question in &dataset.questions {
        let embed_started = Instant::now();
        let query = encoder
            .embed_query(&question.question)
            .map_err(|source| VectorEvalError::Query {
                id: question
                    .id
                    .clone(),
                source,
            })?;
        let embed_time = embed_started.elapsed();
        let rank_started = Instant::now();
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
        rankings.push((hits, embed_time + rank_started.elapsed()));
        if needs_vector {
            embedded.push((query, embed_time));
        }
    }
    let mut resolved = resolve_rankings(config, &dataset, &fingerprint, rankings)?;
    let reranker = {
        let mut total = Duration::ZERO;
        for (question, ranking) in dataset
            .questions
            .iter()
            .zip(&mut resolved)
        {
            let passages = &mut ranking
                .search
                .passages;

            let started = Instant::now();
            model
                .rerank(&question.question, passages)
                .map_err(|source| HybridEvalError::Rerank {
                    id: question
                        .id
                        .clone(),
                    source,
                })?;
            let elapsed = started.elapsed();
            total += elapsed;
            ranking.retrieval_time += elapsed;
        }
        RerankReport {
            model: "nvidia/llama-nemotron-rerank-1b-v2",
            depth: model.depth(),
            device: model.device(),
            total_ms: milliseconds(total),
        }
    };
    let (raw, hybrid) = evaluate_packing(config, &dataset, &resolved, options)?;

    let mut reports = vec![raw];
    if needs_vector {
        reports.push(evaluate_preembedded_vector_questions(
            config, &dataset, &vector, &embedded,
        )?);
    }
    Ok(HybridEvalReport {
        retrieval: VectorEvalReport {
            report: evaluate_modes(config, dataset, reports, Some(keyword))?,
            vector: VectorEvalMetadata::new(fingerprint, encoder.device()),
        },
        hybrid,
        reranker,
    })
}

struct ResolvedRanking {
    search: HybridSearch,
    retrieval_time: Duration,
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
                retrieval_time: retrieval_time + started.elapsed(),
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
                    passage.score(),
                )
            })
            .collect();
        let mut before = score_with_citations_and_docs(
            question,
            &candidates,
            &[],
            grades,
            config.result_limit,
            Some(&dataset.evidence_docs),
        );
        before.latency_ms = milliseconds(ranking.retrieval_time);
        before.duplicate_slots = count_duplicate_texts(
            ranking
                .search
                .passages
                .iter()
                .take(config.result_limit)
                .map(|passage| {
                    passage
                        .text
                        .as_str()
                }),
        );

        let started = Instant::now();
        let packed = ranking
            .search
            .pack_with_tokenizer(&tokenizer, config.result_limit, options.budget)?;
        let packed_time = ranking.retrieval_time + started.elapsed();

        let (primaries, aliases) = packed_spans(&packed, &ranking.search);
        let mut after = score_with_citations_and_docs(
            question,
            &primaries,
            &aliases,
            grades,
            config.result_limit,
            Some(&dataset.evidence_docs),
        );
        after.latency_ms = milliseconds(packed_time);
        let (lost_spans, gained_spans) = evidence_changes(
            question,
            &candidates[..candidates
                .len()
                .min(config.result_limit)],
            &primaries,
            &aliases,
            Some(&dataset.evidence_docs),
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
            fusion: options
                .fusion
                .name()
                .to_owned(),
            alpha: options
                .fusion
                .alpha(),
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

fn packed_spans(
    packed: &PackedContext<'_>,
    search: &HybridSearch,
) -> (Vec<RankedSpan>, Vec<Vec<RankedSpan>>) {
    let score_by_location: HashMap<_, f64> = search
        .passages
        .iter()
        .map(|passage| {
            (
                passage
                    .hit
                    .location
                    .borrowed(),
                passage.score(),
            )
        })
        .collect();
    packed
        .passages
        .iter()
        .map(|item| {
            let hit = &item
                .passage
                .hit;
            let primary = ranked_span(
                &hit.location,
                item.passage
                    .score(),
            );
            let alternate_citations = item
                .citations
                .iter()
                .skip(1)
                .map(|location| {
                    let score = score_by_location
                        .get(&location.borrowed())
                        .copied()
                        .unwrap_or(hit.score);
                    ranked_span(location, score)
                })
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
    evidence_docs: Option<&EvidenceDocs>,
) -> (usize, usize) {
    if !question.answerable {
        return (0, 0);
    }
    let before = covered_ranges(before, &[], &question.tenant, evidence_docs);
    let after = covered_ranges(after, aliases, &question.tenant, evidence_docs);
    let mut lost = 0;
    let mut gained = 0;
    let eligible = question
        .evidence
        .iter()
        .filter(|span| span.grade >= 2 && is_source_allowed(question, &span.source));
    for group in evidence_groups(eligible) {
        let was_covered = covers_any_span(&group, &before, &question.tenant, evidence_docs);
        let is_covered = covers_any_span(&group, &after, &question.tenant, evidence_docs);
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
            group: None,
        };
        let mut question = EvalQuestion {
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
        let metrics = score_with_citations_and_docs(&question, &after, &aliases, &[3, 3], 1, None);
        assert_eq!(metrics.returned_count, 1);
        assert_eq!(metrics.mrr, Some(1.0));
        assert_eq!(metrics.ndcg_at_k, Some(1.0));
        assert_eq!(metrics.covered_spans, 1);
        assert_eq!(
            evidence_changes(&question, &before, &after, &aliases, None),
            (1, 1)
        );

        for span in &mut question.evidence {
            span.group = Some("answer".into());
        }
        assert_eq!(
            evidence_changes(&question, &before, &after, &aliases, None),
            (0, 0)
        );
    }

    #[test]
    fn packed_spans_keep_each_alternate_citations_fused_score() {
        use crate::search::{FusedHit, HybridPassage};
        let make_passage = |path: &str, score: f64| HybridPassage {
            rerank_score: None,
            hit: FusedHit {
                location: ChunkLocation {
                    tenant_id: "ws".into(),
                    source_id: "docs".into(),
                    relative_path: path.into(),
                    revision: [0x11; 32],
                    start_byte: 0,
                    end_byte: 10,
                },
                bm25_rank: Some(1),
                vector_rank: Some(1),
                score,
            },
            text: "same text".into(),
        };
        let search = HybridSearch {
            passages: vec![
                make_passage("primary.md", 0.032),
                make_passage("alternate.md", 0.016),
            ],
            keyword_time: Duration::ZERO,
            vector_time: Duration::ZERO,
            fusion_time: Duration::ZERO,
            rerank_time: Duration::ZERO,
        };
        let packed = search
            .pack(5, 64)
            .unwrap();
        let (primaries, aliases) = packed_spans(&packed, &search);
        assert_eq!(primaries.len(), 1);
        assert_eq!(aliases[0].len(), 1);
        assert!((primaries[0].score - 0.032_f32).abs() < 1e-6);
        assert!((aliases[0][0].score - 0.016_f32).abs() < 1e-6);
    }
}
