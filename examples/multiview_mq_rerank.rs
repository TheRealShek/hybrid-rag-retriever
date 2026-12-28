use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use hrr::{
    ChunkLocation, DEFAULT_CONTEXT_BUDGET, EmbeddingDevice, EvalQuestion, FusedHit, Fusion,
    HybridPassage, HybridSearch, MinMaxConvex, Nemotron, RankedSpan, load_chunk_texts,
    load_questions, score_question,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const DEFAULT_DATA_DIR: &str = "/Drive2/Coding_Skills/Projects/hybrid-rag-retriever/.hrr/rust-book";
const DEFAULT_LANES_JSON: &str = "/home/therealshek/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/1cfd148c-5d06-4abc-a820-1c9ce23df806/scratch/multiview_lanes.json";
const DEFAULT_PLANS_V1: &str = "/home/therealshek/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/1cfd148c-5d06-4abc-a820-1c9ce23df806/scratch/plans_37.json";
const DEFAULT_ORIG_CACHE: &str = "/home/therealshek/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/deaf3734-6da9-4742-81b3-f456992e4218/scratch/union_logits.json";
const DEFAULT_MQ_CACHE: &str = "/home/therealshek/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/deaf3734-6da9-4742-81b3-f456992e4218/scratch/mq_logits.json";

const TENANT: &str = "workspace-a";
const RESULT_LIMIT: usize = 5;
const SHORTLIST_LIMIT: usize = 30;
const UNION_DEPTH: usize = 40;
const SELECT_RRF_K: f64 = 60.0;
const RERANK_RRF_K: f64 = 10.0;

const LANE_NAMES: [&str; 6] = [
    "bm25_orig",
    "vec_orig",
    "bm25_v1",
    "vec_v1",
    "bm25_v2",
    "vec_v2",
];

type HitList = Vec<FusedHit>;
type Lanes = [HitList; 6];
type RawLaneRecord = (String, String, String, usize, usize, f64);

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedScore {
    logit: f32,
    ms: f64,
}

#[derive(Debug, Serialize, Deserialize)]
struct OrigScoreCache {
    device: String,
    batch_size: usize,
    oom_retries: usize,
    scores: HashMap<String, HashMap<String, CachedScore>>,
}

/// Nested map: question_id -> query_text -> location_key -> CachedScore.
#[derive(Debug, Default, Serialize, Deserialize)]
struct MultiQueryCache {
    device: String,
    batch_size: usize,
    oom_retries: usize,
    scores: HashMap<String, HashMap<String, HashMap<String, CachedScore>>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AggKind {
    OrigOnly,
    V1Only,
    MaxLogit,
    WeightedRrf,
    BestViewRrf,
}

impl AggKind {
    const ALL: [Self; 5] = [
        Self::OrigOnly,
        Self::V1Only,
        Self::MaxLogit,
        Self::WeightedRrf,
        Self::BestViewRrf,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::OrigOnly => "orig_only",
            Self::V1Only => "v1_only",
            Self::MaxLogit => "max_logit",
            Self::WeightedRrf => "weighted_rrf*",
            Self::BestViewRrf => "best_view_rrf",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PoolKind {
    Orig30,
    Rrf6_30,
    UnionD40,
    OrigFull,
}

impl PoolKind {
    fn name(self) -> &'static str {
        match self {
            Self::Orig30 => "orig_30",
            Self::Rrf6_30 => "rrf6_30",
            Self::UnionD40 => "union_d40",
            Self::OrigFull => "orig_full",
        }
    }

    fn aggs(self) -> &'static [AggKind] {
        match self {
            Self::OrigFull => &[AggKind::OrigOnly],
            Self::Orig30 | Self::Rrf6_30 | Self::UnionD40 => &AggKind::ALL,
        }
    }
}

#[derive(Debug, Clone)]
struct QuestionArmResult {
    pool_recall: f64,
    raw_recall: f64,
    raw_hit: f64,
    raw_mrr: f64,
    pack_recall: f64,
    pack_hit: f64,
    pack_mrr: f64,
    total_ms: f64,
    raw_pairs: usize,
    dedup_pairs: usize,
}

#[derive(Default)]
struct ArmSummary {
    count: usize,
    para_count: usize,
    non_para_count: usize,
    pool_len_sum: usize,
    raw_pairs_sum: usize,
    dedup_pairs_sum: usize,
    pool_recall: f64,
    raw_recall: f64,
    raw_hit: f64,
    raw_mrr: f64,
    pack_recall: f64,
    pack_hit: f64,
    pack_mrr: f64,
    para_pool_recall: f64,
    para_pack_recall: f64,
    non_para_pack_recall: f64,
    ms_samples: Vec<f64>,
    per_question: Vec<QuestionArmResult>,
}

impl ArmSummary {
    fn record(&mut self, category: &str, pool_len: usize, result: QuestionArmResult) {
        self.count += 1;
        self.pool_len_sum += pool_len;
        self.raw_pairs_sum += result.raw_pairs;
        self.dedup_pairs_sum += result.dedup_pairs;
        self.pool_recall += result.pool_recall;
        self.raw_recall += result.raw_recall;
        self.raw_hit += result.raw_hit;
        self.raw_mrr += result.raw_mrr;
        self.pack_recall += result.pack_recall;
        self.pack_hit += result.pack_hit;
        self.pack_mrr += result.pack_mrr;
        self.ms_samples
            .push(result.total_ms);

        if category == "paraphrase" {
            self.para_count += 1;
            self.para_pool_recall += result.pool_recall;
            self.para_pack_recall += result.pack_recall;
        } else {
            self.non_para_count += 1;
            self.non_para_pack_recall += result.pack_recall;
        }

        self.per_question
            .push(result);
    }

    fn percentile(&mut self, quantile: f64) -> f64 {
        self.ms_samples
            .sort_by(|left, right| left.total_cmp(right));
        let index = ((self
            .ms_samples
            .len() as f64
            * quantile)
            .ceil() as usize)
            .saturating_sub(1);
        self.ms_samples[index.min(
            self.ms_samples
                .len()
                .saturating_sub(1),
        )]
    }

    fn pack_r_pct(&self) -> f64 {
        self.pack_recall / self.count as f64 * 100.0
    }

    fn pack_mrr_mean(&self) -> f64 {
        self.pack_mrr / self.count as f64
    }

    fn non_para_pack_r_pct(&self) -> f64 {
        self.non_para_pack_recall / self.non_para_count as f64 * 100.0
    }

    fn print_row(&mut self, pool_name: &str, agg_name: &str) {
        let denom = self.count as f64;
        let label = format!("{pool_name}:{agg_name}");
        let avg_n = self.pool_len_sum as f64 / denom;
        let avg_raw_p = self.raw_pairs_sum as f64 / denom;
        let avg_dedup_p = self.dedup_pairs_sum as f64 / denom;
        let p50 = self.percentile(0.50);
        let p95 = self.percentile(0.95);
        println!(
            "{label:24} | {:5.1} | {:4.1}/{:4.1} | {:5.1}% | {:5.1}% {:5.1}% {:.3} | {:5.1}% {:5.1}% {:.3} | {:5.1}% {:5.1}% | {:5.1}% | {:6.1} {:6.1}",
            avg_n,
            avg_raw_p,
            avg_dedup_p,
            self.pool_recall / denom * 100.0,
            self.raw_recall / denom * 100.0,
            self.raw_hit / denom * 100.0,
            self.raw_mrr / denom,
            self.pack_recall / denom * 100.0,
            self.pack_hit / denom * 100.0,
            self.pack_mrr / denom,
            self.para_pool_recall / self.para_count as f64 * 100.0,
            self.para_pack_recall / self.para_count as f64 * 100.0,
            self.non_para_pack_recall / self.non_para_count as f64 * 100.0,
            p50,
            p95,
        );
    }
}

fn to_hex(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in bytes {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn parse_hex_revision(hex: &str) -> Result<[u8; 32]> {
    ensure!(
        hex.len() == 64,
        "expected 64 hex chars for revision, got {}",
        hex.len()
    );
    let mut bytes = [0u8; 32];
    for (index, slot) in bytes
        .iter_mut()
        .enumerate()
    {
        let start = index * 2;
        *slot = u8::from_str_radix(&hex[start..start + 2], 16)
            .with_context(|| format!("invalid hex byte in revision {hex}"))?;
    }
    Ok(bytes)
}

fn location_key(location: &ChunkLocation) -> String {
    format!(
        "{}:{}:{}:{}:{}",
        location.source_id,
        location.relative_path,
        to_hex(&location.revision),
        location.start_byte,
        location.end_byte,
    )
}

fn to_owned_hit(hit: FusedHit<&str>) -> FusedHit {
    FusedHit {
        location: ChunkLocation {
            tenant_id: hit
                .location
                .tenant_id
                .to_owned(),
            source_id: hit
                .location
                .source_id
                .to_owned(),
            relative_path: hit
                .location
                .relative_path
                .to_owned(),
            revision: hit
                .location
                .revision,
            start_byte: hit
                .location
                .start_byte,
            end_byte: hit
                .location
                .end_byte,
        },
        score: hit.score,
        bm25_rank: hit.bm25_rank,
        vector_rank: hit.vector_rank,
    }
}

fn location_to_span(location: &ChunkLocation, score: f64) -> RankedSpan {
    RankedSpan {
        source: location
            .source_id
            .clone(),
        path: location
            .relative_path
            .clone(),
        revision: to_hex(&location.revision),
        start_byte: location.start_byte,
        end_byte: location.end_byte,
        score: score as f32,
    }
}

fn load_cached_lanes(path: &Path) -> Result<HashMap<String, Lanes>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read cached lanes at {}", path.display()))?;
    let raw: HashMap<String, HashMap<String, Vec<RawLaneRecord>>> =
        serde_json::from_str(&text).context("parse multiview_lanes.json")?;

    let mut parsed = HashMap::with_capacity(raw.len());
    for (question_id, by_lane) in raw {
        let mut lanes: Lanes = std::array::from_fn(|_| HitList::new());
        for (lane_index, lane_name) in LANE_NAMES
            .iter()
            .enumerate()
        {
            let rows = by_lane
                .get(*lane_name)
                .with_context(|| format!("missing lane {lane_name} for {question_id}"))?;
            let mut list = Vec::with_capacity(rows.len());
            for (source_id, relative_path, revision_hex, start_byte, end_byte, score) in rows {
                list.push(FusedHit {
                    location: ChunkLocation {
                        tenant_id: TENANT.to_owned(),
                        source_id: source_id.clone(),
                        relative_path: relative_path.clone(),
                        revision: parse_hex_revision(revision_hex)?,
                        start_byte: *start_byte,
                        end_byte: *end_byte,
                    },
                    score: *score,
                    bm25_rank: None,
                    vector_rank: None,
                });
            }
            lanes[lane_index] = list;
        }
        parsed.insert(question_id, lanes);
    }

    Ok(parsed)
}

fn load_plan_queries(path: &Path) -> Result<HashMap<String, Vec<String>>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read plans at {}", path.display()))?;
    let rows: Vec<Value> = serde_json::from_str(&text).context("parse query plans json")?;

    let mut map = HashMap::with_capacity(rows.len());
    for row in rows {
        let id = row["id"]
            .as_str()
            .context("plan row missing string id")?
            .to_owned();
        let queries = row["queries"]
            .as_array()
            .context("plan row missing queries array")?
            .iter()
            .filter_map(Value::as_str)
            .map(ToOwned::to_owned)
            .collect();
        map.insert(id, queries);
    }

    Ok(map)
}

fn sort_hits(hits: &mut [FusedHit]) {
    hits.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| {
                left.location
                    .relative_path
                    .cmp(
                        &right
                            .location
                            .relative_path,
                    )
            })
            .then_with(|| {
                left.location
                    .start_byte
                    .cmp(
                        &right
                            .location
                            .start_byte,
                    )
            })
            .then_with(|| {
                left.location
                    .end_byte
                    .cmp(
                        &right
                            .location
                            .end_byte,
                    )
            })
    });
}

fn build_pools(lanes: &Lanes) -> Result<[HitList; 4]> {
    let fusion = Fusion::MinMax(MinMaxConvex::new(0.6)?);
    let orig_full: HitList = fusion
        .fuse_scored(
            lanes[0]
                .iter()
                .map(|hit| {
                    (
                        hit.location
                            .borrowed(),
                        hit.score,
                    )
                }),
            lanes[1]
                .iter()
                .map(|hit| {
                    (
                        hit.location
                            .borrowed(),
                        hit.score,
                    )
                }),
        )
        .into_iter()
        .map(to_owned_hit)
        .collect();
    let orig_30 = orig_full[..SHORTLIST_LIMIT.min(orig_full.len())].to_vec();

    let mut by_loc: HashMap<&ChunkLocation, (&FusedHit, f64)> = HashMap::new();
    for lane in lanes {
        for (rank, hit) in lane
            .iter()
            .enumerate()
        {
            let entry = by_loc
                .entry(&hit.location)
                .or_insert((hit, 0.0));
            entry.1 += 1.0 / (SELECT_RRF_K + (rank + 1) as f64);
        }
    }
    let mut rrf6_30: HitList = by_loc
        .into_values()
        .map(|(hit, score)| FusedHit {
            score,
            ..hit.clone()
        })
        .collect();
    sort_hits(&mut rrf6_30);
    rrf6_30.truncate(SHORTLIST_LIMIT);

    let mut seen = HashSet::new();
    let mut union_d40 = HitList::new();
    for lane in lanes {
        for hit in lane
            .iter()
            .take(UNION_DEPTH)
        {
            if seen.insert(
                hit.location
                    .clone(),
            ) {
                union_d40.push(hit.clone());
            }
        }
    }

    Ok([orig_30, rrf6_30, union_d40, orig_full])
}

/// Convert a slice of logits into 1-based ranks, retaining input order on ties.
fn ranks_by_logit(logits: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&left, &right| logits[right].total_cmp(&logits[left]));
    let mut ranks = vec![0usize; logits.len()];
    for (rank, index) in order
        .into_iter()
        .enumerate()
    {
        ranks[index] = rank + 1;
    }
    ranks
}

/// Aggregate multi-query Nemotron scores over the full shortlist using RRF (k=10).
fn aggregate_scores(orig_logits: &[f32], sub_logits: &[Vec<f32>], agg: AggKind) -> Vec<f64> {
    let orig_ranks = ranks_by_logit(orig_logits);
    let sub_ranks: Vec<Vec<usize>> = sub_logits
        .iter()
        .map(|values| ranks_by_logit(values))
        .collect();
    let sub_count = sub_ranks.len() as f64;

    (0..orig_logits.len())
        .map(|index| match agg {
            AggKind::OrigOnly => f64::from(orig_logits[index]),
            AggKind::V1Only => {
                if sub_ranks.is_empty() {
                    return f64::from(orig_logits[index]);
                }
                let sum: f64 = sub_ranks
                    .iter()
                    .map(|ranks| 1.0 / (RERANK_RRF_K + ranks[index] as f64))
                    .sum();
                sum / sub_count
            }
            AggKind::MaxLogit => {
                let mut best = f64::from(orig_logits[index]);
                for values in sub_logits {
                    best = best.max(f64::from(values[index]));
                }
                best
            }
            AggKind::WeightedRrf => {
                let orig_rrf = 1.0 / (RERANK_RRF_K + orig_ranks[index] as f64);
                if sub_ranks.is_empty() {
                    return orig_rrf;
                }
                let v1_mean: f64 = sub_ranks
                    .iter()
                    .map(|ranks| 1.0 / (RERANK_RRF_K + ranks[index] as f64))
                    .sum::<f64>()
                    / sub_count;
                0.5 * orig_rrf + 0.5 * v1_mean
            }
            AggKind::BestViewRrf => {
                let orig_rrf = 1.0 / (RERANK_RRF_K + orig_ranks[index] as f64);
                if sub_ranks.is_empty() {
                    return orig_rrf;
                }
                let v1_best = sub_ranks
                    .iter()
                    .map(|ranks| 1.0 / (RERANK_RRF_K + ranks[index] as f64))
                    .fold(0.0_f64, f64::max);
                0.5 * orig_rrf + 0.5 * v1_best
            }
        })
        .collect()
}

/// Rank candidate indices by aggregated score desc, breaking ties by original Nemotron rank.
fn rank_order(scores: &[f64], orig_ranks: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&left, &right| {
        scores[right]
            .total_cmp(&scores[left])
            .then_with(|| orig_ranks[left].cmp(&orig_ranks[right]))
    });
    order
}

fn evaluate_pool_agg(
    question: &EvalQuestion,
    hits: &[FusedHit],
    texts_by_key: &HashMap<String, String>,
    orig_scores: &[CachedScore],
    sub_scores: &[Vec<CachedScore>],
    agg: AggKind,
    (dedup_query_count, dedup_ms): (usize, f64),
) -> Result<(QuestionArmResult, Vec<usize>, Vec<RankedSpan>)> {
    let pool_spans: Vec<RankedSpan> = hits
        .iter()
        .map(|hit| location_to_span(&hit.location, hit.score))
        .collect();
    let pool_metrics = score_question(
        question,
        &pool_spans,
        &[],
        pool_spans
            .len()
            .max(1),
    );
    let pool_recall = pool_metrics
        .recall_at_k
        .unwrap_or(0.0);

    let orig_logits: Vec<f32> = orig_scores
        .iter()
        .map(|entry| entry.logit)
        .collect();
    let sub_logits: Vec<Vec<f32>> = sub_scores
        .iter()
        .map(|list| {
            list.iter()
                .map(|entry| entry.logit)
                .collect()
        })
        .collect();
    let orig_ranks = ranks_by_logit(&orig_logits);
    let combined = aggregate_scores(&orig_logits, &sub_logits, agg);
    let order = rank_order(&combined, &orig_ranks);

    let mut passages = Vec::with_capacity(hits.len());
    for index in &order {
        let hit = &hits[*index];
        let key = location_key(&hit.location);
        let text = texts_by_key
            .get(&key)
            .with_context(|| format!("missing chunk text for {} {key}", question.id))?;
        passages.push(HybridPassage {
            hit: hit.clone(),
            text: text.clone(),
            rerank_score: Some(combined[*index] as f32),
        });
    }

    let raw_spans: Vec<RankedSpan> = passages
        .iter()
        .map(|passage| {
            location_to_span(
                &passage
                    .hit
                    .location,
                passage.score(),
            )
        })
        .collect();
    let raw_metrics = score_question(question, &raw_spans, &[], RESULT_LIMIT);

    let search = HybridSearch {
        passages,
        keyword_time: Duration::ZERO,
        vector_time: Duration::ZERO,
        fusion_time: Duration::ZERO,
        rerank_time: Duration::ZERO,
    };
    let packed = search.pack(RESULT_LIMIT, DEFAULT_CONTEXT_BUDGET)?;
    let pack_spans: Vec<RankedSpan> = packed
        .passages
        .iter()
        .map(|entry| {
            location_to_span(
                &entry
                    .passage
                    .hit
                    .location,
                entry
                    .passage
                    .score(),
            )
        })
        .collect();
    let pack_metrics = score_question(question, &pack_spans, &[], RESULT_LIMIT);

    let raw_pairs = match agg {
        AggKind::OrigOnly => hits.len(),
        AggKind::V1Only => hits.len() * sub_scores.len(),
        AggKind::MaxLogit | AggKind::WeightedRrf | AggKind::BestViewRrf => {
            hits.len() * (1 + sub_scores.len())
        }
    };
    let dedup_pairs = hits.len() * dedup_query_count;

    Ok((
        QuestionArmResult {
            pool_recall,
            raw_recall: raw_metrics
                .recall_at_k
                .unwrap_or(0.0),
            raw_hit: raw_metrics
                .hit_at_k
                .unwrap_or(0.0),
            raw_mrr: raw_metrics
                .mrr
                .unwrap_or(0.0),
            pack_recall: pack_metrics
                .recall_at_k
                .unwrap_or(0.0),
            pack_hit: pack_metrics
                .hit_at_k
                .unwrap_or(0.0),
            pack_mrr: pack_metrics
                .mrr
                .unwrap_or(0.0),
            total_ms: dedup_ms,
            raw_pairs,
            dedup_pairs,
        },
        order,
        pack_spans,
    ))
}

fn score_missing_query_targets(
    nemotron: &mut Nemotron,
    query: &str,
    hits: &[FusedHit],
    texts_by_key: &HashMap<String, String>,
    score_map: &mut HashMap<String, CachedScore>,
) -> Result<(usize, usize)> {
    let mut scored = 0usize;
    let retries_before = nemotron.oom_retries();
    nemotron.set_depth(NonZeroUsize::new(1).expect("1 is nonzero"));

    for hit in hits {
        let key = location_key(&hit.location);
        if score_map.contains_key(&key) {
            continue;
        }
        let text = texts_by_key
            .get(&key)
            .with_context(|| format!("missing text for {key}"))?;
        let mut single = vec![HybridPassage {
            hit: hit.clone(),
            text: text.clone(),
            rerank_score: None,
        }];
        let started = Instant::now();
        nemotron.rerank(query, &mut single)?;
        let elapsed_ms = started
            .elapsed()
            .as_secs_f64()
            * 1000.0;
        let logit = single[0]
            .rerank_score
            .context("Nemotron did not populate rerank_score")?;
        score_map.insert(
            key,
            CachedScore {
                logit,
                ms: elapsed_ms,
            },
        );
        scored += 1;
    }

    Ok((scored, nemotron.oom_retries() - retries_before))
}

fn print_diff_summary(label: &str, challenger: &ArmSummary, baseline: &ArmSummary) {
    let mut pack_w = 0usize;
    let mut pack_l = 0usize;
    let mut raw_w = 0usize;
    let mut raw_l = 0usize;
    for (left, right) in challenger
        .per_question
        .iter()
        .zip(&baseline.per_question)
    {
        if left.pack_recall > right.pack_recall + 1e-9 {
            pack_w += 1;
        } else if left.pack_recall < right.pack_recall - 1e-9 {
            pack_l += 1;
        }
        if left.raw_recall > right.raw_recall + 1e-9 {
            raw_w += 1;
        } else if left.raw_recall < right.raw_recall - 1e-9 {
            raw_l += 1;
        }
    }
    let delta_pack = challenger.pack_r_pct() - baseline.pack_r_pct();
    let delta_mrr = challenger.pack_mrr_mean() - baseline.pack_mrr_mean();
    let delta_non_para = challenger.non_para_pack_r_pct() - baseline.non_para_pack_r_pct();
    println!(
        "  {label:28} pack {delta_pack:+5.1}pp (+{pack_w}/-{pack_l}/={}) | raw (+{raw_w}/-{raw_l}/={}) | mrr {delta_mrr:+.3} | non-para {delta_non_para:+5.1}pp",
        challenger.count - pack_w - pack_l,
        challenger.count - raw_w - raw_l,
    );
}

fn main() -> Result<()> {
    // Load dev questions, cached 6-lane rankings, frozen v1 plans, and prior orig logits.
    let data_dir = PathBuf::from(DEFAULT_DATA_DIR);
    let questions = load_questions(&data_dir.join("dev.jsonl"))?;
    ensure!(
        questions.len() == 37,
        "expected 37 dev questions, got {}",
        questions.len()
    );
    let cached_lanes = load_cached_lanes(Path::new(DEFAULT_LANES_JSON))?;
    let plans_v1 = load_plan_queries(Path::new(DEFAULT_PLANS_V1))?;
    let orig_cache: OrigScoreCache =
        serde_json::from_str(&std::fs::read_to_string(DEFAULT_ORIG_CACHE)?)
            .context("parse existing union_logits.json")?;

    let mq_cache_path = Path::new(DEFAULT_MQ_CACHE);
    let mut mq_cache: MultiQueryCache = if mq_cache_path.exists() {
        serde_json::from_str(&std::fs::read_to_string(mq_cache_path)?)
            .context("parse existing mq_logits.json")?
    } else {
        MultiQueryCache {
            device: orig_cache
                .device
                .clone(),
            batch_size: 1,
            oom_retries: 0,
            scores: HashMap::new(),
        }
    };

    // Seed mq_cache with all existing orig logits so identical queries reuse them verbatim.
    for (question_id, by_loc) in &orig_cache.scores {
        let Some(question) = questions
            .iter()
            .find(|item| &item.id == question_id)
        else {
            continue;
        };
        let query_map = mq_cache
            .scores
            .entry(question_id.clone())
            .or_default()
            .entry(
                question
                    .question
                    .clone(),
            )
            .or_default();
        for (loc_key, cached) in by_loc {
            query_map
                .entry(loc_key.clone())
                .or_insert_with(|| cached.clone());
        }
    }

    // Build all candidate pools and collect deduplicated scoring targets per question.
    let mut pools_by_q = Vec::with_capacity(questions.len());
    let mut all_targets_by_q = Vec::with_capacity(questions.len());
    let mut missing_pairs = 0usize;
    for question in &questions {
        let lanes = cached_lanes
            .get(&question.id)
            .with_context(|| format!("missing lanes for {}", question.id))?;
        let pools = build_pools(lanes)?;
        let mut seen = HashSet::new();
        let mut targets = HitList::new();
        for pool in &pools {
            for hit in pool {
                if seen.insert(
                    hit.location
                        .clone(),
                ) {
                    targets.push(hit.clone());
                }
            }
        }
        let sub_queries = plans_v1
            .get(&question.id)
            .with_context(|| format!("missing v1 plan for {}", question.id))?;
        let q_cache = mq_cache
            .scores
            .get(&question.id);
        let mut unique_queries = HashSet::new();
        unique_queries.insert(
            question
                .question
                .as_str(),
        );
        for query in sub_queries {
            unique_queries.insert(query.as_str());
        }
        for query in unique_queries {
            let loc_map = q_cache.and_then(|map| map.get(query));
            for hit in &targets {
                if loc_map.is_none_or(|map| !map.contains_key(&location_key(&hit.location))) {
                    missing_pairs += 1;
                }
            }
        }
        pools_by_q.push(pools);
        all_targets_by_q.push(targets);
    }
    eprintln!(
        "Loaded {} questions; uncached (question, query, passage) pairs to score: {missing_pairs}",
        questions.len()
    );

    // Load Nemotron only if there are uncached pairs to score.
    let mut total_retries = mq_cache.oom_retries;
    if missing_pairs > 0 {
        let home = std::env::var_os("HOME").context("missing HOME env var")?;
        let model_dir =
            PathBuf::from(home).join(".local/share/hrr/models/llama-nemotron-rerank-1b-v2");
        let mut nemotron = Nemotron::new(&model_dir, EmbeddingDevice::Auto)?;
        ensure!(nemotron.batch_size() == 1, "expected batch_size == 1");
        mq_cache.device = nemotron
            .device()
            .to_owned();
        mq_cache.batch_size = nemotron.batch_size();

        for (index, (question, targets)) in questions
            .iter()
            .zip(&all_targets_by_q)
            .enumerate()
        {
            let texts = load_chunk_texts(
                &data_dir,
                targets
                    .iter()
                    .map(|hit| {
                        hit.location
                            .borrowed()
                    }),
            )?;
            let texts_by_key: HashMap<String, String> = targets
                .iter()
                .zip(texts)
                .map(|(hit, text)| (location_key(&hit.location), text))
                .collect();

            let sub_queries = plans_v1
                .get(&question.id)
                .with_context(|| format!("missing v1 plan for {}", question.id))?;
            let mut unique_queries: Vec<String> = vec![
                question
                    .question
                    .clone(),
            ];
            for query in sub_queries {
                if !unique_queries.contains(query) {
                    unique_queries.push(query.clone());
                }
            }

            let mut q_scored = 0usize;
            let q_entry = mq_cache
                .scores
                .entry(
                    question
                        .id
                        .clone(),
                )
                .or_default();
            for query in unique_queries {
                let score_map = q_entry
                    .entry(query.clone())
                    .or_default();
                let (scored, retries) = score_missing_query_targets(
                    &mut nemotron,
                    &query,
                    targets,
                    &texts_by_key,
                    score_map,
                )?;
                q_scored += scored;
                total_retries += retries;
            }
            eprintln!(
                "[{:2}/{}] {} newly scored {q_scored} pairs (device={}, oom_retries={})",
                index + 1,
                questions.len(),
                question.id,
                nemotron.device(),
                nemotron.oom_retries()
            );
        }

        mq_cache.oom_retries = total_retries;
        if let Some(parent) = mq_cache_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(mq_cache_path, serde_json::to_vec(&mq_cache)?)?;
        eprintln!("Saved multi-query cache to {}", mq_cache_path.display());
    }

    // Evaluate every (pool, aggregation) arm offline from cached logits.
    let pool_order = [
        PoolKind::Orig30,
        PoolKind::Rrf6_30,
        PoolKind::UnionD40,
        PoolKind::OrigFull,
    ];
    let mut summaries: HashMap<(usize, usize), ArmSummary> = HashMap::new();
    let mut multi_sub_weighted: [f64; 3] = [0.0; 3];
    let mut multi_sub_best: [f64; 3] = [0.0; 3];
    let mut multi_sub_count = 0usize;
    let watch_ids = [
        "dev-15", "dev-16", "dev-67", "dev-69", "dev-72", "dev-78", "dev-90",
    ];
    let mut watch_rows: Vec<String> = Vec::new();

    for (q_index, (question, pools)) in questions
        .iter()
        .zip(&pools_by_q)
        .enumerate()
    {
        let targets = &all_targets_by_q[q_index];
        let texts = load_chunk_texts(
            &data_dir,
            targets
                .iter()
                .map(|hit| {
                    hit.location
                        .borrowed()
                }),
        )?;
        let texts_by_key: HashMap<String, String> = targets
            .iter()
            .zip(texts)
            .map(|(hit, text)| (location_key(&hit.location), text))
            .collect();
        let sub_queries = plans_v1
            .get(&question.id)
            .with_context(|| format!("missing v1 plan for {}", question.id))?;
        let q_cache = mq_cache
            .scores
            .get(&question.id)
            .with_context(|| format!("missing mq cache for {}", question.id))?;
        let orig_map = q_cache
            .get(&question.question)
            .with_context(|| format!("missing orig cache for {}", question.id))?;

        let is_multi_sub = sub_queries.len() > 1;
        if is_multi_sub {
            multi_sub_count += 1;
        }
        let exact_same_single = sub_queries.len() == 1 && sub_queries[0] == question.question;

        for (pool_idx, pool_kind) in pool_order
            .iter()
            .enumerate()
        {
            let hits = &pools[pool_idx];
            let orig_scores: Vec<CachedScore> = hits
                .iter()
                .map(|hit| {
                    orig_map
                        .get(&location_key(&hit.location))
                        .cloned()
                        .expect("orig score cached")
                })
                .collect();
            let sub_scores: Vec<Vec<CachedScore>> = sub_queries
                .iter()
                .map(|query| {
                    let map = q_cache
                        .get(query)
                        .expect("subquery cache present");
                    hits.iter()
                        .map(|hit| {
                            map.get(&location_key(&hit.location))
                                .cloned()
                                .expect("subquery score cached")
                        })
                        .collect()
                })
                .collect();

            let mut unique_queries: HashSet<&str> = HashSet::new();
            unique_queries.insert(
                question
                    .question
                    .as_str(),
            );
            for query in sub_queries {
                unique_queries.insert(query.as_str());
            }
            let dedup_query_count_all = unique_queries.len();
            let dedup_ms_all: f64 = unique_queries
                .iter()
                .map(|query| {
                    let map = q_cache
                        .get(*query)
                        .expect("query cache");
                    hits.iter()
                        .map(|hit| {
                            map.get(&location_key(&hit.location))
                                .expect("hit score")
                                .ms
                        })
                        .sum::<f64>()
                })
                .sum();
            let orig_ms: f64 = orig_scores
                .iter()
                .map(|entry| entry.ms)
                .sum();
            let mut v1_unique: HashSet<&str> = HashSet::new();
            for query in sub_queries {
                v1_unique.insert(query.as_str());
            }
            let v1_ms: f64 = v1_unique
                .iter()
                .map(|query| {
                    let map = q_cache
                        .get(*query)
                        .expect("v1 query cache");
                    hits.iter()
                        .map(|hit| {
                            map.get(&location_key(&hit.location))
                                .expect("hit score")
                                .ms
                        })
                        .sum::<f64>()
                })
                .sum();

            let mut orig_order = Vec::new();
            let mut orig_pack_spans = Vec::new();
            for (agg_idx, agg_kind) in pool_kind
                .aggs()
                .iter()
                .enumerate()
            {
                let (dedup_q_count, arm_ms) = match agg_kind {
                    AggKind::OrigOnly => (1, orig_ms),
                    AggKind::V1Only => (v1_unique.len(), v1_ms),
                    AggKind::MaxLogit | AggKind::WeightedRrf | AggKind::BestViewRrf => {
                        (dedup_query_count_all, dedup_ms_all)
                    }
                };
                let (res, order, pack_spans) = evaluate_pool_agg(
                    question,
                    hits,
                    &texts_by_key,
                    &orig_scores,
                    &sub_scores,
                    *agg_kind,
                    (dedup_q_count, arm_ms),
                )?;

                // Verify Astra's refinement: identical v1 == orig reproduces exact order & packing.
                if *agg_kind == AggKind::OrigOnly {
                    orig_order = order;
                    orig_pack_spans = pack_spans;
                } else if exact_same_single
                    && matches!(agg_kind, AggKind::WeightedRrf | AggKind::BestViewRrf)
                {
                    ensure!(
                        order == orig_order,
                        "{} {}: identical v1 == orig diverged in order under {}",
                        question.id,
                        pool_kind.name(),
                        agg_kind.name()
                    );
                    ensure!(
                        pack_spans
                            .iter()
                            .map(|span| (&span.path, span.start_byte, span.end_byte))
                            .collect::<Vec<_>>()
                            == orig_pack_spans
                                .iter()
                                .map(|span| (&span.path, span.start_byte, span.end_byte))
                                .collect::<Vec<_>>(),
                        "{} {}: identical v1 == orig diverged in packing under {}",
                        question.id,
                        pool_kind.name(),
                        agg_kind.name()
                    );
                }

                if is_multi_sub && pool_idx < 3 {
                    if *agg_kind == AggKind::WeightedRrf {
                        multi_sub_weighted[pool_idx] += res.pack_recall;
                    } else if *agg_kind == AggKind::BestViewRrf {
                        multi_sub_best[pool_idx] += res.pack_recall;
                    }
                }

                if watch_ids.contains(
                    &question
                        .id
                        .as_str(),
                ) && matches!(
                    agg_kind,
                    AggKind::OrigOnly | AggKind::WeightedRrf | AggKind::BestViewRrf
                ) && pool_idx < 3
                {
                    watch_rows.push(format!(
                        "  {} {:10} {:13} pool={:5.1}% raw={:5.1}% pack={:5.1}%",
                        question.id,
                        pool_kind.name(),
                        agg_kind.name(),
                        res.pool_recall * 100.0,
                        res.raw_recall * 100.0,
                        res.pack_recall * 100.0,
                    ));
                }

                summaries
                    .entry((pool_idx, agg_idx))
                    .or_default()
                    .record(&question.category, hits.len(), res);
            }
        }
    }

    // Print main table.
    println!();
    println!(
        "n={} paraphrase={} multi_subquery={} k={RERANK_RRF_K:.0} bs={} budget={} device={} oom_retries={}",
        questions.len(),
        summaries[&(0, 0)].para_count,
        multi_sub_count,
        mq_cache.batch_size,
        DEFAULT_CONTEXT_BUDGET,
        mq_cache.device,
        mq_cache.oom_retries,
    );
    println!(
        "Arm                      | AvgN  | Raw/DedP  | PoolR  | Raw R@5 H@5   MRR   | Pack R@5 H@5  MRR   | Para Pool/Pack | NonPck | p50/p95 ms"
    );
    for (pool_idx, pool_kind) in pool_order
        .iter()
        .enumerate()
    {
        for (agg_idx, agg_kind) in pool_kind
            .aggs()
            .iter()
            .enumerate()
        {
            if let Some(summary) = summaries.get_mut(&(pool_idx, agg_idx)) {
                summary.print_row(pool_kind.name(), agg_kind.name());
            }
        }
    }

    // Print paired comparisons vs global orig_30:orig_only and within-pool orig_only.
    let global_base = &summaries[&(0, 0)];
    println!();
    println!("=== Paired diffs vs global orig_30:orig_only ===");
    for (pool_idx, pool_kind) in pool_order
        .iter()
        .enumerate()
    {
        for (agg_idx, agg_kind) in pool_kind
            .aggs()
            .iter()
            .enumerate()
        {
            if pool_idx == 0 && agg_idx == 0 {
                continue;
            }
            let summary = &summaries[&(pool_idx, agg_idx)];
            print_diff_summary(
                &format!("{}:{}", pool_kind.name(), agg_kind.name()),
                summary,
                global_base,
            );
        }
    }

    println!();
    println!("=== Paired diffs vs within-pool orig_only ===");
    for (pool_idx, pool_kind) in [PoolKind::Orig30, PoolKind::Rrf6_30, PoolKind::UnionD40]
        .iter()
        .enumerate()
    {
        let pool_base = &summaries[&(pool_idx, 0)];
        for (agg_idx, agg_kind) in pool_kind
            .aggs()
            .iter()
            .enumerate()
            .skip(1)
        {
            let summary = &summaries[&(pool_idx, agg_idx)];
            print_diff_summary(
                &format!("{}:{}", pool_kind.name(), agg_kind.name()),
                summary,
                pool_base,
            );
        }
    }

    println!();
    println!(
        "=== Multi-subquery subset (n={multi_sub_count}) Pack R@5: weighted_rrf* vs best_view_rrf ==="
    );
    for (pool_idx, pool_kind) in [PoolKind::Orig30, PoolKind::Rrf6_30, PoolKind::UnionD40]
        .iter()
        .enumerate()
    {
        println!(
            "  {:10} weighted_rrf*={:5.1}%  best_view_rrf={:5.1}%",
            pool_kind.name(),
            multi_sub_weighted[pool_idx] / multi_sub_count as f64 * 100.0,
            multi_sub_best[pool_idx] / multi_sub_count as f64 * 100.0,
        );
    }

    // Check predeclared falsification criteria for primary weighted_rrf*.
    println!();
    println!("=== Falsification verdict (primary = weighted_rrf* vs orig_30:orig_only) ===");
    for (pool_idx, pool_kind) in [PoolKind::Orig30, PoolKind::Rrf6_30, PoolKind::UnionD40]
        .iter()
        .enumerate()
    {
        let weighted = &summaries[&(pool_idx, 3)];
        let d_pack = weighted.pack_r_pct() - global_base.pack_r_pct();
        let d_mrr = weighted.pack_mrr_mean() - global_base.pack_mrr_mean();
        let d_non_para = weighted.non_para_pack_r_pct() - global_base.non_para_pack_r_pct();
        let pass_pack = d_pack >= 2.7 - 1e-6;
        let pass_mrr = d_mrr >= -0.01 - 1e-6;
        let pass_non_para = d_non_para >= -1e-6;
        println!(
            "  {:10} overall={d_pack:+5.1}pp ({})  mrr={d_mrr:+.3} ({})  non_para={d_non_para:+5.1}pp ({})  => {}",
            pool_kind.name(),
            if pass_pack { "PASS" } else { "FAIL" },
            if pass_mrr { "PASS" } else { "FAIL" },
            if pass_non_para { "PASS" } else { "FAIL" },
            if pass_pack && pass_mrr && pass_non_para {
                "PASS"
            } else {
                "REJECT"
            },
        );
    }

    println!();
    println!("=== Per-question wins/losses for weighted_rrf* vs global orig_30:orig_only ===");
    for (pool_idx, pool_kind) in [PoolKind::Orig30, PoolKind::Rrf6_30, PoolKind::UnionD40]
        .iter()
        .enumerate()
    {
        let weighted = &summaries[&(pool_idx, 3)];
        println!("  [{}:weighted_rrf*]", pool_kind.name());
        for (question, (left, right)) in questions
            .iter()
            .zip(
                weighted
                    .per_question
                    .iter()
                    .zip(&global_base.per_question),
            )
        {
            if (left.pack_recall - right.pack_recall).abs() < 1e-9 {
                continue;
            }
            let dir = if left.pack_recall > right.pack_recall {
                "WIN "
            } else {
                "LOSS"
            };
            println!(
                "    {dir} {} {:12} {:.3} -> {:.3}  {}",
                question.id,
                question.category,
                right.pack_recall,
                left.pack_recall,
                question.question
            );
        }
    }

    println!();
    println!("=== Watchlist (7 previously missed union_d40 questions) ===");
    for line in watch_rows {
        println!("{line}");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_by_logit_preserves_input_order_for_ties() {
        assert_eq!(ranks_by_logit(&[1.0, 3.0, 3.0, -2.0]), vec![3, 1, 2, 4]);
    }

    #[test]
    fn identical_single_subquery_preserves_orig_order_in_rrf_arms() {
        let orig = vec![4.0, 1.0, 3.0, 2.0];
        let subs = vec![orig.clone()];
        let orig_ranks = ranks_by_logit(&orig);
        for agg in [AggKind::WeightedRrf, AggKind::BestViewRrf, AggKind::V1Only] {
            let scores = aggregate_scores(&orig, &subs, agg);
            assert_eq!(rank_order(&scores, &orig_ranks), vec![0, 2, 3, 1]);
        }
    }

    #[test]
    fn weighted_rrf_and_best_view_rrf_diverge_on_complementary_subqueries() {
        // Candidate 0 is #1 on orig, #3 on both v1 queries.
        // Candidate 1 is #2 on orig, #1 on v1_a, #4 on v1_b.
        // Candidate 2 is #3 on orig, #2 on v1_a, #1 on v1_b.
        let orig = vec![10.0, 9.0, 8.0, 7.0];
        let v1_a = vec![1.0, 10.0, 9.0, 0.0];
        let v1_b = vec![2.0, 0.0, 10.0, 5.0];
        let weighted = aggregate_scores(&orig, &[v1_a.clone(), v1_b.clone()], AggKind::WeightedRrf);
        let best = aggregate_scores(&orig, &[v1_a, v1_b], AggKind::BestViewRrf);
        assert!(best[1] > weighted[1]);
        assert!(best[1] > best[0]);
        assert!(weighted[0] > weighted[1]);
    }
}
