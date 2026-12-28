use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use hrr::{
    ChunkLocation, DEFAULT_CONTEXT_BUDGET, EmbeddingDevice, EvalQuestion, FusedHit, Fusion,
    HybridPassage, HybridSearch, MinMaxConvex, Nemotron, QuestionMetrics, RankedSpan,
    load_chunk_texts, load_questions, score_question,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const DEFAULT_DATA_DIR: &str = "/Drive2/Coding_Skills/Projects/hybrid-rag-retriever/.hrr/rust-book";
const DEFAULT_LANES_JSON: &str = "/home/therealshek/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/1cfd148c-5d06-4abc-a820-1c9ce23df806/scratch/multiview_lanes.json";
const DEFAULT_PLANS_V1: &str = "/home/therealshek/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/1cfd148c-5d06-4abc-a820-1c9ce23df806/scratch/plans_37.json";
const DEFAULT_PLANS_V2: &str = "/home/therealshek/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/1cfd148c-5d06-4abc-a820-1c9ce23df806/scratch/plans_37_v2.json";

const TENANT: &str = "workspace-a";
const RESULT_LIMIT: usize = 5;
const SHORTLIST_LIMIT: usize = 30;
const UNION_DEPTH: usize = 40;
const RRF_K: f64 = 60.0;

const LANE_NAMES: [&str; 6] = [
    "bm25_orig",
    "vec_orig",
    "bm25_v1",
    "vec_v1",
    "bm25_v2",
    "vec_v2",
];

const ARM_NAMES: [&str; 9] = [
    "orig_30",
    "union_d40",
    "anchored_v1_30",
    "anchored_v1_12_30",
    "rr_6lane_30",
    "rrf6_30",
    "rrf_family_30",
    "max_family_06_30",
    "max_family_04_30",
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
struct ScoreCache {
    device: String,
    batch_size: usize,
    oom_retries: usize,
    scores: HashMap<String, HashMap<String, CachedScore>>,
}

struct Config {
    data_dir: PathBuf,
    lanes_path: PathBuf,
    plans_v1_path: PathBuf,
    plans_v2_path: PathBuf,
    model_dir: PathBuf,
    score_cache_path: Option<PathBuf>,
    run_wording_diag: bool,
}

#[derive(Default)]
struct ArmMetrics {
    retries: usize,
    count: usize,
    pool_recall: f64,
    raw_recall: f64,
    raw_hit: f64,
    raw_mrr: f64,
    pack_recall: f64,
    pack_hit: f64,
    pack_mrr: f64,
    rerank_ms: Vec<f64>,
    para_count: usize,
    para_pool_recall: f64,
    para_pack_recall: f64,
    avg_pool_len: usize,
}

impl ArmMetrics {
    fn record(
        &mut self,
        category: &str,
        pool_len: usize,
        pool_r: f64,
        raw: &QuestionMetrics,
        pack: &QuestionMetrics,
        ms: f64,
    ) {
        self.count += 1;
        self.avg_pool_len += pool_len;
        self.pool_recall += pool_r;
        self.raw_recall += raw
            .recall_at_k
            .unwrap_or(0.0);
        self.raw_hit += raw
            .hit_at_k
            .unwrap_or(0.0);
        self.raw_mrr += raw
            .mrr
            .unwrap_or(0.0);
        self.pack_recall += pack
            .recall_at_k
            .unwrap_or(0.0);
        self.pack_hit += pack
            .hit_at_k
            .unwrap_or(0.0);
        self.pack_mrr += pack
            .mrr
            .unwrap_or(0.0);
        self.rerank_ms
            .push(ms);

        if category == "paraphrase" {
            self.para_count += 1;
            self.para_pool_recall += pool_r;
            self.para_pack_recall += pack
                .recall_at_k
                .unwrap_or(0.0);
        }
    }

    fn percentile(&mut self, quantile: f64) -> f64 {
        self.rerank_ms
            .sort_by(|left, right| left.total_cmp(right));
        let index = ((self
            .rerank_ms
            .len() as f64
            * quantile)
            .ceil() as usize)
            .saturating_sub(1);
        self.rerank_ms[index.min(
            self.rerank_ms
                .len()
                .saturating_sub(1),
        )]
    }

    fn print_row(&mut self, name: &str) {
        let denom = self.count as f64;
        let para_denom = self.para_count as f64;
        let avg_len = self.avg_pool_len as f64 / denom;
        let p50 = self.percentile(0.50);
        let p95 = self.percentile(0.95);
        println!(
            "{name:19} | {:5.1} | {:5.1}% | {:5.1}% {:5.1}% {:.3} | {:5.1}% {:5.1}% {:.3} | {:5.1}% {:5.1}% | {:6.1} {:6.1} | {}",
            avg_len,
            self.pool_recall / denom * 100.0,
            self.raw_recall / denom * 100.0,
            self.raw_hit / denom * 100.0,
            self.raw_mrr / denom,
            self.pack_recall / denom * 100.0,
            self.pack_hit / denom * 100.0,
            self.pack_mrr / denom,
            self.para_pool_recall / para_denom * 100.0,
            self.para_pack_recall / para_denom * 100.0,
            p50,
            p95,
            self.retries,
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

fn union_per_lane(lanes: &Lanes, depth: usize) -> HitList {
    let mut seen = HashSet::new();
    let mut out = HitList::new();
    for lane in lanes {
        for hit in lane
            .iter()
            .take(depth)
        {
            if seen.insert(
                hit.location
                    .clone(),
            ) {
                out.push(hit.clone());
            }
        }
    }
    out
}

fn round_robin(lists: &[&HitList], limit: usize) -> HitList {
    let max_len = lists
        .iter()
        .map(|list| list.len())
        .max()
        .unwrap_or(0);
    let mut seen = HashSet::new();
    let mut out = HitList::with_capacity(limit);

    for rank in 0..max_len {
        for list in lists {
            let Some(hit) = list.get(rank) else {
                continue;
            };
            if seen.insert(
                hit.location
                    .clone(),
            ) {
                out.push(hit.clone());
                if out.len() == limit {
                    return out;
                }
            }
        }
    }

    out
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

fn anchored_select(orig: &HitList, quotas: &[(&HitList, usize)], limit: usize) -> HitList {
    let mut selected = HitList::with_capacity(limit);
    let mut seen = HashSet::new();

    for (list, quota) in quotas {
        let room = limit.saturating_sub(selected.len());
        if room == 0 {
            break;
        }
        let target = (*quota).min(room);
        let mut added = 0;
        for hit in *list {
            if seen.insert(
                hit.location
                    .clone(),
            ) {
                selected.push(hit.clone());
                added += 1;
                if added == target {
                    break;
                }
            }
        }
    }

    if selected.len() < limit {
        for hit in orig {
            if seen.insert(
                hit.location
                    .clone(),
            ) {
                selected.push(hit.clone());
                if selected.len() == limit {
                    break;
                }
            }
        }
    }

    selected
}

fn rrf_6lane(lanes: &Lanes, limit: usize) -> HitList {
    let mut by_loc: HashMap<&ChunkLocation, (&FusedHit, f64)> = HashMap::new();
    for lane in lanes {
        for (rank, hit) in lane
            .iter()
            .enumerate()
        {
            let entry = by_loc
                .entry(&hit.location)
                .or_insert((hit, 0.0));
            entry.1 += 1.0 / (RRF_K + (rank + 1) as f64);
        }
    }

    let mut hits: HitList = by_loc
        .into_values()
        .map(|(hit, score)| FusedHit {
            score,
            ..hit.clone()
        })
        .collect();
    sort_hits(&mut hits);
    hits.truncate(limit);
    hits
}

fn rrf_family_best_rank(lanes: &Lanes, limit: usize) -> HitList {
    // Lane indices: even = BM25 (0, 2, 4), odd = vector (1, 3, 5).
    let mut by_loc: HashMap<&ChunkLocation, (&FusedHit, [Option<usize>; 2])> = HashMap::new();
    for (lane_index, lane) in lanes
        .iter()
        .enumerate()
    {
        let family = lane_index % 2;
        for (rank, hit) in lane
            .iter()
            .enumerate()
        {
            let entry = by_loc
                .entry(&hit.location)
                .or_insert((hit, [None, None]));
            let best = &mut entry.1[family];
            *best = Some(best.map_or(rank + 1, |prev| prev.min(rank + 1)));
        }
    }

    let mut hits: HitList = by_loc
        .into_values()
        .map(|(hit, [bm25_best, vec_best])| {
            let bm25_rrf = bm25_best.map_or(0.0, |rank| 1.0 / (RRF_K + rank as f64));
            let vec_rrf = vec_best.map_or(0.0, |rank| 1.0 / (RRF_K + rank as f64));
            FusedHit {
                score: bm25_rrf + vec_rrf,
                bm25_rank: bm25_best,
                vector_rank: vec_best,
                ..hit.clone()
            }
        })
        .collect();
    sort_hits(&mut hits);
    hits.truncate(limit);
    hits
}

fn max_family_minmax(lanes: &Lanes, bm25_weight: f64, limit: usize) -> HitList {
    let mut by_loc: HashMap<&ChunkLocation, (&FusedHit, [f64; 2])> = HashMap::new();
    for (lane_index, lane) in lanes
        .iter()
        .enumerate()
    {
        let min_score = lane
            .iter()
            .map(|hit| hit.score)
            .fold(f64::INFINITY, f64::min);
        let max_score = lane
            .iter()
            .map(|hit| hit.score)
            .fold(f64::NEG_INFINITY, f64::max);
        let family = lane_index % 2;

        for hit in lane {
            let normalized = if min_score == max_score {
                1.0
            } else {
                (hit.score - min_score) / (max_score - min_score)
            };
            let entry = by_loc
                .entry(&hit.location)
                .or_insert((hit, [0.0, 0.0]));
            entry.1[family] = entry.1[family].max(normalized);
        }
    }

    let vec_weight = 1.0 - bm25_weight;
    let mut hits: HitList = by_loc
        .into_values()
        .map(|(hit, [bm25_max, vec_max])| FusedHit {
            score: bm25_weight * bm25_max + vec_weight * vec_max,
            ..hit.clone()
        })
        .collect();
    sort_hits(&mut hits);
    hits.truncate(limit);
    hits
}

fn build_arms(lanes: &Lanes) -> Result<[HitList; 9]> {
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
    let union_d40 = union_per_lane(lanes, UNION_DEPTH);

    // Give vec_v1 dedicated quota alongside vec_v2, bm25_v2, and bm25_v1.
    let anchored_v1_30 = anchored_select(
        &orig_full,
        &[
            (&orig_full, 15),
            (&lanes[3], 5),
            (&lanes[5], 4),
            (&lanes[4], 3),
            (&lanes[2], 3),
        ],
        SHORTLIST_LIMIT,
    );
    let anchored_v1_12_30 = anchored_select(
        &orig_full,
        &[
            (&orig_full, 12),
            (&lanes[3], 6),
            (&lanes[5], 4),
            (&lanes[4], 4),
            (&lanes[2], 4),
        ],
        SHORTLIST_LIMIT,
    );
    let rr_6lane_30 = round_robin(
        &[
            &lanes[3], &lanes[0], &lanes[1], &lanes[4], &lanes[5], &lanes[2],
        ],
        SHORTLIST_LIMIT,
    );
    let rrf6_30 = rrf_6lane(lanes, SHORTLIST_LIMIT);
    let rrf_family_30 = rrf_family_best_rank(lanes, SHORTLIST_LIMIT);
    let max_family_06_30 = max_family_minmax(lanes, 0.6, SHORTLIST_LIMIT);
    let max_family_04_30 = max_family_minmax(lanes, 0.4, SHORTLIST_LIMIT);

    Ok([
        orig_30,
        union_d40,
        anchored_v1_30,
        anchored_v1_12_30,
        rr_6lane_30,
        rrf6_30,
        rrf_family_30,
        max_family_06_30,
        max_family_04_30,
    ])
}

fn score_missing_with_nemotron(
    data_dir: &Path,
    nemotron: &mut Nemotron,
    question: &str,
    hits: &[FusedHit],
    score_map: &mut HashMap<String, CachedScore>,
) -> Result<usize> {
    let missing: Vec<&FusedHit> = hits
        .iter()
        .filter(|hit| !score_map.contains_key(&location_key(&hit.location)))
        .collect();
    if missing.is_empty() {
        return Ok(0);
    }

    let texts = load_chunk_texts(
        data_dir,
        missing
            .iter()
            .map(|hit| {
                hit.location
                    .borrowed()
            }),
    )?;
    let retries_before = nemotron.oom_retries();
    nemotron.set_depth(NonZeroUsize::new(1).expect("1 is nonzero"));

    for (hit, text) in missing
        .into_iter()
        .zip(texts)
    {
        let mut single = vec![HybridPassage {
            hit: hit.clone(),
            text,
            rerank_score: None,
        }];
        let started = Instant::now();
        nemotron.rerank(question, &mut single)?;
        let elapsed_ms = started
            .elapsed()
            .as_secs_f64()
            * 1000.0;
        let logit = single[0]
            .rerank_score
            .context("Nemotron did not populate rerank_score")?;
        score_map.insert(
            location_key(&hit.location),
            CachedScore {
                logit,
                ms: elapsed_ms,
            },
        );
    }

    Ok(nemotron.oom_retries() - retries_before)
}

struct ArmOutcome {
    pool_recall: f64,
    raw_metrics: QuestionMetrics,
    pack_metrics: QuestionMetrics,
    total_ms: f64,
    reranked: Vec<HybridPassage>,
    pack_spans: Vec<RankedSpan>,
}

fn evaluate_arm(
    question: &EvalQuestion,
    hits: &[FusedHit],
    texts_by_key: &HashMap<String, String>,
    scores: &HashMap<String, CachedScore>,
) -> Result<ArmOutcome> {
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

    let mut passages = Vec::with_capacity(hits.len());
    let mut total_ms = 0.0;
    for hit in hits {
        let key = location_key(&hit.location);
        let cached = scores
            .get(&key)
            .with_context(|| format!("missing cached Nemotron score for {} {key}", question.id))?;
        let text = texts_by_key
            .get(&key)
            .with_context(|| format!("missing chunk text for {} {key}", question.id))?;
        total_ms += cached.ms;
        passages.push(HybridPassage {
            hit: hit.clone(),
            text: text.clone(),
            rerank_score: Some(cached.logit),
        });
    }

    // Match Nemotron::apply_scores ordering: equal logits retain fusion/selector order.
    passages.sort_by(|left, right| {
        right
            .score()
            .total_cmp(&left.score())
    });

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

    Ok(ArmOutcome {
        pool_recall,
        raw_metrics,
        pack_metrics,
        total_ms,
        reranked: search.passages,
        pack_spans,
    })
}

fn is_span_hit(question: &EvalQuestion, span: &RankedSpan) -> bool {
    let metrics = score_question(question, std::slice::from_ref(span), &[], 1);
    metrics
        .recall_at_k
        .unwrap_or(0.0)
        > 0.0
}

fn parse_config() -> Result<Config> {
    let home = std::env::var_os("HOME").context("missing HOME env var")?;
    let mut config = Config {
        data_dir: PathBuf::from(DEFAULT_DATA_DIR),
        lanes_path: PathBuf::from(DEFAULT_LANES_JSON),
        plans_v1_path: PathBuf::from(DEFAULT_PLANS_V1),
        plans_v2_path: PathBuf::from(DEFAULT_PLANS_V2),
        model_dir: PathBuf::from(home).join(".local/share/hrr/models/llama-nemotron-rerank-1b-v2"),
        score_cache_path: None,
        run_wording_diag: true,
    };

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--data-dir" => {
                config.data_dir = PathBuf::from(
                    args.next()
                        .context("missing --data-dir value")?,
                );
            }
            "--lanes" => {
                config.lanes_path = PathBuf::from(
                    args.next()
                        .context("missing --lanes value")?,
                );
            }
            "--plans-v1" => {
                config.plans_v1_path = PathBuf::from(
                    args.next()
                        .context("missing --plans-v1 value")?,
                );
            }
            "--plans-v2" => {
                config.plans_v2_path = PathBuf::from(
                    args.next()
                        .context("missing --plans-v2 value")?,
                );
            }
            "--model-dir" => {
                config.model_dir = PathBuf::from(
                    args.next()
                        .context("missing --model-dir value")?,
                );
            }
            "--score-cache" => {
                config.score_cache_path = Some(PathBuf::from(
                    args.next()
                        .context("missing --score-cache value")?,
                ));
            }
            "--no-wording-diag" => {
                config.run_wording_diag = false;
            }
            other => anyhow::bail!("unknown argument: {other}"),
        }
    }

    Ok(config)
}

fn score_single_pair(nemotron: &mut Nemotron, query: &str, text: &str) -> Result<f32> {
    let dummy_hit = FusedHit {
        location: ChunkLocation {
            tenant_id: TENANT.to_owned(),
            source_id: String::new(),
            relative_path: String::new(),
            revision: [0; 32],
            start_byte: 0,
            end_byte: text.len(),
        },
        score: 0.0,
        bm25_rank: None,
        vector_rank: None,
    };
    let mut single = vec![HybridPassage {
        hit: dummy_hit,
        text: text.to_owned(),
        rerank_score: None,
    }];
    nemotron.set_depth(NonZeroUsize::new(1).expect("1 is nonzero"));
    nemotron.rerank(query, &mut single)?;
    single[0]
        .rerank_score
        .context("Nemotron did not populate rerank_score")
}

fn main() -> Result<()> {
    // Load dev questions, cached 6-lane rankings, and query plans.
    let config = parse_config()?;
    let questions = load_questions(
        &config
            .data_dir
            .join("dev.jsonl"),
    )?;
    ensure!(
        questions.len() == 37,
        "expected 37 dev questions, got {}",
        questions.len()
    );
    let cached_lanes = load_cached_lanes(&config.lanes_path)?;
    let plans_v1 = load_plan_queries(&config.plans_v1_path)?;
    let plans_v2 = load_plan_queries(&config.plans_v2_path)?;

    // Build all candidate pools and collect the union of unique passages to score once.
    let mut all_arms = Vec::with_capacity(questions.len());
    let mut score_targets = Vec::with_capacity(questions.len());
    let mut total_pairs = 0usize;
    for question in &questions {
        let lanes = cached_lanes
            .get(&question.id)
            .with_context(|| format!("missing cached lanes for {}", question.id))?;
        let arms = build_arms(lanes)?;
        let mut seen = HashSet::new();
        let mut targets = HitList::new();
        for arm in &arms {
            for hit in arm {
                if seen.insert(
                    hit.location
                        .clone(),
                ) {
                    targets.push(hit.clone());
                }
            }
        }
        total_pairs += targets.len();
        all_arms.push(arms);
        score_targets.push(targets);
    }
    eprintln!(
        "Loaded {} questions; total unique (question, passage) pairs to score: {total_pairs}",
        questions.len()
    );

    // Load or initialize the Nemotron logit cache.
    let mut score_cache = if let Some(path) = &config.score_cache_path {
        if path.exists() {
            let text = std::fs::read_to_string(path)?;
            serde_json::from_str::<ScoreCache>(&text).context("parse existing score cache")?
        } else {
            ScoreCache {
                device: String::new(),
                batch_size: 1,
                oom_retries: 0,
                scores: HashMap::new(),
            }
        }
    } else {
        ScoreCache {
            device: String::new(),
            batch_size: 1,
            oom_retries: 0,
            scores: HashMap::new(),
        }
    };

    let need_gpu = questions
        .iter()
        .zip(&score_targets)
        .any(|(question, targets)| {
            let qmap = score_cache
                .scores
                .get(&question.id);
            targets
                .iter()
                .any(|hit| qmap.is_none_or(|map| !map.contains_key(&location_key(&hit.location))))
        });

    let mut nemotron = if need_gpu || config.run_wording_diag {
        let model = Nemotron::new(&config.model_dir, EmbeddingDevice::Auto)?;
        ensure!(model.batch_size() == 1, "expected Nemotron batch_size == 1");
        score_cache.device = model
            .device()
            .to_owned();
        score_cache.batch_size = model.batch_size();
        Some(model)
    } else {
        None
    };

    // Score any uncached (question, passage) pairs against the original question.
    let mut total_retries = score_cache.oom_retries;
    for (index, (question, targets)) in questions
        .iter()
        .zip(&score_targets)
        .enumerate()
    {
        let qmap = score_cache
            .scores
            .entry(
                question
                    .id
                    .clone(),
            )
            .or_default();
        if let Some(model) = nemotron.as_mut() {
            let retries = score_missing_with_nemotron(
                &config.data_dir,
                model,
                &question.question,
                targets,
                qmap,
            )?;
            total_retries += retries;
            eprintln!(
                "[{:2}/{}] {} scored {} targets (device={}, oom_retries={})",
                index + 1,
                questions.len(),
                question.id,
                targets.len(),
                model.device(),
                model.oom_retries()
            );
        }
    }
    score_cache.oom_retries = total_retries;

    if let Some(path) = &config.score_cache_path {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_vec(&score_cache)?)?;
        eprintln!("Saved score cache to {}", path.display());
    }

    // Evaluate every arm using the exact Nemotron logits and report the comparison table.
    let mut arm_stats: [ArmMetrics; 9] = std::array::from_fn(|_| ArmMetrics::default());
    let mut pack_recalls = Vec::with_capacity(questions.len());
    let mut raw_recalls = Vec::with_capacity(questions.len());
    let mut union_misses = Vec::new();

    for (index, (question, arms)) in questions
        .iter()
        .zip(&all_arms)
        .enumerate()
    {
        let targets = &score_targets[index];
        let texts = load_chunk_texts(
            &config.data_dir,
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
        let qmap = score_cache
            .scores
            .get(&question.id)
            .with_context(|| format!("missing score map for {}", question.id))?;

        let mut row_pack = [0.0; 9];
        let mut row_raw = [0.0; 9];
        let mut pending_miss = None;
        for (arm_index, arm_hits) in arms
            .iter()
            .enumerate()
        {
            let ArmOutcome {
                pool_recall: pool_r,
                raw_metrics: raw_m,
                pack_metrics: pack_m,
                total_ms: ms,
                reranked,
                pack_spans,
            } = evaluate_arm(question, arm_hits, &texts_by_key, qmap)?;
            arm_stats[arm_index].record(
                &question.category,
                arm_hits.len(),
                pool_r,
                &raw_m,
                &pack_m,
                ms,
            );
            row_pack[arm_index] = pack_m
                .recall_at_k
                .unwrap_or(0.0);
            row_raw[arm_index] = raw_m
                .recall_at_k
                .unwrap_or(0.0);

            if arm_index == 1 && pool_r > row_pack[arm_index] {
                let first_gold = reranked
                    .iter()
                    .enumerate()
                    .find(|(_, passage)| {
                        is_span_hit(
                            question,
                            &location_to_span(
                                &passage
                                    .hit
                                    .location,
                                passage.score(),
                            ),
                        )
                    })
                    .map(|(rank, passage)| {
                        (
                            rank + 1,
                            passage.score(),
                            passage
                                .hit
                                .location
                                .clone(),
                        )
                    });
                let missed_gold_positions: Vec<(usize, f32, String, ChunkLocation)> = reranked
                    .iter()
                    .enumerate()
                    .filter(|(_, passage)| {
                        is_span_hit(
                            question,
                            &location_to_span(
                                &passage
                                    .hit
                                    .location,
                                passage.score(),
                            ),
                        )
                    })
                    .map(|(rank, passage)| {
                        (
                            rank + 1,
                            passage
                                .rerank_score
                                .unwrap_or(0.0),
                            location_key(
                                &passage
                                    .hit
                                    .location,
                            ),
                            passage
                                .hit
                                .location
                                .clone(),
                        )
                    })
                    .collect();
                let top_raw: Vec<(f32, String, String)> = reranked
                    .iter()
                    .take(RESULT_LIMIT)
                    .map(|passage| {
                        let span = location_to_span(
                            &passage
                                .hit
                                .location,
                            passage.score(),
                        );
                        let tag = if is_span_hit(question, &span) {
                            "GOLD"
                        } else {
                            "dist"
                        };
                        (
                            passage
                                .rerank_score
                                .unwrap_or(0.0),
                            tag.to_owned(),
                            location_key(
                                &passage
                                    .hit
                                    .location,
                            ),
                        )
                    })
                    .collect();
                let pack_gold_count = pack_spans
                    .iter()
                    .filter(|span| is_span_hit(question, span))
                    .count();
                pending_miss = Some((
                    question.clone(),
                    pool_r,
                    row_raw[arm_index],
                    row_pack[arm_index],
                    first_gold,
                    missed_gold_positions,
                    top_raw,
                    pack_gold_count,
                ));
            }
        }
        if let Some((
            miss_question,
            pool_r,
            raw_r,
            pack_r,
            first_gold,
            missed_gold_positions,
            top_raw,
            pack_gold_count,
        )) = pending_miss
        {
            union_misses.push((
                miss_question,
                pool_r,
                raw_r,
                pack_r,
                first_gold,
                missed_gold_positions,
                top_raw,
                pack_gold_count,
                texts_by_key,
            ));
        }
        pack_recalls.push(row_pack);
        raw_recalls.push(row_raw);
    }

    println!();
    println!(
        "n={} paraphrase={} alpha=0.6 bs={} budget={} device={} oom_retries={}",
        questions.len(),
        arm_stats[0].para_count,
        score_cache.batch_size,
        DEFAULT_CONTEXT_BUDGET,
        score_cache.device,
        score_cache.oom_retries,
    );
    println!(
        "Arm                 | AvgN  | PoolR  | Raw R@5 H@5   MRR   | Pack R@5 H@5  MRR   | Para Pool/Pack | p50/p95 ms    | oom"
    );
    for (name, stats) in ARM_NAMES
        .iter()
        .zip(&mut arm_stats)
    {
        stats.print_row(name);
    }

    // Print wins/losses vs orig_30 for every challenger arm.
    println!();
    println!("Wins/losses/ties vs orig_30 (Pack R@5 | Raw R@5):");
    for arm_index in 1..ARM_NAMES.len() {
        let mut pack_w = 0usize;
        let mut pack_l = 0usize;
        let mut raw_w = 0usize;
        let mut raw_l = 0usize;
        for (p_row, r_row) in pack_recalls
            .iter()
            .zip(&raw_recalls)
        {
            if p_row[arm_index] > p_row[0] {
                pack_w += 1;
            } else if p_row[arm_index] < p_row[0] {
                pack_l += 1;
            }
            if r_row[arm_index] > r_row[0] {
                raw_w += 1;
            } else if r_row[arm_index] < r_row[0] {
                raw_l += 1;
            }
        }
        println!(
            "  {:19} pack: +{pack_w}/-{pack_l}/={}  raw: +{raw_w}/-{raw_l}/={}",
            ARM_NAMES[arm_index],
            questions.len() - pack_w - pack_l,
            questions.len() - raw_w - raw_l,
        );
    }

    // Test 1 failure breakdown: questions where gold is in union_d40 but missed top-5 packed.
    println!();
    println!(
        "=== Test 1: union_d40 Pool > Pack R@5 ({} questions) ===",
        union_misses.len()
    );
    for (
        question,
        pool_r,
        raw_r,
        pack_r,
        _first_gold,
        gold_positions,
        top_raw,
        pack_gold_count,
        texts_by_key,
    ) in &union_misses
    {
        let rank_kind = if *raw_r < *pool_r {
            "RANK_MISS"
        } else {
            "PACK_DROP"
        };
        println!(
            "\n{} [{}, {}] pool={:.1}% raw={:.1}% pack={:.1}% (pack_gold={}) | {}",
            question.id,
            question.category,
            rank_kind,
            pool_r * 100.0,
            raw_r * 100.0,
            pack_r * 100.0,
            pack_gold_count,
            question.question
        );
        println!("  Gold hits in union_d40 (rank, orig_logit, location):");
        for (rank, logit, key, _loc) in gold_positions
            .iter()
            .take(5)
        {
            println!("    #{rank:3} logit={logit:+.3}  {key}");
        }
        println!("  Top-5 raw by Nemotron (orig_logit, tag, location):");
        for (logit, tag, key) in top_raw {
            println!("    logit={logit:+.3}  [{tag}] {key}");
        }

        // Test 3: re-score missed gold vs top-1 distractor using v1/v2 query wording.
        if config.run_wording_diag && *raw_r < *pool_r {
            let Some(model) = nemotron.as_mut() else {
                continue;
            };
            let Some((_, gold_orig_logit, gold_key, _)) = gold_positions
                .iter()
                .find(|(rank, _, _, _)| *rank > RESULT_LIMIT)
            else {
                continue;
            };
            let Some((dist_orig_logit, _, dist_key)) = top_raw
                .iter()
                .find(|(_, tag, _)| tag == "dist")
            else {
                continue;
            };
            let Some(gold_text) = texts_by_key.get(gold_key) else {
                continue;
            };
            let Some(dist_text) = texts_by_key.get(dist_key) else {
                continue;
            };
            println!("  Wording diagnosis (missed gold vs top distractor):");
            println!(
                "    orig: gold={gold_orig_logit:+.3}  dist={dist_orig_logit:+.3}  gap={:+.3}",
                gold_orig_logit - dist_orig_logit
            );
            for (label, plan_map) in [("v1", &plans_v1), ("v2", &plans_v2)] {
                let Some(queries) = plan_map.get(&question.id) else {
                    continue;
                };
                for query in queries {
                    let gold_score = score_single_pair(model, query, gold_text)?;
                    let dist_score = score_single_pair(model, query, dist_text)?;
                    println!(
                        "    {label}  : gold={gold_score:+.3}  dist={dist_score:+.3}  gap={:+.3}  q={query:?}",
                        gold_score - dist_score
                    );
                }
            }
        }
    }

    // Print detailed wins/losses for anchored_v1_30 and union_d40 vs orig_30.
    for arm_index in [1usize, 2usize] {
        println!();
        println!(
            "=== {} vs orig_30 (Pack R@5 diffs) ===",
            ARM_NAMES[arm_index]
        );
        for (question, p_row) in questions
            .iter()
            .zip(&pack_recalls)
        {
            if (p_row[arm_index] - p_row[0]).abs() < 1e-9 {
                continue;
            }
            let dir = if p_row[arm_index] > p_row[0] {
                "WIN "
            } else {
                "LOSS"
            };
            println!(
                "  {dir} {} {:12} {:.3} -> {:.3}  {}",
                question.id, question.category, p_row[0], p_row[arm_index], question.question
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_list(ids: impl IntoIterator<Item = usize>) -> HitList {
        ids.into_iter()
            .enumerate()
            .map(|(rank, id)| FusedHit {
                location: ChunkLocation {
                    tenant_id: TENANT.to_owned(),
                    source_id: "rust-book".to_owned(),
                    relative_path: "book.md".to_owned(),
                    revision: [0; 32],
                    start_byte: id,
                    end_byte: id + 1,
                },
                score: 50.0 - rank as f64,
                bm25_rank: None,
                vector_rank: None,
            })
            .collect()
    }

    fn hit_ids(hits: &[FusedHit]) -> Vec<usize> {
        hits.iter()
            .map(|hit| {
                hit.location
                    .start_byte
            })
            .collect()
    }

    #[test]
    fn anchored_v1_reserves_vec_v1_quota_and_backfills() {
        let orig = synthetic_list(0..20);
        let vec_v1 = synthetic_list([100, 101, 1, 102]);
        let vec_v2 = synthetic_list([200, 201]);
        let selected = anchored_select(&orig, &[(&orig, 5), (&vec_v1, 2), (&vec_v2, 2)], 10);
        assert_eq!(
            hit_ids(&selected),
            vec![0, 1, 2, 3, 4, 100, 101, 200, 201, 5]
        );
    }

    #[test]
    fn round_robin_deduplicates_across_lanes() {
        let first = synthetic_list([1, 2, 3]);
        let second = synthetic_list([1, 4, 5]);
        assert_eq!(
            hit_ids(&round_robin(&[&first, &second], 4)),
            vec![1, 2, 4, 3]
        );
    }

    #[test]
    fn rrf_family_best_rank_avoids_duplicate_view_stacking() {
        let lanes: Lanes = [
            synthetic_list([1, 2]),
            synthetic_list([2, 1]),
            synthetic_list([1, 2]),
            synthetic_list([2, 1]),
            synthetic_list([1, 2]),
            synthetic_list([2, 1]),
        ];
        let fused = rrf_family_best_rank(&lanes, 2);
        // Both items have best BM25 rank 1/2 and best Vec rank 2/1 -> equal score.
        assert!((fused[0].score - fused[1].score).abs() < 1e-12);
    }
}
