#[cfg(feature = "embeddings")]
mod vector;

#[cfg(feature = "embeddings")]
pub use vector::{VectorEvalError, VectorEvalMetadata, VectorEvalReport, run_eval_with_vectors};
#[cfg(feature = "embeddings")]
mod hybrid;
#[cfg(feature = "embeddings")]
pub use hybrid::{
    HybridEvalError, HybridEvalOptions, HybridEvalReport, HybridPackingReport, QuestionPacking,
    RerankReport, run_eval_with_hybrid,
};

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rusqlite::{Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};

use crate::corpus::{self, corpus_fingerprint, open_for_read};
use crate::search::{
    IndexSnapshot, KeywordError, KeywordIndex, KeywordSearchOptions, build_and_open_snapshot,
    open_snapshot,
};

/// Errors produced when loading evaluation configs/questions or running evaluation.
#[derive(Debug, thiserror::Error)]
pub enum EvalError {
    #[error("invalid evaluation config or question: {0}")]
    InvalidInput(String),
    #[error("evaluation I/O: {0}")]
    Filesystem(#[from] io::Error),
    #[error("TOML config error: {0}")]
    ConfigParse(#[from] toml::de::Error),
    #[error("JSONL parse error on line {line}: {source}")]
    JsonLine {
        line: usize,
        #[source]
        source: serde_json::Error,
    },
    #[error("SQLite: {0}")]
    Database(#[from] rusqlite::Error),
    #[error("reading corpus text: {0}")]
    CorpusRead(#[from] corpus::CorpusReadError),
    #[error("{0}")]
    Keyword(#[from] KeywordError),
    #[error("corpus changed during evaluation; rerun hrr eval")]
    ConcurrentUpdate,
}

/// Evaluation run configuration loaded from TOML (unknown keys are rejected).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalConfig {
    pub questions_path: PathBuf,
    #[serde(default = "default_data_dir")]
    pub data_dir: PathBuf,
    #[serde(default = "default_candidate_limit")]
    pub candidate_limit: usize,
    #[serde(default = "default_result_limit")]
    pub result_limit: usize,
    #[serde(default = "default_modes")]
    pub modes: Vec<String>,
    #[serde(default = "default_split")]
    pub split: String,
    #[serde(default)]
    pub bm25_function_word_weight: Option<f32>,
    #[serde(default)]
    pub bm25_preserve_negations: Option<bool>,
    #[serde(default)]
    pub bm25_heading_weight: Option<f32>,
    #[serde(default)]
    pub bm25_multi_intent_split: Option<bool>,
    #[serde(default)]
    pub bm25_xquad_lambda: Option<f32>,
    #[serde(default)]
    pub bm25_xquad_gamma: Option<f32>,
}

fn default_data_dir() -> PathBuf {
    PathBuf::from(".hrr")
}

fn default_candidate_limit() -> usize {
    50
}

fn default_result_limit() -> usize {
    5
}

fn default_modes() -> Vec<String> {
    vec!["bm25".to_owned()]
}

fn default_split() -> String {
    "dev".to_owned()
}

impl EvalConfig {
    /// Read and validate a TOML evaluation configuration file.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read, contains unknown or malformed keys,
    /// or specifies invalid limits, duplicate/unknown modes, or invalid split names.
    pub fn from_file(path: &Path) -> Result<Self, EvalError> {
        let content = fs::read_to_string(path)?;
        let config: Self = toml::from_str(&content)?;
        config.validate()?;
        Ok(config)
    }

    /// Return the resolved standalone BM25 options, defaulting to
    /// [`KeywordSearchOptions::default`] for omitted fields.
    pub fn bm25_options(&self) -> KeywordSearchOptions {
        let mut options = KeywordSearchOptions::default();
        if let Some(weight) = self.bm25_function_word_weight {
            options.function_word_weight = weight;
        }
        if let Some(preserve) = self.bm25_preserve_negations {
            options.preserve_negations = preserve;
        }
        if let Some(heading_weight) = self.bm25_heading_weight {
            options.heading_weight = heading_weight;
        }
        if let Some(split) = self.bm25_multi_intent_split {
            options.multi_intent_split = split;
        }
        if let Some(lambda) = self.bm25_xquad_lambda {
            options.xquad_lambda = lambda;
        }
        if let Some(gamma) = self.bm25_xquad_gamma {
            options.xquad_gamma = gamma;
        }
        options
    }

    fn validate(&self) -> Result<(), EvalError> {
        if self.candidate_limit == 0 || self.candidate_limit > 200 {
            return Err(EvalError::InvalidInput(
                "candidate_limit must be between 1 and 200".into(),
            ));
        }
        if self.result_limit == 0 || self.result_limit > self.candidate_limit {
            return Err(EvalError::InvalidInput(
                "result_limit must be between 1 and candidate_limit".into(),
            ));
        }
        if self
            .modes
            .is_empty()
        {
            return Err(EvalError::InvalidInput(
                "modes must contain at least one entry".into(),
            ));
        }
        let mut seen_modes = HashSet::new();
        for mode in &self.modes {
            if !matches!(mode.as_str(), "bm25" | "vector" | "hybrid") {
                return Err(EvalError::InvalidInput(format!(
                    "unknown mode {mode:?}; expected bm25, vector, or hybrid"
                )));
            }
            if !seen_modes.insert(mode.as_str()) {
                return Err(EvalError::InvalidInput(format!("duplicate mode {mode:?}")));
            }
        }
        if !matches!(
            self.split
                .as_str(),
            "dev" | "held_out" | "all"
        ) {
            return Err(EvalError::InvalidInput(format!(
                "split must be dev, held_out, or all (got {:?})",
                self.split
            )));
        }
        if let Some(weight) = self.bm25_heading_weight
            && (!weight.is_finite() || weight < 0.0)
        {
            return Err(EvalError::InvalidInput(
                "bm25_heading_weight must be a finite nonnegative number".into(),
            ));
        }
        if let Some(weight) = self.bm25_function_word_weight
            && (!weight.is_finite() || !(0.0..=1.0).contains(&weight))
        {
            return Err(EvalError::InvalidInput(
                "bm25_function_word_weight must be a finite number in 0.0..=1.0".into(),
            ));
        }
        if let Some(weight) = self.bm25_heading_weight
            && (!weight.is_finite() || weight < 0.0)
        {
            return Err(EvalError::InvalidInput(
                "bm25_heading_weight must be a finite nonnegative number".into(),
            ));
        }
        if let Some(lambda) = self.bm25_xquad_lambda
            && (!lambda.is_finite() || !(0.0..=1.0).contains(&lambda))
        {
            return Err(EvalError::InvalidInput(
                "bm25_xquad_lambda must be a finite number in 0.0..=1.0".into(),
            ));
        }
        if let Some(gamma) = self.bm25_xquad_gamma
            && (!gamma.is_finite() || !(0.0..=1.0).contains(&gamma))
        {
            return Err(EvalError::InvalidInput(
                "bm25_xquad_gamma must be a finite number in 0.0..=1.0".into(),
            ));
        }

        Ok(())
    }
}

/// One labeled evaluation question stored as a single JSONL line.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EvalQuestion {
    pub id: String,
    pub split: String,
    pub category: String,
    pub origin: String,
    pub tenant: String,
    #[serde(default)]
    pub sources: Option<Vec<String>>,
    pub question: String,
    pub answerable: bool,
    pub evidence: Vec<EvidenceSpan>,
}

/// One graded evidence byte range keyed to a specific document revision.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvidenceSpan {
    pub source: String,
    pub path: String,
    pub revision: String,
    pub start_byte: usize,
    pub end_byte: usize,
    pub grade: u8,
    /// Eligible spans with the same group name are interchangeable within a question.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

/// One ranked result used for metric calculation and regression inspection.
#[derive(Clone, Debug, Serialize)]
pub struct RankedSpan {
    pub source: String,
    pub path: String,
    pub revision: String,
    pub start_byte: usize,
    pub end_byte: usize,
    pub score: f32,
}

/// Per-question metrics for a ranked list or for the passages retained after packing.
#[derive(Clone, Debug, Serialize)]
pub struct QuestionMetrics {
    pub id: String,
    pub category: String,
    pub answerable: bool,
    pub eligible_spans: usize,
    pub covered_spans: usize,
    pub recall_at_k: Option<f64>,
    pub hit_at_k: Option<f64>,
    pub mrr: Option<f64>,
    pub ndcg_at_k: Option<f64>,
    pub duplicate_slots: usize,
    pub returned_count: usize,
    pub top_score: Option<f32>,
    pub latency_ms: f64,
    pub candidates: Vec<RankedSpan>,
}

/// Aggregate evaluation summary for one retrieval mode.
#[derive(Clone, Debug, Serialize)]
pub struct ModeReport {
    pub mode: String,
    pub status: String,
    pub question_count: usize,
    pub answerable_count: usize,
    pub ndcg_denominator: usize,
    pub ndcg_excluded_zero_ideal: usize,
    pub unanswerable_count: usize,
    pub unanswerable_returned: usize,
    pub unanswerable_top_scores: Vec<f32>,
    pub mean_recall_at_k: f64,
    pub mean_hit_at_k: f64,
    pub mean_mrr: f64,
    pub mean_ndcg_at_k: f64,
    pub total_duplicate_slots: usize,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub by_category: BTreeMap<String, CategorySummary>,
    pub per_question: Vec<QuestionMetrics>,
}

/// Per-category aggregate scores for exploratory reporting.
#[derive(Clone, Debug, Serialize)]
pub struct CategorySummary {
    pub count: usize,
    pub mean_recall_at_k: Option<f64>,
    pub mean_hit_at_k: Option<f64>,
    pub mean_mrr: Option<f64>,
    pub mean_ndcg_at_k: Option<f64>,
}

/// Full report returned by [`run_eval`].
#[derive(Clone, Debug, Serialize)]
pub struct EvalReport {
    pub split: String,
    pub result_limit: usize,
    pub candidate_limit: usize,
    pub corpus_fingerprint: String,
    pub questions_blake3: String,
    pub hardware: String,
    pub keyword_index_bytes: Option<u64>,
    pub modes: Vec<ModeReport>,
}

type DocRevisionKey<'a> = (&'a str, &'a str, &'a str);
type RangeMap<'a> = HashMap<DocRevisionKey<'a>, Vec<(usize, usize)>>;

/// Load and validate all JSONL questions from `path`.
///
/// # Errors
///
/// Returns an error if the file cannot be read, any line fails JSON parsing, or any
/// question violates the schema rules in `docs/SPEC.md` (duplicate ID or question text,
/// blank category/origin, duplicate source filter, missing revision, invalid range,
/// repeated label, empty explicit sources, evidence on an unanswerable question,
/// cross-split document overlap, or answerable without in-scope evidence with grade >= 2).
pub fn load_questions(path: &Path) -> Result<Vec<EvalQuestion>, EvalError> {
    let content = fs::read_to_string(path)?;
    parse_questions_str(&content)
}

fn parse_questions_str(content: &str) -> Result<Vec<EvalQuestion>, EvalError> {
    let mut questions = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut seen_texts = HashSet::new();
    let mut doc_splits: HashMap<(String, String, String), String> = HashMap::new();

    for (line_index, line) in content
        .lines()
        .enumerate()
    {
        if line
            .trim()
            .is_empty()
        {
            continue;
        }
        let line_number = line_index + 1;
        let mut question: EvalQuestion =
            serde_json::from_str(line).map_err(|source| EvalError::JsonLine {
                line: line_number,
                source,
            })?;
        // Canonicalize revision hex to lowercase before duplicate and corpus checks.
        for span in &mut question.evidence {
            span.revision = span
                .revision
                .to_ascii_lowercase();
        }
        validate_question(
            &question,
            &mut seen_ids,
            &mut seen_texts,
            &mut doc_splits,
            line_number,
        )?;
        questions.push(question);
    }

    Ok(questions)
}

fn validate_question(
    question: &EvalQuestion,
    seen_ids: &mut HashSet<String>,
    seen_texts: &mut HashSet<String>,
    doc_splits: &mut HashMap<(String, String, String), String>,
    line: usize,
) -> Result<(), EvalError> {
    let invalid = |msg: String| EvalError::InvalidInput(format!("line {line}: {msg}"));
    if question
        .id
        .trim()
        .is_empty()
    {
        return Err(invalid("question id must not be blank".into()));
    }
    if !seen_ids.insert(
        question
            .id
            .clone(),
    ) {
        return Err(invalid(format!("duplicate question id {:?}", question.id)));
    }
    if !matches!(
        question
            .split
            .as_str(),
        "dev" | "held_out"
    ) {
        return Err(invalid(format!(
            "split must be dev or held_out (got {:?})",
            question.split
        )));
    }
    if question
        .category
        .trim()
        .is_empty()
    {
        return Err(invalid("category must not be blank".into()));
    }
    if question
        .origin
        .trim()
        .is_empty()
    {
        return Err(invalid("origin must not be blank".into()));
    }
    if question
        .tenant
        .trim()
        .is_empty()
    {
        return Err(invalid("tenant must not be blank".into()));
    }
    let normalized_text = question
        .question
        .trim()
        .to_lowercase();
    if normalized_text.is_empty() {
        return Err(invalid("question text must not be blank".into()));
    }
    if !seen_texts.insert(normalized_text) {
        return Err(invalid(format!(
            "duplicate question text for {:?}",
            question.id
        )));
    }
    if matches!(&question.sources, Some(list) if list.is_empty()) {
        return Err(invalid("explicit sources list must not be empty".into()));
    }
    if let Some(sources) = &question.sources {
        let mut seen_sources = HashSet::new();
        for source in sources {
            if source
                .trim()
                .is_empty()
            {
                return Err(invalid("source IDs must not be blank".into()));
            }
            if !seen_sources.insert(source.as_str()) {
                return Err(invalid(format!("duplicate source filter {source:?}")));
            }
        }
    }
    if !question.answerable
        && !question
            .evidence
            .is_empty()
    {
        return Err(invalid(format!(
            "unanswerable question {:?} must not include evidence spans",
            question.id
        )));
    }

    let mut seen_labels = HashSet::new();
    let mut has_in_scope_eligible = false;
    for span in &question.evidence {
        if span
            .source
            .trim()
            .is_empty()
            || span
                .path
                .trim()
                .is_empty()
        {
            return Err(invalid("evidence source and path must not be blank".into()));
        }
        if !is_valid_blake3_hex(&span.revision) {
            return Err(invalid(format!(
                "evidence revision must be 64 hex chars (got {:?})",
                span.revision
            )));
        }
        if span.start_byte >= span.end_byte {
            return Err(invalid(format!(
                "invalid evidence range {}..{}",
                span.start_byte, span.end_byte
            )));
        }
        if span.grade > 3 {
            return Err(invalid(format!(
                "evidence grade must be 0..=3 (got {})",
                span.grade
            )));
        }
        if span
            .group
            .as_deref()
            .is_some_and(|group| {
                group
                    .trim()
                    .is_empty()
                    || group.trim() != group
                    || span.grade < 2
            })
        {
            return Err(invalid(
                "evidence group must be a nonblank, trimmed name on grade 2 or 3 evidence".into(),
            ));
        }

        let label_key = (
            span.source
                .as_str(),
            span.path
                .as_str(),
            span.revision
                .as_str(),
            span.start_byte,
            span.end_byte,
        );
        if !seen_labels.insert(label_key) {
            return Err(invalid(format!(
                "duplicate evidence label {}/{}:{}..{}",
                span.source, span.path, span.start_byte, span.end_byte
            )));
        }
        let doc_key = (
            question
                .tenant
                .clone(),
            span.source
                .clone(),
            span.path
                .clone(),
        );
        match doc_splits.entry(doc_key) {
            std::collections::hash_map::Entry::Occupied(existing) => {
                if existing.get() != &question.split {
                    let (tenant, source, path) = existing.key();
                    return Err(invalid(format!(
                        "cross-split document overlap for {tenant}/{source}/{path} ({} vs {})",
                        existing.get(),
                        question.split
                    )));
                }
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(
                    question
                        .split
                        .clone(),
                );
            }
        }
        if span.grade >= 2 && is_source_allowed(question, &span.source) {
            has_in_scope_eligible = true;
        }
    }

    if question.answerable && !has_in_scope_eligible {
        return Err(invalid(format!(
            "answerable question {:?} has no in-scope evidence span with grade >= 2",
            question.id
        )));
    }

    Ok(())
}

fn validate_evidence_against_sqlite(
    connection: &Connection,
    questions: &[EvalQuestion],
) -> Result<EvidenceDocs, EvalError> {
    let mut documents = EvidenceDocs::new();
    let mut statement = connection.prepare_cached(
        "SELECT revision, original FROM documents
         WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3",
    )?;
    for question in questions {
        for span in &question.evidence {
            let key = (
                question
                    .tenant
                    .clone(),
                span.source
                    .clone(),
                span.path
                    .clone(),
                span.revision
                    .clone(),
            );
            if let Some(document) = documents.get(&key) {
                let text = &document.text;
                if span.end_byte > text.len()
                    || !text.is_char_boundary(span.start_byte)
                    || !text.is_char_boundary(span.end_byte)
                {
                    return Err(EvalError::InvalidInput(format!(
                        "question {:?}: range {}..{} out of bounds or not UTF-8 aligned for {}/{}",
                        question.id, span.start_byte, span.end_byte, span.source, span.path
                    )));
                }
                continue;
            }
            let row: Option<(Vec<u8>, Vec<u8>)> = statement
                .query_row(
                    rusqlite::params![&question.tenant, &span.source, &span.path],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            let Some((stored_rev, original)) = row else {
                return Err(EvalError::InvalidInput(format!(
                    "question {:?}: evidence document {}/{}/{} not found in corpus",
                    question.id, question.tenant, span.source, span.path
                )));
            };
            let rev_hash: blake3::Hash = span
                .revision
                .parse()
                .map_err(|_| {
                    EvalError::InvalidInput(format!(
                        "question {:?}: invalid revision hex {:?}",
                        question.id, span.revision
                    ))
                })?;
            if stored_rev.as_slice() != rev_hash.as_bytes() {
                return Err(EvalError::InvalidInput(format!(
                    "question {:?}: revision mismatch for {}/{}/{}",
                    question.id, question.tenant, span.source, span.path
                )));
            }
            let text = String::from_utf8(original).map_err(|error| {
                EvalError::InvalidInput(format!(
                    "question {:?}: document {}/{}/{} is not valid UTF-8: {error}",
                    question.id, question.tenant, span.source, span.path
                ))
            })?;
            if span.end_byte > text.len()
                || !text.is_char_boundary(span.start_byte)
                || !text.is_char_boundary(span.end_byte)
            {
                return Err(EvalError::InvalidInput(format!(
                    "question {:?}: range {}..{} out of bounds or not UTF-8 aligned for {}/{}",
                    question.id, span.start_byte, span.end_byte, span.source, span.path
                )));
            }
            documents.insert(key, EvidenceDocument::new(text, &span.path));
        }
    }

    Ok(documents)
}

fn is_source_allowed(question: &EvalQuestion, source: &str) -> bool {
    match &question.sources {
        None => true,
        Some(allowed) => allowed
            .iter()
            .any(|entry| entry == source),
    }
}

fn is_valid_blake3_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
}

/// Score one question against its ranked candidate list and the eligible corpus chunk
/// grades (used to compute ideal DCG for nDCG@k). Only evidence inside `question.sources`
/// participates in Recall@k, Hit@k, MRR, and nDCG@k.
///
/// Without passage text, `duplicate_slots` counts repeated chunk locations. Full eval
/// runners overwrite it using exact passage text via `populate_text_duplicate_slots`.
pub fn score_question(
    question: &EvalQuestion,
    candidates: &[RankedSpan],
    corpus_chunk_grades: &[u8],
    result_limit: usize,
) -> QuestionMetrics {
    score_with_citations(question, candidates, &[], corpus_chunk_grades, result_limit)
}

type EvidenceDocs = HashMap<(String, String, String, String), EvidenceDocument>;

/// Original UTF-8 text with the ingestion parser's ordered scaffolding ranges.
struct EvidenceDocument {
    text: String,
    scaffolding: Vec<std::ops::Range<usize>>,
}

impl EvidenceDocument {
    fn new(text: String, path: &str) -> Self {
        let scaffolding = if path
            .to_ascii_lowercase()
            .ends_with(".md")
        {
            let filename = Path::new(path)
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .unwrap_or(path);
            crate::ingest::parse_document(&text, filename, crate::ingest::DocumentFormat::Markdown)
                .html_scaffolding_spans
        } else {
            Vec::new()
        };
        Self { text, scaffolding }
    }

    fn is_invisible_gap(&self, start: usize, end: usize) -> bool {
        start < end
            && end
                <= self
                    .text
                    .len()
            && self
                .text
                .is_char_boundary(start)
            && self
                .text
                .is_char_boundary(end)
            && crate::ingest::is_covered_by_spans(&self.text, &(start..end), &self.scaffolding)
    }
}

/// Group eligible alternatives once, leaving ungrouped spans as separate requirements.
fn evidence_groups<'a>(
    eligible: impl Iterator<Item = &'a EvidenceSpan>,
) -> Vec<Vec<&'a EvidenceSpan>> {
    let mut groups: Vec<Vec<&EvidenceSpan>> = Vec::new();
    let mut named_groups = HashMap::new();
    for span in eligible {
        if let Some(name) = span
            .group
            .as_deref()
        {
            let index = *named_groups
                .entry(name)
                .or_insert_with(|| {
                    let index = groups.len();
                    groups.push(Vec::new());
                    index
                });
            groups[index].push(span);
        } else {
            groups.push(vec![span]);
        }
    }
    groups
}

fn covers_any_span(
    spans: &[&EvidenceSpan],
    ranges: &RangeMap<'_>,
    tenant: &str,
    evidence_docs: Option<&EvidenceDocs>,
) -> bool {
    spans
        .iter()
        .any(|span| {
            let doc = lookup_doc(
                evidence_docs,
                tenant,
                &(&span.source, &span.path, &span.revision),
            );
            is_span_covered_in_doc(span, ranges, doc)
        })
}

fn score_with_citations(
    question: &EvalQuestion,
    candidates: &[RankedSpan],
    alternate_citations: &[Vec<RankedSpan>],
    corpus_chunk_grades: &[u8],
    result_limit: usize,
) -> QuestionMetrics {
    score_with_citations_and_docs(
        question,
        candidates,
        alternate_citations,
        corpus_chunk_grades,
        result_limit,
        None,
    )
}

fn score_with_citations_and_docs(
    question: &EvalQuestion,
    candidates: &[RankedSpan],
    alternate_citations: &[Vec<RankedSpan>],
    corpus_chunk_grades: &[u8],
    result_limit: usize,
    evidence_docs: Option<&EvidenceDocs>,
) -> QuestionMetrics {
    let top_k = &candidates[..candidates
        .len()
        .min(result_limit)];
    let duplicate_slots = count_duplicate_slots(top_k);
    let top_score = top_k
        .first()
        .map(|span| span.score);

    if !question.answerable {
        return QuestionMetrics {
            id: question
                .id
                .clone(),
            category: question
                .category
                .clone(),
            answerable: false,
            eligible_spans: 0,
            covered_spans: 0,
            recall_at_k: None,
            hit_at_k: None,
            mrr: None,
            ndcg_at_k: None,
            duplicate_slots,
            returned_count: top_k.len(),
            top_score,
            latency_ms: 0.0,
            candidates: candidates.to_vec(),
        };
    }

    let in_scope_evidence: Vec<&EvidenceSpan> = question
        .evidence
        .iter()
        .filter(|span| is_source_allowed(question, &span.source))
        .collect();
    let eligible: Vec<&EvidenceSpan> = in_scope_evidence
        .iter()
        .copied()
        .filter(|span| span.grade >= 2)
        .collect();

    // Citations of the same passage contribute coverage at the same rank.
    let top_k_ranges = covered_ranges(top_k, alternate_citations, &question.tenant, evidence_docs);
    let groups = evidence_groups(
        eligible
            .iter()
            .copied(),
    );
    let covered_spans = groups
        .iter()
        .filter(|group| covers_any_span(group, &top_k_ranges, &question.tenant, evidence_docs))
        .count();
    let recall_at_k = if groups.is_empty() {
        0.0
    } else {
        covered_spans as f64 / groups.len() as f64
    };
    let hit_at_k = if covered_spans > 0 { 1.0 } else { 0.0 };

    // Compute evidence-completion MRR across the full candidate list.
    let mrr = compute_completion_mrr(
        &eligible,
        candidates,
        alternate_citations,
        &question.tenant,
        evidence_docs,
    );

    // Compute nDCG@k using each individual chunk's highest fully contained in-scope span grade.
    let ideal_dcg = compute_ideal_dcg(corpus_chunk_grades, result_limit);
    let ndcg_at_k = if ideal_dcg == 0.0 {
        None
    } else {
        let mut dcg = 0.0;
        for (index, hit) in top_k
            .iter()
            .enumerate()
        {
            let grade = citations_at_rank(hit, alternate_citations, index)
                .map(|citation| chunk_grade(citation, &in_scope_evidence))
                .max()
                .unwrap_or(0);
            if grade > 0 {
                dcg += dcg_gain(grade) / ((index as f64 + 2.0).log2());
            }
        }
        Some(dcg / ideal_dcg)
    };

    QuestionMetrics {
        id: question
            .id
            .clone(),
        category: question
            .category
            .clone(),
        answerable: true,
        eligible_spans: groups.len(),
        covered_spans,
        recall_at_k: Some(recall_at_k),
        hit_at_k: Some(hit_at_k),
        mrr: Some(mrr),
        ndcg_at_k,
        duplicate_slots,
        returned_count: top_k.len(),
        top_score,
        latency_ms: 0.0,
        candidates: candidates.to_vec(),
    }
}

fn citations_at_rank<'a>(
    hit: &'a RankedSpan,
    alternate_citations: &'a [Vec<RankedSpan>],
    index: usize,
) -> impl Iterator<Item = &'a RankedSpan> {
    std::iter::once(hit).chain(
        alternate_citations
            .get(index)
            .into_iter()
            .flatten(),
    )
}

fn lookup_doc<'a>(
    evidence_docs: Option<&'a EvidenceDocs>,
    tenant: &str,
    key: &(&str, &str, &str),
) -> Option<&'a EvidenceDocument> {
    let docs = evidence_docs?;
    docs.get(&(
        tenant.to_owned(),
        key.0
            .to_owned(),
        key.1
            .to_owned(),
        key.2
            .to_owned(),
    ))
}

fn covered_ranges<'a>(
    hits: &'a [RankedSpan],
    alternate_citations: &'a [Vec<RankedSpan>],
    tenant: &str,
    evidence_docs: Option<&EvidenceDocs>,
) -> RangeMap<'a> {
    let mut ranges: RangeMap<'_> = HashMap::new();
    for (index, hit) in hits
        .iter()
        .enumerate()
    {
        for citation in citations_at_rank(hit, alternate_citations, index) {
            ranges
                .entry((&citation.source, &citation.path, &citation.revision))
                .or_default()
                .push((citation.start_byte, citation.end_byte));
        }
    }
    for (key, intervals) in &mut ranges {
        let doc = lookup_doc(evidence_docs, tenant, key);
        merge_intervals(intervals, doc);
    }
    ranges
}

fn compute_completion_mrr(
    eligible: &[&EvidenceSpan],
    candidates: &[RankedSpan],
    alternate_citations: &[Vec<RankedSpan>],
    tenant: &str,
    evidence_docs: Option<&EvidenceDocs>,
) -> f64 {
    let mut accumulated: RangeMap<'_> = HashMap::new();
    for (index, hit) in candidates
        .iter()
        .enumerate()
    {
        for citation in citations_at_rank(hit, alternate_citations, index) {
            let key = (
                citation
                    .source
                    .as_str(),
                citation
                    .path
                    .as_str(),
                citation
                    .revision
                    .as_str(),
            );
            let doc = lookup_doc(evidence_docs, tenant, &key);
            let entry = accumulated
                .entry(key)
                .or_default();
            entry.push((citation.start_byte, citation.end_byte));
            merge_intervals(entry, doc);
        }

        if covers_any_span(eligible, &accumulated, tenant, evidence_docs) {
            return 1.0 / (index as f64 + 1.0);
        }
    }

    0.0
}

/// Merge overlapping or contiguous ranges and gaps containing only invisible bytes.
fn merge_intervals(ranges: &mut Vec<(usize, usize)>, doc: Option<&EvidenceDocument>) {
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut write = 0;
    for read in 1..ranges.len() {
        let prev_end = ranges[write].1;
        let next_start = ranges[read].0;
        if next_start <= prev_end
            || doc.is_some_and(|doc| doc.is_invisible_gap(prev_end, next_start))
        {
            ranges[write].1 = prev_end.max(ranges[read].1);
        } else {
            write += 1;
            ranges[write] = ranges[read];
        }
    }
    ranges.truncate(write + 1);
}

fn is_span_covered_in_doc(
    span: &EvidenceSpan,
    merged: &RangeMap<'_>,
    doc: Option<&EvidenceDocument>,
) -> bool {
    let key = (
        span.source
            .as_str(),
        span.path
            .as_str(),
        span.revision
            .as_str(),
    );
    let Some(intervals) = merged.get(&key) else {
        return false;
    };
    intervals
        .iter()
        .any(|&(start, end)| {
            let covers_start = start <= span.start_byte
                || (start < span.end_byte
                    && doc.is_some_and(|doc| doc.is_invisible_gap(span.start_byte, start)));
            let covers_end = end >= span.end_byte
                || (end > span.start_byte
                    && doc.is_some_and(|doc| doc.is_invisible_gap(end, span.end_byte)));
            start < span.end_byte && end > span.start_byte && covers_start && covers_end
        })
}

fn chunk_grade(hit: &RankedSpan, evidence: &[&EvidenceSpan]) -> u8 {
    evidence
        .iter()
        .filter(|span| {
            span.source == hit.source
                && span.path == hit.path
                && span.revision == hit.revision
                && hit.start_byte <= span.start_byte
                && span.end_byte <= hit.end_byte
        })
        .map(|span| span.grade)
        .max()
        .unwrap_or(0)
}

fn dcg_gain(grade: u8) -> f64 {
    ((1u32 << grade) - 1) as f64
}

fn compute_ideal_dcg(corpus_chunk_grades: &[u8], limit: usize) -> f64 {
    let mut sorted: Vec<u8> = corpus_chunk_grades
        .iter()
        .copied()
        .filter(|&grade| grade > 0)
        .collect();
    sorted.sort_unstable_by(|left, right| right.cmp(left));
    sorted.truncate(limit);

    let mut idcg = 0.0;
    for (index, grade) in sorted
        .into_iter()
        .enumerate()
    {
        idcg += dcg_gain(grade) / ((index as f64 + 2.0).log2());
    }
    idcg
}

fn count_duplicate_texts<'a>(texts: impl IntoIterator<Item = &'a str>) -> usize {
    let mut seen = HashSet::new();
    texts
        .into_iter()
        .filter(|text| !seen.insert(*text))
        .count()
}

/// Replace location-based `duplicate_slots` with repeated exact-text counts in the top
/// `result_limit` hits so BM25, vector, and hybrid evals follow the same definition.
fn populate_text_duplicate_slots(
    data_dir: &Path,
    dataset: &EvalDataset,
    reports: &mut [QuestionMetrics],
    result_limit: usize,
) -> Result<(), EvalError> {
    let total_hits: usize = reports
        .iter()
        .map(|metrics| {
            metrics
                .candidates
                .len()
                .min(result_limit)
        })
        .sum();
    if total_hits == 0 {
        return Ok(());
    }

    let mut locations = Vec::with_capacity(total_hits);
    for (question, metrics) in dataset
        .questions
        .iter()
        .zip(reports.iter())
    {
        for hit in metrics
            .candidates
            .iter()
            .take(result_limit)
        {
            let revision = hit
                .revision
                .parse::<blake3::Hash>()
                .map_err(|_| {
                    EvalError::InvalidInput(format!(
                        "invalid candidate revision {:?} for question {:?}",
                        hit.revision, question.id
                    ))
                })?;
            locations.push(corpus::ChunkLocation {
                tenant_id: question
                    .tenant
                    .as_str(),
                source_id: hit
                    .source
                    .as_str(),
                relative_path: hit
                    .path
                    .as_str(),
                revision: *revision.as_bytes(),
                start_byte: hit.start_byte,
                end_byte: hit.end_byte,
            });
        }
    }

    let mut connection = corpus::open_for_read(data_dir)?;
    let transaction = connection.transaction()?;
    if corpus::corpus_fingerprint(&transaction)? != dataset.corpus_digest {
        return Err(EvalError::ConcurrentUpdate);
    }

    let texts = corpus::load_chunk_texts_from(&transaction, locations)?;
    let mut offset = 0;
    for metrics in reports {
        let count = metrics
            .candidates
            .len()
            .min(result_limit);
        metrics.duplicate_slots = count_duplicate_texts(
            texts[offset..offset + count]
                .iter()
                .map(String::as_str),
        );
        offset += count;
    }

    Ok(())
}

fn count_duplicate_slots(hits: &[RankedSpan]) -> usize {
    let mut seen = HashSet::new();
    let mut duplicates = 0;
    for hit in hits {
        let key = (
            hit.source
                .as_str(),
            hit.path
                .as_str(),
            hit.revision
                .as_str(),
            hit.start_byte,
            hit.end_byte,
        );
        if !seen.insert(key) {
            duplicates += 1;
        }
    }
    duplicates
}

/// Run evaluation according to `config` without loading ONNX. Modes not yet built
/// (`vector`, `hybrid`) are reported explicitly as unavailable.
///
/// # Errors
///
/// Returns an error if config/questions are invalid, evidence spans fail SQLite
/// verification, the corpus changes between snapshot capture and index opening
/// (`EvalError::ConcurrentUpdate`), or BM25 search fails.
pub fn run_eval(config: &EvalConfig) -> Result<EvalReport, EvalError> {
    let dataset = EvalDataset::load(
        config,
        #[cfg(feature = "embeddings")]
        false,
    )?;
    evaluate_modes(config, dataset, Vec::new(), None)
}

struct EvalDataset {
    questions: Vec<EvalQuestion>,
    corpus_grades_by_question: Vec<Vec<u8>>,
    evidence_docs: EvidenceDocs,
    corpus_digest: String,
    questions_blake3: String,
    #[cfg(feature = "embeddings")]
    vector_digest: Option<String>,
}

impl EvalDataset {
    fn load(
        config: &EvalConfig,
        #[cfg(feature = "embeddings")] include_vectors: bool,
    ) -> Result<Self, EvalError> {
        // Phase 1: load, hash, and validate questions, then read and release one SQLite snapshot.
        config.validate()?;
        let questions_content = fs::read_to_string(&config.questions_path)?;
        let questions_blake3 = blake3::hash(questions_content.as_bytes())
            .to_hex()
            .to_string();
        let all_questions = parse_questions_str(&questions_content)?;
        let questions: Vec<EvalQuestion> = all_questions
            .into_iter()
            .filter(|question| config.split == "all" || question.split == config.split)
            .collect();

        let mut connection = open_for_read(&config.data_dir)?;
        // Pin one brief read snapshot so validation, fingerprint, and ideal DCG agree, then
        // release it before opening Tantivy or scoring so concurrent ingests are not blocked.
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Deferred)?;
        let evidence_docs = validate_evidence_against_sqlite(&transaction, &questions)?;
        let corpus_digest = corpus_fingerprint(&transaction)?;
        #[cfg(feature = "embeddings")]
        let vector_digest = include_vectors
            .then(|| crate::search::VectorIndex::fingerprint_corpus(&transaction))
            .transpose()?;
        let mut corpus_grades_by_question = Vec::with_capacity(questions.len());
        for question in &questions {
            let grades = if question.answerable {
                load_corpus_chunk_grades(&transaction, question)?
            } else {
                Vec::new()
            };
            corpus_grades_by_question.push(grades);
        }
        Ok(Self {
            questions,
            corpus_grades_by_question,
            evidence_docs,
            corpus_digest,
            questions_blake3,
            #[cfg(feature = "embeddings")]
            vector_digest,
        })
    }
}

fn evaluate_modes(
    config: &EvalConfig,
    dataset: EvalDataset,
    mut supplied_reports: Vec<ModeReport>,
    mut keyword_snapshot: Option<IndexSnapshot>,
) -> Result<EvalReport, EvalError> {
    let mut keyword_index_bytes = keyword_snapshot
        .as_ref()
        .map(|snapshot| snapshot.dir_bytes);
    let mut mode_reports = Vec::with_capacity(
        config
            .modes
            .len(),
    );
    for mode in &config.modes {
        if let Some(index) = supplied_reports
            .iter()
            .position(|report| &report.mode == mode)
        {
            mode_reports.push(supplied_reports.remove(index));
            continue;
        }
        if mode != "bm25" {
            mode_reports.push(ModeReport {
                mode: mode.clone(),
                status: "unavailable".to_owned(),
                question_count: 0,
                answerable_count: 0,
                ndcg_denominator: 0,
                ndcg_excluded_zero_ideal: 0,
                unanswerable_count: 0,
                unanswerable_returned: 0,
                unanswerable_top_scores: Vec::new(),
                mean_recall_at_k: 0.0,
                mean_hit_at_k: 0.0,
                mean_mrr: 0.0,
                mean_ndcg_at_k: 0.0,
                total_duplicate_slots: 0,
                p50_latency_ms: 0.0,
                p95_latency_ms: 0.0,
                by_category: BTreeMap::new(),
                per_question: Vec::new(),
            });
            continue;
        }

        let snapshot = match keyword_snapshot.take() {
            Some(snapshot) => snapshot,
            None => open_bm25_snapshot(&config.data_dir, &dataset.corpus_digest)?,
        };
        keyword_index_bytes = Some(snapshot.dir_bytes);

        let mut per_question = evaluate_bm25_questions(&snapshot.index, &dataset, config)?;
        populate_text_duplicate_slots(
            &config.data_dir,
            &dataset,
            &mut per_question,
            config.result_limit,
        )?;
        mode_reports.push(aggregate_mode_report("bm25", per_question));
    }

    // Phase 3: return report with reproducibility metadata.
    Ok(EvalReport {
        split: config
            .split
            .clone(),
        result_limit: config.result_limit,
        candidate_limit: config.candidate_limit,
        corpus_fingerprint: dataset.corpus_digest,
        questions_blake3: dataset.questions_blake3,
        hardware: format!(
            "{}/{} ({} threads)",
            std::env::consts::OS,
            std::env::consts::ARCH,
            std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
        ),
        keyword_index_bytes,
        modes: mode_reports,
    })
}

fn open_bm25_snapshot(data_dir: &Path, corpus_digest: &str) -> Result<IndexSnapshot, EvalError> {
    if let Some(snapshot) = open_snapshot(data_dir)?
        && snapshot.fingerprint == corpus_digest
    {
        return Ok(snapshot);
    }

    // `open_snapshot` released its shared lock before returning, so rebuilding cannot deadlock.
    // `build_and_open_snapshot` keeps its exclusive lock until the manual-reload reader opens.
    let snapshot = build_and_open_snapshot(data_dir)?;
    if snapshot.fingerprint == corpus_digest {
        Ok(snapshot)
    } else {
        Err(EvalError::ConcurrentUpdate)
    }
}

fn evaluate_bm25_questions(
    index: &KeywordIndex,
    dataset: &EvalDataset,
    config: &EvalConfig,
) -> Result<Vec<QuestionMetrics>, EvalError> {
    let bm25_options = config.bm25_options();
    evaluate_questions(dataset, config.result_limit, |question| {
        let source_refs: Option<Vec<&str>> = question
            .sources
            .as_ref()
            .map(|list| {
                list.iter()
                    .map(String::as_str)
                    .collect()
            });
        let started = Instant::now();
        let hits = index.search_with_options(
            &question.question,
            &question.tenant,
            source_refs.as_deref(),
            config.candidate_limit,
            &bm25_options,
        )?;
        let latency_ms = started
            .elapsed()
            .as_secs_f64()
            * 1000.0;

        let candidates: Vec<RankedSpan> = hits
            .into_iter()
            .map(|hit| RankedSpan {
                source: hit.source_id,
                path: hit.relative_path,
                revision: blake3::Hash::from_bytes(hit.revision)
                    .to_hex()
                    .to_string(),
                start_byte: hit.start_byte,
                end_byte: hit.end_byte,
                score: hit.score,
            })
            .collect();
        Ok((candidates, latency_ms))
    })
}

fn evaluate_questions<E>(
    dataset: &EvalDataset,
    result_limit: usize,
    mut retrieve: impl FnMut(&EvalQuestion) -> Result<(Vec<RankedSpan>, f64), E>,
) -> Result<Vec<QuestionMetrics>, E> {
    dataset
        .questions
        .iter()
        .zip(&dataset.corpus_grades_by_question)
        .map(|(question, corpus_grades)| {
            let (candidates, latency_ms) = retrieve(question)?;
            let mut metrics = score_with_citations_and_docs(
                question,
                &candidates,
                &[],
                corpus_grades,
                result_limit,
                Some(&dataset.evidence_docs),
            );
            metrics.latency_ms = latency_ms;
            Ok(metrics)
        })
        .collect()
}

fn load_corpus_chunk_grades(
    connection: &Connection,
    question: &EvalQuestion,
) -> Result<Vec<u8>, EvalError> {
    let mut statement = connection.prepare_cached(
        "SELECT start_byte, end_byte FROM chunks
         WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3 AND revision = ?4",
    )?;
    let mut grades = Vec::new();
    let mut seen_chunks = HashSet::new();

    // Group in-scope evidence spans by document revision so each document is queried once.
    let mut by_doc: HashMap<DocRevisionKey<'_>, Vec<&EvidenceSpan>> = HashMap::new();
    for span in &question.evidence {
        if !is_source_allowed(question, &span.source) {
            continue;
        }
        by_doc
            .entry((&span.source, &span.path, &span.revision))
            .or_default()
            .push(span);
    }

    for ((source, path, rev_hex), spans) in by_doc {
        let Ok(rev_hash) = rev_hex.parse::<blake3::Hash>() else {
            continue;
        };
        let mut rows = statement.query(rusqlite::params![
            &question.tenant,
            source,
            path,
            rev_hash
                .as_bytes()
                .as_slice()
        ])?;
        while let Some(row) = rows.next()? {
            let start = row.get::<_, i64>(0)? as usize;
            let end = row.get::<_, i64>(1)? as usize;
            if !seen_chunks.insert((source, path, rev_hex, start, end)) {
                continue;
            }
            let max_grade = spans
                .iter()
                .filter(|span| start <= span.start_byte && span.end_byte <= end)
                .map(|span| span.grade)
                .max()
                .unwrap_or(0);
            if max_grade > 0 {
                grades.push(max_grade);
            }
        }
    }

    Ok(grades)
}

fn aggregate_mode_report(mode: &str, per_question: Vec<QuestionMetrics>) -> ModeReport {
    let mut answerable_count = 0usize;
    let mut ndcg_denominator = 0usize;
    let mut ndcg_excluded_zero_ideal = 0usize;
    let mut unanswerable_count = 0usize;
    let mut unanswerable_returned = 0usize;
    let mut unanswerable_top_scores = Vec::new();
    let mut recall_sum = 0.0;
    let mut hit_sum = 0.0;
    let mut mrr_sum = 0.0;
    let mut ndcg_sum = 0.0;
    let mut total_duplicate_slots = 0usize;
    let mut latencies: Vec<f64> = per_question
        .iter()
        .map(|item| item.latency_ms)
        .collect();
    latencies.sort_by(f64::total_cmp);

    let mut category_buckets: BTreeMap<String, Vec<&QuestionMetrics>> = BTreeMap::new();
    for item in &per_question {
        category_buckets
            .entry(
                item.category
                    .clone(),
            )
            .or_default()
            .push(item);
        total_duplicate_slots += item.duplicate_slots;

        if item.answerable {
            answerable_count += 1;
            recall_sum += item
                .recall_at_k
                .unwrap_or(0.0);
            hit_sum += item
                .hit_at_k
                .unwrap_or(0.0);
            mrr_sum += item
                .mrr
                .unwrap_or(0.0);
            if let Some(ndcg) = item.ndcg_at_k {
                ndcg_sum += ndcg;
                ndcg_denominator += 1;
            } else {
                ndcg_excluded_zero_ideal += 1;
            }
        } else {
            unanswerable_count += 1;
            if item.returned_count > 0 {
                unanswerable_returned += 1;
                if let Some(score) = item.top_score {
                    unanswerable_top_scores.push(score);
                }
            }
        }
    }

    let mut by_category = BTreeMap::new();
    for (category, items) in category_buckets {
        let count = items.len();
        let answerable_items: Vec<_> = items
            .iter()
            .filter(|item| item.answerable)
            .collect();
        let ndcg_scores: Vec<f64> = answerable_items
            .iter()
            .filter_map(|item| item.ndcg_at_k)
            .collect();
        by_category.insert(
            category,
            CategorySummary {
                count,
                mean_recall_at_k: (!answerable_items.is_empty()).then(|| {
                    answerable_items
                        .iter()
                        .filter_map(|item| item.recall_at_k)
                        .sum::<f64>()
                        / answerable_items.len() as f64
                }),
                mean_hit_at_k: (!answerable_items.is_empty()).then(|| {
                    answerable_items
                        .iter()
                        .filter_map(|item| item.hit_at_k)
                        .sum::<f64>()
                        / answerable_items.len() as f64
                }),
                mean_mrr: (!answerable_items.is_empty()).then(|| {
                    answerable_items
                        .iter()
                        .filter_map(|item| item.mrr)
                        .sum::<f64>()
                        / answerable_items.len() as f64
                }),
                mean_ndcg_at_k: (!ndcg_scores.is_empty()).then(|| {
                    ndcg_scores
                        .iter()
                        .sum::<f64>()
                        / ndcg_scores.len() as f64
                }),
            },
        );
    }

    let mean = |sum: f64, denom: usize| if denom == 0 { 0.0 } else { sum / denom as f64 };
    ModeReport {
        mode: mode.to_owned(),
        status: "ok".to_owned(),
        question_count: per_question.len(),
        answerable_count,
        ndcg_denominator,
        ndcg_excluded_zero_ideal,
        unanswerable_count,
        unanswerable_returned,
        unanswerable_top_scores,
        mean_recall_at_k: mean(recall_sum, answerable_count),
        mean_hit_at_k: mean(hit_sum, answerable_count),
        mean_mrr: mean(mrr_sum, answerable_count),
        mean_ndcg_at_k: mean(ndcg_sum, ndcg_denominator),
        total_duplicate_slots,
        p50_latency_ms: percentile(&latencies, 0.50),
        p95_latency_ms: percentile(&latencies, 0.95),
        by_category,
        per_question,
    }
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((sorted.len() as f64) * fraction).ceil() as usize;
    let index = rank
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[index]
}
