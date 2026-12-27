use super::super::compare_ranked_hits;

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

/// Default BM25 term-frequency saturation parameter (matches Tantivy's `BM25Weight`).
pub const DEFAULT_BM25_K1: f32 = 1.2;

/// Default BM25 document-length normalization parameter (matches Tantivy's `BM25Weight`).
pub const DEFAULT_BM25_B: f32 = 0.75;

/// Default query-time weight multiplier for generic English function words when a query
/// also contains at least one non-function-word term.
pub const DEFAULT_FUNCTION_WORD_WEIGHT: f32 = 0.3;

/// Sorted generic English function words downweighted at query time when content terms
/// are present. Contains no corpus- or domain-specific terms.
pub const ENGLISH_FUNCTION_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could", "did",
    "do", "does", "doing", "for", "from", "had", "has", "have", "having", "how", "i", "if", "in",
    "into", "is", "it", "its", "may", "might", "must", "my", "no", "not", "of", "on", "or",
    "should", "so", "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "to", "was", "were", "what", "when", "where", "which", "who", "whom", "why", "will",
    "with", "would", "you", "your",
];

const NEGATION_WORDS: &[&str] = &["no", "not"];

/// Input passage for the standalone reference BM25 scorer.
#[derive(Clone, Debug)]
pub struct Bm25Document<'a> {
    pub tenant_id: &'a str,
    pub source_id: &'a str,
    pub relative_path: &'a str,
    pub range: Range<usize>,
    pub text: &'a str,
}

/// One scored match returned by [`ReferenceBm25::search`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bm25Hit {
    /// Index into the original slice passed to [`ReferenceBm25::new`].
    pub document_index: usize,
    pub score: f32,
}

struct IndexedEntry {
    tenant_id: String,
    source_id: String,
    relative_path: String,
    range: Range<usize>,
    doc_len: usize,
    term_freq: HashMap<String, usize>,
}

/// Small, exact Okapi BM25 scorer for checking term frequency, document frequency, and
/// length normalization against Tantivy on controlled corpora.
///
/// Corpus statistics (`doc_count`, `avg_doc_len`, and `doc_freq`) are shared across all
/// indexed entries to match Tantivy's shared index; tenant and source restrictions are
/// applied before selecting candidate matches.
pub struct ReferenceBm25 {
    entries: Vec<IndexedEntry>,
    doc_freq: HashMap<String, usize>,
    avg_doc_len: f32,
    k1: f32,
    b: f32,
}

impl ReferenceBm25 {
    /// Build an in-memory reference index using Okapi BM25 parameters `k1` and `b`.
    pub fn new(documents: &[Bm25Document<'_>], k1: f32, b: f32) -> Self {
        let mut entries = Vec::with_capacity(documents.len());
        let mut doc_freq: HashMap<String, usize> = HashMap::new();
        let mut total_tokens = 0usize;

        for document in documents {
            let tokens = tokenize_simple(document.text);
            let doc_len = tokens.len();
            total_tokens += doc_len;

            let mut term_freq: HashMap<String, usize> = HashMap::new();
            for token in tokens {
                *term_freq
                    .entry(token)
                    .or_insert(0) += 1;
            }

            // Count each distinct term once per document for IDF.
            for term in term_freq.keys() {
                *doc_freq
                    .entry(term.clone())
                    .or_insert(0) += 1;
            }

            entries.push(IndexedEntry {
                tenant_id: document
                    .tenant_id
                    .to_owned(),
                source_id: document
                    .source_id
                    .to_owned(),
                relative_path: document
                    .relative_path
                    .to_owned(),
                range: document
                    .range
                    .clone(),
                doc_len,
                term_freq,
            });
        }

        let avg_doc_len = if documents.is_empty() {
            0.0
        } else {
            total_tokens as f32 / documents.len() as f32
        };

        Self {
            entries,
            doc_freq,
            avg_doc_len,
            k1,
            b,
        }
    }

    /// Return the number of indexed documents containing `term` (exact lowercase token).
    pub fn doc_freq(&self, term: &str) -> usize {
        self.doc_freq
            .get(term)
            .copied()
            .unwrap_or(0)
    }

    /// Return the average document length in tokens across the shared index.
    pub fn avg_doc_len(&self) -> f32 {
        self.avg_doc_len
    }

    /// Return the BM25 inverse document frequency for `term`, matching Tantivy's `ln(1 + ...)`.
    pub fn idf(&self, term: &str) -> f32 {
        let doc_count = self
            .entries
            .len() as f32;
        let df = self.doc_freq(term) as f32;
        if df == 0.0 || doc_count == 0.0 {
            return 0.0;
        }

        let numerator = doc_count - df + 0.5;
        let denominator = df + 0.5;
        (1.0 + numerator / denominator).ln()
    }

    /// Score eligible documents matching any distinct query term and return up to `limit`
    /// hits ordered by descending score, then ascending source, path, and byte range.
    pub fn search(
        &self,
        query: &str,
        tenant_id: &str,
        sources: Option<&[&str]>,
        limit: usize,
    ) -> Vec<Bm25Hit> {
        self.search_with_function_word_weight(
            query,
            tenant_id,
            sources,
            limit,
            DEFAULT_FUNCTION_WORD_WEIGHT,
            false,
        )
    }

    /// Score eligible documents using an explicit query-time multiplier for generic English
    /// function words (`1.0` recovers unweighted Okapi BM25).
    pub fn search_with_function_word_weight(
        &self,
        query: &str,
        tenant_id: &str,
        sources: Option<&[&str]>,
        limit: usize,
        function_word_weight: f32,
        preserve_negations: bool,
    ) -> Vec<Bm25Hit> {
        if limit == 0
            || tenant_id
                .trim()
                .is_empty()
            || self
                .entries
                .is_empty()
            || self.avg_doc_len == 0.0
        {
            return Vec::new();
        }
        if matches!(sources, Some([])) {
            return Vec::new();
        }

        let distinct_terms: BTreeSet<String> = tokenize_simple(query)
            .into_iter()
            .collect();
        if distinct_terms.is_empty() {
            return Vec::new();
        }

        let weights = term_weights(
            query,
            &distinct_terms,
            function_word_weight,
            preserve_negations,
        );
        let mut idfs = Vec::with_capacity(distinct_terms.len());
        for (term, term_weight) in distinct_terms
            .into_iter()
            .zip(weights)
        {
            let idf = self.idf(&term);
            if idf > 0.0 && term_weight > 0.0 {
                idfs.push((term, idf * term_weight));
            }
        }
        if idfs.is_empty() {
            return Vec::new();
        }

        // Apply tenant and optional source filters before scoring or choosing top candidates.
        let mut hits = Vec::new();
        for (document_index, entry) in self
            .entries
            .iter()
            .enumerate()
        {
            if !is_eligible(entry, tenant_id, sources) {
                continue;
            }

            let score = self.score_entry(entry, &idfs);
            if score > 0.0 {
                hits.push(Bm25Hit {
                    document_index,
                    score,
                });
            }
        }

        hits.sort_by(|left, right| {
            let left_entry = &self.entries[left.document_index];
            let right_entry = &self.entries[right.document_index];
            compare_ranked_hits(
                (
                    left.score,
                    &left_entry.source_id,
                    &left_entry.relative_path,
                    left_entry
                        .range
                        .start,
                    left_entry
                        .range
                        .end,
                ),
                (
                    right.score,
                    &right_entry.source_id,
                    &right_entry.relative_path,
                    right_entry
                        .range
                        .start,
                    right_entry
                        .range
                        .end,
                ),
            )
        });
        hits.truncate(limit);
        hits
    }

    fn score_entry(&self, entry: &IndexedEntry, query_idfs: &[(String, f32)]) -> f32 {
        let norm_factor = 1.0 - self.b + self.b * (entry.doc_len as f32 / self.avg_doc_len);
        let mut score = 0.0f32;

        for (term, weighted_idf) in query_idfs {
            let Some(&tf) = entry
                .term_freq
                .get(term)
            else {
                continue;
            };
            let tf_f32 = tf as f32;
            let tf_component = (tf_f32 * (self.k1 + 1.0)) / (tf_f32 + self.k1 * norm_factor);
            score += weighted_idf * tf_component;
        }

        score
    }
}

fn is_eligible(entry: &IndexedEntry, tenant_id: &str, sources: Option<&[&str]>) -> bool {
    if entry.tenant_id != tenant_id {
        return false;
    }

    match sources {
        None => true,
        Some(allowed) => allowed.contains(
            &entry
                .source_id
                .as_str(),
        ),
    }
}

/// Return `true` when `term` (already lowercase) is in [`ENGLISH_FUNCTION_WORDS`].
pub fn is_function_word(term: &str) -> bool {
    ENGLISH_FUNCTION_WORDS
        .binary_search(&term)
        .is_ok()
}

/// Compute per-term query-time BM25 weight multipliers aligned with `terms`.
///
/// Pure function-word queries (such as `"i"`, `"where"`, or `"how_do_i"`) keep weight
/// `1.0` for every term so literal keyword lookups retain unmodified scores. Individual
/// tokens quoted inside backticks or double quotes (such as `` `i` ``) also keep `1.0`.
pub(super) fn term_weights(
    query: &str,
    terms: &BTreeSet<String>,
    function_word_weight: f32,
    preserve_negations: bool,
) -> Vec<f32> {
    if (function_word_weight - 1.0).abs() < f32::EPSILON {
        return vec![1.0; terms.len()];
    }

    let has_content_term = terms
        .iter()
        .any(|term| !is_function_word(term));
    if !has_content_term {
        return vec![1.0; terms.len()];
    }

    let quoted_literals = single_token_quoted_literals(query);
    terms
        .iter()
        .map(|term| {
            if !is_function_word(term) {
                return 1.0;
            }
            if preserve_negations && NEGATION_WORDS.contains(&term.as_str()) {
                return 1.0;
            }
            if quoted_literals.contains(term.as_str()) {
                return 1.0;
            }
            function_word_weight
        })
        .collect()
}

/// Collect exact single-token literals wrapped in backticks or double quotes so code
/// tokens like `` `i` `` or `"not"` are not downweighted as prose function words.
fn single_token_quoted_literals(query: &str) -> BTreeSet<String> {
    let mut literals = BTreeSet::new();
    for delimiter in ['`', '"'] {
        let mut inside = false;
        let mut start = 0usize;
        for (idx, ch) in query.char_indices() {
            if ch != delimiter {
                continue;
            }
            if inside {
                let inner = query[start..idx].trim();
                let tokens = tokenize_simple(inner);
                if tokens.len() == 1 {
                    literals.insert(tokens[0].clone());
                }
                inside = false;
            } else {
                start = idx + ch.len_utf8();
                inside = true;
            }
        }
    }
    literals
}

/// Simple lowercase tokenizer matching Tantivy's `SimpleTokenizer` + `LowerCaser` policy:
/// splits on non-alphanumeric characters, keeps numbers, and skips stemming/stop words.
pub fn tokenize_simple(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(str::to_lowercase)
        .collect()
}
