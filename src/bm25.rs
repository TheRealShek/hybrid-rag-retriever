use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

/// Default BM25 term-frequency saturation parameter (matches Tantivy's `BM25Weight`).
pub const DEFAULT_BM25_K1: f32 = 1.2;

/// Default BM25 document-length normalization parameter (matches Tantivy's `BM25Weight`).
pub const DEFAULT_BM25_B: f32 = 0.75;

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

        let mut idfs = Vec::with_capacity(distinct_terms.len());
        for term in distinct_terms {
            let weight = self.idf(&term);
            if weight > 0.0 {
                idfs.push((term, weight));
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

        for (term, idf) in query_idfs {
            let Some(&tf) = entry
                .term_freq
                .get(term)
            else {
                continue;
            };
            let tf_f32 = tf as f32;
            let tf_component = (tf_f32 * (self.k1 + 1.0)) / (tf_f32 + self.k1 * norm_factor);
            score += idf * tf_component;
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

/// Shared deterministic ranking order from `docs/SPEC.md`: descending score, then
/// ascending source ID, relative path, start byte, and end byte.
pub(crate) fn compare_ranked_hits(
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

/// Simple lowercase tokenizer matching Tantivy's `SimpleTokenizer` + `LowerCaser` policy:
/// splits on non-alphanumeric characters, keeps numbers, and skips stemming/stop words.
pub fn tokenize_simple(text: &str) -> Vec<String> {
    text.split(|ch: char| !ch.is_alphanumeric())
        .filter(|part| !part.is_empty())
        .map(str::to_lowercase)
        .collect()
}
