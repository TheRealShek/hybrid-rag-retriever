mod bm25;
mod decompose;

pub use bm25::{
    Bm25Document, Bm25Hit, DEFAULT_BM25_B, DEFAULT_BM25_K1, DEFAULT_FUNCTION_WORD_WEIGHT,
    ENGLISH_FUNCTION_WORDS, ReferenceBm25, is_function_word, tokenize_simple,
};
pub use decompose::{MAX_SUBQUERIES, MergedHitScore, split_multi_intent_query};

use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::TransactionBehavior;
use rustix::fs::{CWD, FlockOperation, RenameFlags, flock, renameat_with};
use tantivy::collector::{Collector, SegmentCollector};
use tantivy::query::{
    BooleanQuery, BoostQuery, ConstScoreQuery, EnableScoring, Occur, Query, Scorer, TermQuery,
};
use tantivy::schema::{
    BytesOptions, Field, IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing, TextOptions,
    Value,
};
use tantivy::tokenizer::{LowerCaser, SimpleTokenizer, TextAnalyzer};
use tantivy::{
    DocAddress, DocId, Index, IndexReader, IndexWriter, ReloadPolicy, Score, Searcher,
    SegmentReader, TantivyDocument, TantivyError, Term,
};

use super::compare_ranked_hits;
use crate::corpus::{self, ChunkLocation, CorpusReadError, corpus_fingerprint};
use crate::ingest::{
    DocumentFormat, assemble_index_text, hash_length_delimited, parse_document,
    strip_html_scaffolding_for_range,
};

/// Subdirectory inside `--data-dir` holding the Tantivy keyword index.
pub const KEYWORD_INDEX_DIR: &str = "keyword-index";

/// Registered Tantivy analyzer name matching `crate::tokenize_simple`.
pub const SIMPLE_LOWER_TOKENIZER: &str = "simple_lower";

const WRITER_HEAP_BYTES: usize = 50_000_000;
const FINGERPRINT_FILE: &str = "corpus.blake3";
const INDEX_FORMAT_PREFIX: &str = "3:";
const SEARCH_LABEL_WEIGHT: Score = 0.25;
/// Default BM25 boost applied to the separate `heading_context` field.
pub const DEFAULT_HEADING_CONTEXT_WEIGHT: Score = 0.75;
const LOCK_FILE: &str = "keyword-index.lock";

/// One chunk record to insert into a [`KeywordIndex`].
#[derive(Clone, Debug)]
pub struct KeywordDocument<'a> {
    pub tenant_id: &'a str,
    pub source_id: &'a str,
    pub relative_path: &'a str,
    pub revision: [u8; 32],
    pub chunk_index: u64,
    pub range: Range<usize>,
    pub heading_path_json: &'a str,
    pub token_count: usize,
    pub index_text: &'a str,
}

/// One scored match returned by [`KeywordIndex::search`].
#[derive(Clone, Debug, PartialEq)]
pub struct KeywordHit {
    pub tenant_id: String,
    pub source_id: String,
    pub relative_path: String,
    pub revision: [u8; 32],
    pub chunk_index: u64,
    pub start_byte: usize,
    pub end_byte: usize,
    pub heading_path_json: String,
    pub token_count: usize,
    pub score: f32,
}

impl KeywordHit {
    /// Return the shared corpus identity used to fetch this chunk's text.
    pub fn location(&self) -> ChunkLocation<&str> {
        ChunkLocation {
            tenant_id: &self.tenant_id,
            source_id: &self.source_id,
            relative_path: &self.relative_path,
            revision: self.revision,
            start_byte: self.start_byte,
            end_byte: self.end_byte,
        }
    }
}

/// Query-time BM25 weighting and multi-intent expansion options for [`KeywordIndex`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeywordSearchOptions {
    /// Multiplier applied to generic English function words when a query also contains
    /// at least one content term (`1.0` disables downweighting).
    pub function_word_weight: f32,
    /// When `true`, keep negation words (`no`, `not`) at weight `1.0`.
    pub preserve_negations: bool,
    /// Boost applied to matches in the separate `heading_context` field (`0.0` disables it).
    pub heading_weight: f32,
    /// When `true`, split clearly separable multi-intent queries and merge with
    /// xQuAD-inspired greedy selection anchored on the original query.
    pub multi_intent_split: bool,
    /// Weight in `[0.0, 1.0]` placed on marginal subquery coverage vs anchor relevance.
    pub xquad_lambda: f32,
    /// Soft-coverage discount factor in `[0.0, 1.0]` applied per selected hit.
    pub xquad_gamma: f32,
}

/// Default xQuAD balance between marginal subquery coverage and anchor relevance.
pub const DEFAULT_XQUAD_LAMBDA: f32 = 0.7;

/// Default soft-coverage discount factor used by xQuAD greedy selection.
pub const DEFAULT_XQUAD_GAMMA: f32 = 0.8;

impl KeywordSearchOptions {
    /// Unweighted single-query Tantivy BM25 (no function-word downweighting, no splitting).
    pub const fn baseline() -> Self {
        Self {
            function_word_weight: 1.0,
            preserve_negations: false,
            heading_weight: DEFAULT_HEADING_CONTEXT_WEIGHT,
            multi_intent_split: false,
            xquad_lambda: DEFAULT_XQUAD_LAMBDA,
            xquad_gamma: DEFAULT_XQUAD_GAMMA,
        }
    }

    /// Query-time function-word weighting without query splitting.
    pub const fn weighted(function_word_weight: f32, preserve_negations: bool) -> Self {
        Self {
            function_word_weight,
            preserve_negations,
            heading_weight: DEFAULT_HEADING_CONTEXT_WEIGHT,
            multi_intent_split: false,
            xquad_lambda: DEFAULT_XQUAD_LAMBDA,
            xquad_gamma: DEFAULT_XQUAD_GAMMA,
        }
    }

    /// Query-time function-word weighting plus automatic multi-intent split and xQuAD merge.
    pub const fn weighted_split(
        function_word_weight: f32,
        preserve_negations: bool,
        xquad_lambda: f32,
        xquad_gamma: f32,
    ) -> Self {
        Self {
            function_word_weight,
            preserve_negations,
            heading_weight: DEFAULT_HEADING_CONTEXT_WEIGHT,
            multi_intent_split: true,
            xquad_lambda,
            xquad_gamma,
        }
    }
}

impl Default for KeywordSearchOptions {
    fn default() -> Self {
        Self::weighted_split(1.0, false, DEFAULT_XQUAD_LAMBDA, DEFAULT_XQUAD_GAMMA)
    }
}

/// Exact Tantivy BM25 contribution for one analyzed query term against a hit.
#[derive(Clone, Debug, PartialEq)]
pub struct KeywordTermExplanation {
    pub term: String,
    /// Query-time BM25 weight multiplier applied to this term (`1.0` for content terms).
    pub weight: f32,
    /// Sum of `index_text_score`, `heading_context_score`, and `search_label_score`.
    pub contribution: f32,
    /// Exact BM25 contribution from the `index_text` body field (`0.0` if absent).
    pub index_text_score: f32,
    /// Exact boosted BM25 contribution from `heading_context` (`0.0` if absent or unused).
    pub heading_context_score: f32,
    /// Exact boosted BM25 contribution from `search_label` (`0.0` if absent or unused).
    pub search_label_score: f32,
}

/// Per-hit merge provenance when a query was split and merged with xQuAD.
#[derive(Clone, Debug, PartialEq)]
pub struct KeywordMergeHitExplanation {
    pub in_anchor: bool,
    pub details: MergedHitScore,
}

/// Exact Tantivy scorer breakdown for one [`KeywordHit`].
#[derive(Clone, Debug, PartialEq)]
pub struct KeywordHitExplanation {
    pub hit: KeywordHit,
    /// Matched terms from the anchor query ordered by descending contribution, then term.
    pub matched_terms: Vec<KeywordTermExplanation>,
    /// Analyzed anchor query terms absent from both `index_text` and `search_label`.
    pub absent_terms: Vec<String>,
    /// Present only when multi-intent splitting and xQuAD merge produced this hit list.
    pub merge: Option<KeywordMergeHitExplanation>,
}

/// Search results plus exact per-term BM25 explanations from [`KeywordIndex::search_with_explain`].
#[derive(Clone, Debug, PartialEq)]
pub struct KeywordSearchExplanation {
    /// Distinct lowercase terms produced by `simple_lower` on the anchor query, sorted.
    pub analyzed_terms: Vec<String>,
    /// Query-time weight multipliers aligned with `analyzed_terms`.
    pub term_weights: Vec<f32>,
    /// Function-word weight setting used for this search.
    pub function_word_weight: f32,
    /// `"bm25"` for single-query ranking or `"xquad_merged"` after multi-intent splitting.
    pub score_kind: &'static str,
    /// Derived subqueries executed alongside the anchor query (empty when not split).
    pub subqueries: Vec<String>,
    /// xQuAD lambda used when `score_kind == "xquad_merged"`.
    pub xquad_lambda: Option<f32>,
    /// xQuAD gamma used when `score_kind == "xquad_merged"`.
    pub xquad_gamma: Option<f32>,
    /// Boost applied to `heading_context` matches (`None` if the index schema lacks that field).
    pub heading_context_weight: Option<f32>,
    /// Boost applied to `search_label` matches (`None` if the index schema lacks that field).
    pub search_label_weight: Option<f32>,
    pub hits: Vec<KeywordHitExplanation>,
}

/// Original passage text and keyword-indexing context for one hit, loaded for `--explain`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeywordPassageContext {
    pub text: String,
    /// Heading/context prefix actually indexed into `index_text` (empty when disabled).
    pub heading_context: String,
    /// Fenced code language prepended into `index_text`, if present.
    pub code_language: Option<String>,
    /// Whether this chunk had a separate boosted `search_label` indexed.
    pub has_search_label: bool,
}

/// Errors produced when building, opening, or searching the Tantivy keyword index.
#[derive(Debug, thiserror::Error)]
pub enum KeywordError {
    #[error("{0}")]
    InvalidInput(String),
    #[error("keyword index I/O: {0}")]
    Filesystem(#[from] io::Error),
    #[error("SQLite: {0}")]
    Database(#[from] rusqlite::Error),
    #[error("Tantivy: {0}")]
    Index(#[from] TantivyError),
    #[error("keyword index not found at {0:?}")]
    MissingIndex(PathBuf),
    #[error("corrupt keyword record: {0}")]
    CorruptRecord(String),
    #[error("keyword index snapshot is stale because the corpus changed concurrently")]
    StaleSnapshot,
}

impl From<CorpusReadError> for KeywordError {
    fn from(error: CorpusReadError) -> Self {
        match error {
            CorpusReadError::Database(error) => Self::Database(error),
            CorpusReadError::CorruptRecord(message) => Self::CorruptRecord(message),
        }
    }
}

#[derive(Clone, Copy)]
struct KeywordSchema {
    tenant_id: Field,
    source_id: Field,
    relative_path: Field,
    revision: Field,
    chunk_index: Field,
    start_byte: Field,
    end_byte: Field,
    heading_path_json: Field,
    token_count: Field,
    index_text: Field,
    heading_context: Option<Field>,
    search_label: Option<Field>,
}

impl KeywordSchema {
    fn build() -> (Schema, Self) {
        let mut builder = Schema::builder();
        let tenant_id = builder.add_text_field("tenant_id", STRING | STORED);
        let source_id = builder.add_text_field("source_id", STRING | STORED);
        let relative_path =
            builder.add_text_field("relative_path", TextOptions::default().set_stored());
        let revision = builder.add_bytes_field("revision", BytesOptions::default().set_stored());
        let chunk_index = builder.add_u64_field("chunk_index", STORED);
        let start_byte = builder.add_u64_field("start_byte", STORED);
        let end_byte = builder.add_u64_field("end_byte", STORED);
        let heading_path_json =
            builder.add_text_field("heading_path_json", TextOptions::default().set_stored());
        let token_count = builder.add_u64_field("token_count", STORED);

        let text_indexing = TextFieldIndexing::default()
            .set_tokenizer(SIMPLE_LOWER_TOKENIZER)
            .set_index_option(IndexRecordOption::WithFreqs);
        let text_options = TextOptions::default().set_indexing_options(text_indexing);
        let index_text = builder.add_text_field("index_text", text_options.clone());
        let heading_context = builder.add_text_field("heading_context", text_options.clone());
        let search_label = builder.add_text_field("search_label", text_options);

        let fields = Self {
            tenant_id,
            source_id,
            relative_path,
            revision,
            chunk_index,
            start_byte,
            end_byte,
            heading_path_json,
            token_count,
            index_text,
            heading_context: Some(heading_context),
            search_label: Some(search_label),
        };
        (builder.build(), fields)
    }

    fn from_schema(schema: &Schema) -> Result<Self, KeywordError> {
        let field = |name| {
            schema
                .get_field(name)
                .map_err(|_| KeywordError::CorruptRecord(format!("missing field {name:?}")))
        };

        Ok(Self {
            tenant_id: field("tenant_id")?,
            source_id: field("source_id")?,
            relative_path: field("relative_path")?,
            revision: field("revision")?,
            chunk_index: field("chunk_index")?,
            start_byte: field("start_byte")?,
            end_byte: field("end_byte")?,
            heading_path_json: field("heading_path_json")?,
            token_count: field("token_count")?,
            index_text: field("index_text")?,
            heading_context: schema
                .get_field("heading_context")
                .ok(),
            search_label: schema
                .get_field("search_label")
                .ok(),
        })
    }

    fn to_document(
        self,
        entry: &KeywordDocument<'_>,
        heading_context: &str,
        search_label: &str,
    ) -> TantivyDocument {
        let mut document = TantivyDocument::default();
        document.add_text(self.tenant_id, entry.tenant_id);
        document.add_text(self.source_id, entry.source_id);
        document.add_text(self.relative_path, entry.relative_path);
        document.add_bytes(self.revision, &entry.revision);
        document.add_u64(self.chunk_index, entry.chunk_index);
        document.add_u64(
            self.start_byte,
            entry
                .range
                .start as u64,
        );
        document.add_u64(
            self.end_byte,
            entry
                .range
                .end as u64,
        );
        document.add_text(self.heading_path_json, entry.heading_path_json);
        document.add_u64(self.token_count, entry.token_count as u64);
        document.add_text(self.index_text, entry.index_text);
        if let Some(field) = self
            .heading_context
            .filter(|_| !heading_context.is_empty())
        {
            document.add_text(field, heading_context);
        }
        if let Some(field) = self
            .search_label
            .filter(|_| !search_label.is_empty())
        {
            document.add_text(field, search_label);
        }
        document
    }

    fn hit_from_document(
        self,
        document: &TantivyDocument,
        score: f32,
    ) -> Result<KeywordHit, KeywordError> {
        let get_text = |field, name| {
            document
                .get_first(field)
                .and_then(|value| value.as_str())
                .map(str::to_owned)
                .ok_or_else(|| KeywordError::CorruptRecord(format!("missing text field {name}")))
        };
        let get_u64 = |field, name| {
            document
                .get_first(field)
                .and_then(|value| value.as_u64())
                .ok_or_else(|| KeywordError::CorruptRecord(format!("missing u64 field {name}")))
        };
        let revision_bytes = document
            .get_first(self.revision)
            .and_then(|value| value.as_bytes())
            .ok_or_else(|| KeywordError::CorruptRecord("missing revision field".into()))?;
        let revision: [u8; 32] = revision_bytes
            .try_into()
            .map_err(|_| KeywordError::CorruptRecord("revision must be 32 bytes".into()))?;

        Ok(KeywordHit {
            tenant_id: get_text(self.tenant_id, "tenant_id")?,
            source_id: get_text(self.source_id, "source_id")?,
            relative_path: get_text(self.relative_path, "relative_path")?,
            revision,
            chunk_index: get_u64(self.chunk_index, "chunk_index")?,
            start_byte: get_u64(self.start_byte, "start_byte")? as usize,
            end_byte: get_u64(self.end_byte, "end_byte")? as usize,
            heading_path_json: get_text(self.heading_path_json, "heading_path_json")?,
            token_count: get_u64(self.token_count, "token_count")? as usize,
            score,
        })
    }
}

/// Tantivy-backed BM25 keyword index with mandatory tenant and optional source filters.
pub struct KeywordIndex {
    index: Index,
    reader: IndexReader,
    fields: KeywordSchema,
    snapshot_fingerprint: Option<String>,
}

type SearchOutcome = (
    BTreeSet<String>,
    Vec<f32>,
    Vec<(KeywordHit, DocAddress)>,
    Option<Searcher>,
);

impl KeywordIndex {
    /// Build an in-memory keyword index for tests and side-by-side comparison with
    /// [`crate::ReferenceBm25`].
    ///
    /// # Errors
    ///
    /// Returns an error if Tantivy fails to create, populate, or commit the index.
    pub fn new_in_memory(documents: &[KeywordDocument<'_>]) -> Result<Self, KeywordError> {
        let (schema, fields) = KeywordSchema::build();
        let index = Index::create_in_ram(schema);
        register_tokenizer(&index);

        let mut writer: IndexWriter = index.writer(WRITER_HEAP_BYTES)?;
        for entry in documents {
            writer.add_document(fields.to_document(entry, "", ""))?;
        }
        writer.commit()?;
        drop(writer);

        let reader = index.reader()?;
        Ok(Self {
            index,
            reader,
            fields,
            snapshot_fingerprint: None,
        })
    }

    /// Rebuild `.hrr/keyword-index` cleanly from a single consistent SQLite snapshot.
    /// Acquires an exclusive writer lock, refuses to replace an unrelated directory,
    /// validates the staged index before swapping, and exchanges directories atomically
    /// on Linux (`RENAME_EXCHANGE`).
    ///
    /// # Errors
    ///
    /// Returns an error if locking fails, SQLite cannot be read, any stored chunk range
    /// is invalid, an existing `keyword-index` is not a valid HRR index, or Tantivy fails
    /// to create, validate, or swap the index directory.
    pub fn build_from_sqlite(data_dir: &Path) -> Result<Self, KeywordError> {
        let (lock_file, _fingerprint) = build_and_publish_locked(data_dir)?;
        let built = Self::open_with_reload_policy(data_dir, ReloadPolicy::OnCommitWithDelay)?;
        drop(lock_file);
        Ok(built)
    }

    fn open_with_reload_policy(
        data_dir: &Path,
        policy: ReloadPolicy,
    ) -> Result<Self, KeywordError> {
        let index_dir = data_dir.join(KEYWORD_INDEX_DIR);
        if !index_dir.is_dir() {
            return Err(KeywordError::MissingIndex(index_dir));
        }

        let index = Index::open_in_dir(&index_dir)?;
        register_tokenizer(&index);
        let fields = KeywordSchema::from_schema(&index.schema())?;
        let reader = index
            .reader_builder()
            .reload_policy(policy)
            .try_into()?;
        Ok(Self {
            index,
            reader,
            fields,
            snapshot_fingerprint: None,
        })
    }

    /// Return `true` when `data_dir/keyword-index` exists and its stored fingerprint
    /// matches the current `corpus.sqlite3` document and chunk state.
    pub fn is_up_to_date(data_dir: &Path) -> Result<bool, KeywordError> {
        let Some(stored) = stored_fingerprint(data_dir) else {
            return Ok(false);
        };
        let connection = corpus::open_for_read(data_dir)?;
        Ok(stored == corpus_fingerprint(&connection)?)
    }

    /// Compute the total byte size of regular files inside `data_dir/keyword-index`.
    pub fn index_dir_bytes(data_dir: &Path) -> io::Result<u64> {
        let index_dir = data_dir.join(KEYWORD_INDEX_DIR);
        let mut total = 0u64;
        for entry in fs::read_dir(index_dir)? {
            let entry = entry?;
            let metadata = entry.metadata()?;
            if metadata.is_file() {
                total += metadata.len();
            }
        }
        Ok(total)
    }

    /// Open an existing keyword index under `data_dir/keyword-index`.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory is missing, cannot be opened, or lacks expected fields.
    pub fn open(data_dir: &Path) -> Result<Self, KeywordError> {
        Self::open_with_reload_policy(data_dir, ReloadPolicy::OnCommitWithDelay)
    }

    /// Return the total number of indexed chunk documents across all tenants.
    pub fn doc_count(&self) -> u64 {
        self.reader
            .searcher()
            .num_docs()
    }

    /// Open a pinned (`ReloadPolicy::Manual`) snapshot when `data_dir/keyword-index`
    /// matches the current `corpus.sqlite3` fingerprint, or `Ok(None)` if missing or stale.
    ///
    /// # Errors
    ///
    /// Returns an error if locking fails, SQLite cannot be read, or the index is corrupt.
    pub fn open_current_snapshot(data_dir: &Path) -> Result<Option<Self>, KeywordError> {
        let Some(snapshot) = open_snapshot(data_dir)? else {
            return Ok(None);
        };
        let connection = corpus::open_for_read(data_dir)?;
        if snapshot.fingerprint != corpus_fingerprint(&connection)? {
            return Ok(None);
        }
        Ok(Some(snapshot.index))
    }

    /// Rebuild `data_dir/keyword-index` and return a pinned (`ReloadPolicy::Manual`)
    /// snapshot opened before releasing the exclusive publication lock.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::build_from_sqlite`].
    pub fn build_snapshot(data_dir: &Path) -> Result<Self, KeywordError> {
        Ok(build_and_open_snapshot(data_dir)?.index)
    }

    /// Fetch the original UTF-8 passage text for each hit from `corpus.sqlite3` in a
    /// single read-only connection.
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite cannot be opened/queried, any document revision is
    /// missing, or a hit's byte range is invalid UTF-8 or out of bounds.
    pub fn load_passages(
        data_dir: &Path,
        hits: &[KeywordHit],
    ) -> Result<Vec<String>, KeywordError> {
        Ok(corpus::load_chunk_texts(
            data_dir,
            hits.iter()
                .map(KeywordHit::location),
        )?)
    }

    /// Fetch original passage text plus keyword-indexing context for each hit in a
    /// single read-only SQLite transaction, validating that SQLite still matches this
    /// pinned snapshot's fingerprint. Returns `(keyword_context_enabled, details)`.
    ///
    /// # Errors
    ///
    /// Returns [`KeywordError::InvalidInput`] if `self` was not opened as a pinned
    /// snapshot, [`KeywordError::StaleSnapshot`] if the corpus changed concurrently,
    /// or propagates SQLite/corrupt-record errors.
    pub fn load_explain_context(
        &self,
        data_dir: &Path,
        hits: &[&KeywordHit],
    ) -> Result<(bool, Vec<KeywordPassageContext>), KeywordError> {
        let expected_fingerprint = self
            .snapshot_fingerprint
            .as_deref()
            .ok_or_else(|| {
                KeywordError::InvalidInput(
                    "explain context requires a pinned snapshot; use open_current_snapshot or build_snapshot"
                        .into(),
                )
            })?;
        let mut connection = corpus::open_for_read(data_dir)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Deferred)?;
        if corpus_fingerprint(&transaction)? != expected_fingerprint {
            return Err(KeywordError::StaleSnapshot);
        }

        let keyword_context = corpus::keyword_context_enabled(&transaction)?;
        if hits.is_empty() {
            return Ok((keyword_context, Vec::new()));
        }

        let details = corpus::load_chunk_details_from(
            &transaction,
            hits.iter()
                .map(|hit| hit.location()),
        )?;
        let contexts = details
            .into_iter()
            .map(|detail| {
                let (heading_context, search_label) = split_keyword_context(
                    keyword_context,
                    &detail.context_prefix,
                    detail
                        .code_language
                        .as_deref(),
                    &detail.text,
                    detail
                        .document_config_hash
                        .as_deref(),
                    &detail.keyword_input_hash,
                );
                KeywordPassageContext {
                    text: detail.text,
                    heading_context,
                    code_language: detail.code_language,
                    has_search_label: !search_label.is_empty(),
                }
            })
            .collect();
        Ok((keyword_context, contexts))
    }

    /// Search eligible chunks matching any distinct literal query term within one tenant
    /// and optional source subset using [`KeywordSearchOptions::default`].
    ///
    /// # Errors
    ///
    /// Returns [`KeywordError::InvalidInput`] for blank queries, blank tenant IDs, empty
    /// explicit source lists, or `limit == 0`, and propagates Tantivy errors.
    pub fn search(
        &self,
        query: &str,
        tenant_id: &str,
        sources: Option<&[&str]>,
        limit: usize,
    ) -> Result<Vec<KeywordHit>, KeywordError> {
        self.search_with_options(
            query,
            tenant_id,
            sources,
            limit,
            &KeywordSearchOptions::default(),
        )
    }

    /// Search eligible chunks with explicit query-time BM25 weighting and optional
    /// multi-intent splitting/merging.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::search`].
    pub fn search_with_options(
        &self,
        query: &str,
        tenant_id: &str,
        sources: Option<&[&str]>,
        limit: usize,
        options: &KeywordSearchOptions,
    ) -> Result<Vec<KeywordHit>, KeywordError> {
        validate_options(options)?;
        let subqueries = if options.multi_intent_split {
            decompose::split_multi_intent_query(query)
        } else {
            Vec::new()
        };

        if subqueries.is_empty() {
            let (_terms, _weights, ranked, _searcher) =
                self.execute_search(query, tenant_id, sources, limit, options)?;
            return Ok(ranked
                .into_iter()
                .map(|(hit, _address)| hit)
                .collect());
        }

        let pool_limit = limit.max(super::DEFAULT_CANDIDATE_LIMIT);
        let (_terms, _weights, anchor_ranked, _searcher) =
            self.execute_search(query, tenant_id, sources, pool_limit, options)?;
        let anchor_hits: Vec<KeywordHit> = anchor_ranked
            .into_iter()
            .map(|(hit, _address)| hit)
            .collect();

        let mut subquery_hits = Vec::with_capacity(subqueries.len());
        for subquery in &subqueries {
            let (_t, _w, ranked, _s) =
                self.execute_search(subquery, tenant_id, sources, pool_limit, options)?;
            subquery_hits.push(
                ranked
                    .into_iter()
                    .map(|(hit, _address)| hit)
                    .collect(),
            );
        }

        Ok(decompose::select_xquad(
            &anchor_hits,
            &subquery_hits,
            limit,
            options.xquad_lambda,
            options.xquad_gamma,
        )
        .into_iter()
        .map(|(hit, _merge)| hit)
        .collect())
    }

    /// Search eligible chunks and attach exact per-term BM25 contributions from Tantivy's
    /// real scorer using [`KeywordSearchOptions::default`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::search`].
    pub fn search_with_explain(
        &self,
        query: &str,
        tenant_id: &str,
        sources: Option<&[&str]>,
        limit: usize,
    ) -> Result<KeywordSearchExplanation, KeywordError> {
        self.search_with_options_and_explain(
            query,
            tenant_id,
            sources,
            limit,
            &KeywordSearchOptions::default(),
        )
    }

    /// Search eligible chunks with explicit options and attach exact per-term BM25
    /// explanations (plus transparent merge scoring details when split/merge runs).
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::search`].
    pub fn search_with_options_and_explain(
        &self,
        query: &str,
        tenant_id: &str,
        sources: Option<&[&str]>,
        limit: usize,
        options: &KeywordSearchOptions,
    ) -> Result<KeywordSearchExplanation, KeywordError> {
        validate_options(options)?;
        let subqueries = if options.multi_intent_split {
            decompose::split_multi_intent_query(query)
        } else {
            Vec::new()
        };

        if subqueries.is_empty() {
            return self.explain_single_query(query, tenant_id, sources, limit, options);
        }

        let pool_limit = limit.max(super::DEFAULT_CANDIDATE_LIMIT);
        let anchor_explain =
            self.explain_single_query(query, tenant_id, sources, pool_limit, options)?;
        let anchor_hits: Vec<KeywordHit> = anchor_explain
            .hits
            .iter()
            .map(|entry| {
                entry
                    .hit
                    .clone()
            })
            .collect();

        let mut subquery_hits = Vec::with_capacity(subqueries.len());
        for subquery in &subqueries {
            let (_t, _w, ranked, _s) =
                self.execute_search(subquery, tenant_id, sources, pool_limit, options)?;
            subquery_hits.push(
                ranked
                    .into_iter()
                    .map(|(hit, _address)| hit)
                    .collect(),
            );
        }

        let merged = decompose::select_xquad(
            &anchor_hits,
            &subquery_hits,
            limit,
            options.xquad_lambda,
            options.xquad_gamma,
        );

        let anchor_map: std::collections::HashMap<_, _> = anchor_explain
            .hits
            .into_iter()
            .map(|entry| {
                let key = (
                    entry
                        .hit
                        .source_id
                        .clone(),
                    entry
                        .hit
                        .relative_path
                        .clone(),
                    entry
                        .hit
                        .revision,
                    entry
                        .hit
                        .start_byte,
                    entry
                        .hit
                        .end_byte,
                );
                (key, entry)
            })
            .collect();

        let explained_hits = merged
            .into_iter()
            .map(|(hit, details)| {
                let key = (
                    hit.source_id
                        .clone(),
                    hit.relative_path
                        .clone(),
                    hit.revision,
                    hit.start_byte,
                    hit.end_byte,
                );
                let (matched_terms, absent_terms, in_anchor) = match anchor_map.get(&key) {
                    Some(anchor_entry) => (
                        anchor_entry
                            .matched_terms
                            .clone(),
                        anchor_entry
                            .absent_terms
                            .clone(),
                        true,
                    ),
                    None => (
                        Vec::new(),
                        anchor_explain
                            .analyzed_terms
                            .clone(),
                        false,
                    ),
                };
                KeywordHitExplanation {
                    hit,
                    matched_terms,
                    absent_terms,
                    merge: Some(KeywordMergeHitExplanation { in_anchor, details }),
                }
            })
            .collect();

        Ok(KeywordSearchExplanation {
            analyzed_terms: anchor_explain.analyzed_terms,
            term_weights: anchor_explain.term_weights,
            function_word_weight: options.function_word_weight,
            score_kind: "xquad_merged",
            subqueries,
            xquad_lambda: Some(options.xquad_lambda),
            xquad_gamma: Some(options.xquad_gamma),
            heading_context_weight: anchor_explain.heading_context_weight,
            search_label_weight: anchor_explain.search_label_weight,
            hits: explained_hits,
        })
    }

    fn explain_single_query(
        &self,
        query: &str,
        tenant_id: &str,
        sources: Option<&[&str]>,
        limit: usize,
        options: &KeywordSearchOptions,
    ) -> Result<KeywordSearchExplanation, KeywordError> {
        let (terms, term_weights, ranked, searcher) =
            self.execute_search(query, tenant_id, sources, limit, options)?;
        let heading_context_weight = self
            .fields
            .heading_context
            .filter(|_| options.heading_weight > 0.0)
            .map(|_| options.heading_weight);
        let search_label_weight = self
            .fields
            .search_label
            .map(|_| SEARCH_LABEL_WEIGHT);
        let analyzed_terms: Vec<String> = terms
            .iter()
            .cloned()
            .collect();

        let (false, Some(searcher)) = (ranked.is_empty(), searcher) else {
            return Ok(KeywordSearchExplanation {
                analyzed_terms,
                term_weights,
                function_word_weight: options.function_word_weight,
                score_kind: "bm25",
                subqueries: Vec::new(),
                xquad_lambda: None,
                xquad_gamma: None,
                heading_context_weight,
                search_label_weight,
                hits: Vec::new(),
            });
        };

        let scoring = EnableScoring::enabled_from_searcher(&searcher);
        let mut body_weights = Vec::with_capacity(terms.len());
        let mut heading_weights = Vec::with_capacity(terms.len());
        let mut label_weights = Vec::with_capacity(terms.len());
        for (term_text, &weight) in terms
            .iter()
            .zip(&term_weights)
        {
            let body_term = Term::from_field_text(
                self.fields
                    .index_text,
                term_text,
            );
            let body_weight = if weight > 0.0 && searcher.doc_freq(&body_term)? > 0 {
                let query = boosted_term_query(body_term, weight);
                Some(query.weight(scoring)?)
            } else {
                None
            };
            let heading_weight = match self
                .fields
                .heading_context
            {
                Some(field) if weight > 0.0 && options.heading_weight > 0.0 => {
                    let heading_term = Term::from_field_text(field, term_text);
                    if searcher.doc_freq(&heading_term)? > 0 {
                        Some(
                            boosted_term_query(heading_term, options.heading_weight * weight)
                                .weight(scoring)?,
                        )
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let label_weight = match self
                .fields
                .search_label
            {
                Some(field) if weight > 0.0 => {
                    let label_term = Term::from_field_text(field, term_text);
                    if searcher.doc_freq(&label_term)? > 0 {
                        Some(
                            boosted_term_query(label_term, SEARCH_LABEL_WEIGHT * weight)
                                .weight(scoring)?,
                        )
                    } else {
                        None
                    }
                }
                _ => None,
            };
            body_weights.push(body_weight);
            heading_weights.push(heading_weight);
            label_weights.push(label_weight);
        }

        let mut explained_hits = Vec::with_capacity(ranked.len());
        for (hit, address) in ranked {
            let segment_reader = searcher.segment_reader(address.segment_ord);
            let mut matched_terms = Vec::new();
            let mut absent_terms = Vec::new();

            for (index, term_text) in analyzed_terms
                .iter()
                .enumerate()
            {
                let mut matched = false;
                let mut index_text_score = 0.0f32;
                let mut heading_context_score = 0.0f32;
                let mut search_label_score = 0.0f32;

                if let Some(weight) = &body_weights[index] {
                    let mut scorer = weight.scorer(segment_reader, 1.0)?;
                    if let Some(score) = score_doc(&mut *scorer, address.doc_id) {
                        index_text_score = score;
                        matched = true;
                    }
                }
                if let Some(weight) = &heading_weights[index] {
                    let mut scorer = weight.scorer(segment_reader, 1.0)?;
                    if let Some(score) = score_doc(&mut *scorer, address.doc_id) {
                        heading_context_score = score;
                        matched = true;
                    }
                }
                if let Some(weight) = &label_weights[index] {
                    let mut scorer = weight.scorer(segment_reader, 1.0)?;
                    if let Some(score) = score_doc(&mut *scorer, address.doc_id) {
                        search_label_score = score;
                        matched = true;
                    }
                }

                if matched {
                    matched_terms.push(KeywordTermExplanation {
                        term: term_text.clone(),
                        weight: term_weights[index],
                        contribution: index_text_score + heading_context_score + search_label_score,
                        index_text_score,
                        heading_context_score,
                        search_label_score,
                    });
                } else {
                    absent_terms.push(term_text.clone());
                }
            }

            matched_terms.sort_by(|left, right| {
                right
                    .contribution
                    .total_cmp(&left.contribution)
                    .then_with(|| {
                        left.term
                            .cmp(&right.term)
                    })
            });

            explained_hits.push(KeywordHitExplanation {
                hit,
                matched_terms,
                absent_terms,
                merge: None,
            });
        }

        Ok(KeywordSearchExplanation {
            analyzed_terms,
            term_weights,
            function_word_weight: options.function_word_weight,
            score_kind: "bm25",
            subqueries: Vec::new(),
            xquad_lambda: None,
            xquad_gamma: None,
            heading_context_weight,
            search_label_weight,
            hits: explained_hits,
        })
    }

    fn execute_search(
        &self,
        query: &str,
        tenant_id: &str,
        sources: Option<&[&str]>,
        limit: usize,
        options: &KeywordSearchOptions,
    ) -> Result<SearchOutcome, KeywordError> {
        if query
            .trim()
            .is_empty()
        {
            return Err(KeywordError::InvalidInput("query must not be blank".into()));
        }
        if tenant_id
            .trim()
            .is_empty()
        {
            return Err(KeywordError::InvalidInput(
                "tenant_id must not be blank".into(),
            ));
        }
        if matches!(sources, Some([])) {
            return Err(KeywordError::InvalidInput(
                "sources filter must not be empty when specified".into(),
            ));
        }
        if limit == 0 {
            return Err(KeywordError::InvalidInput(
                "limit must be at least 1".into(),
            ));
        }

        let terms = self.analyze_distinct_terms(query)?;
        if terms.is_empty() {
            return Ok((terms, Vec::new(), Vec::new(), None));
        }

        let weights = bm25::term_weights(
            query,
            &terms,
            options.function_word_weight,
            options.preserve_negations,
        );

        // Nest text SHOULD clauses inside a required MUST sub-query so scope filters
        // never turn term matching optional.
        let field_query = |field| {
            BooleanQuery::new(
                terms
                    .iter()
                    .zip(&weights)
                    .filter(|(_term_text, weight)| **weight > 0.0)
                    .map(|(term_text, &weight)| {
                        let term = Term::from_field_text(field, term_text);
                        (Occur::Should, boosted_term_query(term, weight))
                    })
                    .collect(),
            )
        };

        let body_query = field_query(
            self.fields
                .index_text,
        );
        let mut text_clauses: Vec<(Occur, Box<dyn Query>)> =
            vec![(Occur::Should, Box::new(body_query))];
        if let Some(field) = self
            .fields
            .heading_context
            .filter(|_| options.heading_weight > 0.0)
        {
            text_clauses.push((
                Occur::Should,
                Box::new(BoostQuery::new(
                    Box::new(field_query(field)),
                    options.heading_weight,
                )),
            ));
        }
        if let Some(field) = self
            .fields
            .search_label
        {
            text_clauses.push((
                Occur::Should,
                Box::new(BoostQuery::new(
                    Box::new(field_query(field)),
                    SEARCH_LABEL_WEIGHT,
                )),
            ));
        }
        let text_query = BooleanQuery::new(text_clauses);

        let tenant_term = Term::from_field_text(
            self.fields
                .tenant_id,
            tenant_id,
        );
        let tenant_filter = ConstScoreQuery::new(
            Box::new(TermQuery::new(tenant_term, IndexRecordOption::Basic)),
            0.0,
        );

        let mut must_clauses: Vec<(Occur, Box<dyn Query>)> = vec![
            (Occur::Must, Box::new(text_query)),
            (Occur::Must, Box::new(tenant_filter)),
        ];

        if let Some(allowed_sources) = sources {
            let source_clauses: Vec<(Occur, Box<dyn Query>)> = allowed_sources
                .iter()
                .map(|source_id| {
                    let term = Term::from_field_text(
                        self.fields
                            .source_id,
                        source_id,
                    );
                    (
                        Occur::Should,
                        Box::new(TermQuery::new(term, IndexRecordOption::Basic)) as Box<dyn Query>,
                    )
                })
                .collect();
            let source_filter =
                ConstScoreQuery::new(Box::new(BooleanQuery::new(source_clauses)), 0.0);
            must_clauses.push((Occur::Must, Box::new(source_filter)));
        }

        let combined = BooleanQuery::new(must_clauses);
        let searcher = self
            .reader
            .searcher();
        let mut raw_hits = searcher.search(&combined, &AllMatchesCollector)?;
        if raw_hits.is_empty() {
            return Ok((terms, weights, Vec::new(), Some(searcher)));
        }

        raw_hits.sort_by(|left, right| {
            right
                .0
                .total_cmp(&left.0)
        });

        // Decode stored fields only for hits at or above the cutoff score so ties at
        // rank `limit` are broken deterministically without decoding the whole tail.
        let cutoff_score = if raw_hits.len() >= limit {
            raw_hits[limit - 1].0
        } else {
            raw_hits
                .last()
                .map_or(0.0, |entry| entry.0)
        };

        let mut hits = Vec::new();
        for (score, address) in raw_hits {
            if score < cutoff_score {
                break;
            }
            let document: TantivyDocument = searcher.doc(address)?;
            hits.push((
                self.fields
                    .hit_from_document(&document, score)?,
                address,
            ));
        }

        hits.sort_by(|(left, _), (right, _)| {
            compare_ranked_hits(
                (
                    left.score,
                    &left.source_id,
                    &left.relative_path,
                    left.start_byte,
                    left.end_byte,
                ),
                (
                    right.score,
                    &right.source_id,
                    &right.relative_path,
                    right.start_byte,
                    right.end_byte,
                ),
            )
        });
        hits.truncate(limit);
        Ok((terms, weights, hits, Some(searcher)))
    }

    fn analyze_distinct_terms(&self, query: &str) -> Result<BTreeSet<String>, KeywordError> {
        let mut analyzer = self
            .index
            .tokenizers()
            .get(SIMPLE_LOWER_TOKENIZER)
            .ok_or_else(|| KeywordError::CorruptRecord("missing simple_lower tokenizer".into()))?;
        let mut stream = analyzer.token_stream(query);
        let mut terms = BTreeSet::new();
        while stream.advance() {
            terms.insert(
                stream
                    .token()
                    .text
                    .clone(),
            );
        }

        Ok(terms)
    }
}

/// Opened keyword index paired with the fingerprint and byte size observed while holding
/// the publication lock (shared in [`open_snapshot`], exclusive in
/// [`build_and_open_snapshot`]).
pub(crate) struct IndexSnapshot {
    pub(crate) index: KeywordIndex,
    pub(crate) fingerprint: String,
    pub(crate) dir_bytes: u64,
}

/// Rebuild the index and open a pinned (`ReloadPolicy::Manual`) snapshot before
/// releasing the exclusive publication lock.
pub(crate) fn build_and_open_snapshot(data_dir: &Path) -> Result<IndexSnapshot, KeywordError> {
    let (lock_file, fingerprint) = build_and_publish_locked(data_dir)?;
    let mut index = KeywordIndex::open_with_reload_policy(data_dir, ReloadPolicy::Manual)?;
    index.snapshot_fingerprint = Some(fingerprint.clone());
    let dir_bytes = KeywordIndex::index_dir_bytes(data_dir)?;
    drop(lock_file);
    Ok(IndexSnapshot {
        index,
        fingerprint,
        dir_bytes,
    })
}

/// Build, validate, and publish the keyword index under an exclusive lock.
/// The returned `File` holds the exclusive publication lock until dropped.
fn build_and_publish_locked(data_dir: &Path) -> Result<(fs::File, String), KeywordError> {
    // Serialize concurrent rebuilds so an older builder can never overwrite a newer one.
    let lock_file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(data_dir.join(LOCK_FILE))?;
    flock(&lock_file, FlockOperation::LockExclusive).map_err(io::Error::from)?;

    let final_dir = data_dir.join(KEYWORD_INDEX_DIR);
    if final_dir.exists() {
        verify_hrr_index_dir(&final_dir)?;
    }

    let mut connection = corpus::open_for_read(data_dir)?;
    // Pin one read snapshot so the fingerprint and indexed chunks always agree.
    let transaction = connection.transaction_with_behavior(TransactionBehavior::Deferred)?;
    let fingerprint = corpus_fingerprint(&transaction)?;

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let staging_dir = data_dir.join(format!(
        "keyword-index.staging.{}.{nonce}",
        std::process::id()
    ));
    fs::create_dir(&staging_dir)?;

    let build_result = (|| -> Result<(), KeywordError> {
        let (schema, fields) = KeywordSchema::build();
        let index = Index::create_in_dir(&staging_dir, schema)?;
        register_tokenizer(&index);

        let keyword_context = corpus::keyword_context_enabled(&transaction)?;
        let mut writer: IndexWriter = index.writer(WRITER_HEAP_BYTES)?;
        struct CachedScaffolding {
            tenant_id: String,
            source_id: String,
            relative_path: String,
            revision: [u8; 32],
            spans: Vec<Range<usize>>,
        }

        let mut cached_scaffolding: Option<CachedScaffolding> = None;
        corpus::visit_chunks(&transaction, |chunk| -> Result<(), KeywordError> {
            let location = chunk.location;
            let raw_body = chunk.text;
            let stripped_owned;
            let effective_body = if is_markdown_path(location.relative_path)
                && should_strip_scaffolding(
                    keyword_context,
                    &chunk.context_prefix,
                    chunk
                        .code_language
                        .as_deref(),
                    raw_body,
                    chunk
                        .document_config_hash
                        .as_deref(),
                    &chunk.keyword_input_hash,
                ) {
                let cache_hit = cached_scaffolding
                    .as_ref()
                    .is_some_and(|cached| {
                        cached.tenant_id == location.tenant_id
                            && cached.source_id == location.source_id
                            && cached.relative_path == location.relative_path
                            && cached.revision == location.revision
                    });
                let original_bytes: Vec<u8> = transaction.query_row(
                    "SELECT original FROM documents
                     WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3 AND revision = ?4",
                    rusqlite::params![
                        location.tenant_id,
                        location.source_id,
                        location.relative_path,
                        location.revision.as_slice()
                    ],
                    |row| row.get(0),
                )?;
                if !cache_hit {
                    let spans = std::str::from_utf8(&original_bytes)
                        .ok()
                        .map(|doc_text| {
                            let filename = Path::new(location.relative_path)
                                .file_name()
                                .and_then(std::ffi::OsStr::to_str)
                                .unwrap_or(location.relative_path);
                            parse_document(doc_text, filename, DocumentFormat::Markdown)
                                .html_scaffolding_spans
                        })
                        .unwrap_or_default();
                    cached_scaffolding = Some(CachedScaffolding {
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
                        spans,
                    });
                }
                let spans = cached_scaffolding
                    .as_ref()
                    .map_or(&[][..], |cached| {
                        cached
                            .spans
                            .as_slice()
                    });
                if spans.is_empty() {
                    raw_body
                } else if let Ok(doc_text) = std::str::from_utf8(&original_bytes) {
                    stripped_owned = strip_html_scaffolding_for_range(
                        doc_text,
                        &(location.start_byte..location.end_byte),
                        spans,
                    )
                    .into_owned();
                    stripped_owned.as_str()
                } else {
                    raw_body
                }
            } else {
                raw_body
            };

            let (headings, search_label) = split_keyword_context(
                keyword_context,
                &chunk.context_prefix,
                chunk
                    .code_language
                    .as_deref(),
                effective_body,
                chunk
                    .document_config_hash
                    .as_deref(),
                &chunk.keyword_input_hash,
            );
            let index_text = assemble_index_text(
                "",
                chunk
                    .code_language
                    .as_deref(),
                effective_body,
            );
            writer.add_document(fields.to_document(
                &KeywordDocument {
                    tenant_id: location.tenant_id,
                    source_id: location.source_id,
                    relative_path: location.relative_path,
                    revision: location.revision,
                    chunk_index: chunk.chunk_index,
                    range: location.start_byte..location.end_byte,
                    heading_path_json: &chunk.heading_path_json,
                    token_count: chunk.token_count,
                    index_text: &index_text,
                },
                &headings,
                search_label,
            ))?;
            Ok(())
        })?;
        writer.commit()?;
        drop(writer);
        drop(index);
        fs::write(
            staging_dir.join(FINGERPRINT_FILE),
            format!("{INDEX_FORMAT_PREFIX}{fingerprint}"),
        )?;
        verify_hrr_index_dir(&staging_dir)?;
        Ok(())
    })();
    drop(transaction);

    if let Err(error) = build_result {
        let _ = fs::remove_dir_all(&staging_dir);
        return Err(error);
    }

    // Atomically exchange staging and live directories so readers never observe a gap;
    // after exchange, `staging_dir` holds the retired HRR index and is removed.
    if final_dir.exists() {
        renameat_with(CWD, &staging_dir, CWD, &final_dir, RenameFlags::EXCHANGE).map_err(
            |error| {
                let _ = fs::remove_dir_all(&staging_dir);
                io::Error::from(error)
            },
        )?;
        let _ = fs::remove_dir_all(&staging_dir);
    } else {
        fs::rename(&staging_dir, &final_dir).inspect_err(|_| {
            let _ = fs::remove_dir_all(&staging_dir);
        })?;
    }

    Ok((lock_file, fingerprint))
}

/// Read the active keyword index, its stored fingerprint, and its directory size under a
/// shared publication lock so concurrent `RENAME_EXCHANGE` swaps cannot cause ABA
/// mismatches between those three values. Uses `ReloadPolicy::Manual` so the returned
/// reader stays pinned to the captured generation.
pub(crate) fn open_snapshot(data_dir: &Path) -> Result<Option<IndexSnapshot>, KeywordError> {
    let lock_path = data_dir.join(LOCK_FILE);
    let lock_file = match fs::OpenOptions::new()
        .read(true)
        .open(&lock_path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            if !data_dir
                .join(KEYWORD_INDEX_DIR)
                .is_dir()
            {
                return Ok(None);
            }
            fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&lock_path)?
        }
        Err(error) => return Err(error.into()),
    };
    flock(&lock_file, FlockOperation::LockShared).map_err(io::Error::from)?;

    let Some(fingerprint) = stored_fingerprint(data_dir) else {
        return Ok(None);
    };
    let mut index = match KeywordIndex::open_with_reload_policy(data_dir, ReloadPolicy::Manual) {
        Ok(index) => index,
        Err(KeywordError::MissingIndex(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    index.snapshot_fingerprint = Some(fingerprint.clone());
    let dir_bytes = KeywordIndex::index_dir_bytes(data_dir)?;

    drop(lock_file);
    Ok(Some(IndexSnapshot {
        index,
        fingerprint,
        dir_bytes,
    }))
}

/// Read and trim the fingerprint stored alongside `data_dir/keyword-index`, if present.
fn stored_fingerprint(data_dir: &Path) -> Option<String> {
    let fingerprint_path = data_dir
        .join(KEYWORD_INDEX_DIR)
        .join(FINGERPRINT_FILE);
    fs::read_to_string(fingerprint_path)
        .ok()
        .and_then(|text| {
            text.trim()
                .strip_prefix(INDEX_FORMAT_PREFIX)
                .map(str::to_owned)
        })
}

fn verify_hrr_index_dir(dir: &Path) -> Result<(), KeywordError> {
    if !dir.is_dir()
        || !dir
            .join("meta.json")
            .is_file()
        || !dir
            .join(FINGERPRINT_FILE)
            .is_file()
    {
        return Err(KeywordError::CorruptRecord(format!(
            "refusing to replace unrecognized directory {dir:?}"
        )));
    }
    let index = Index::open_in_dir(dir)?;
    let _ = KeywordSchema::from_schema(&index.schema())?;
    Ok(())
}

fn register_tokenizer(index: &Index) {
    let analyzer = TextAnalyzer::builder(SimpleTokenizer::default())
        .filter(LowerCaser)
        .build();
    index
        .tokenizers()
        .register(SIMPLE_LOWER_TOKENIZER, analyzer);
}

fn validate_options(options: &KeywordSearchOptions) -> Result<(), KeywordError> {
    if !options
        .function_word_weight
        .is_finite()
        || !(0.0..=1.0).contains(&options.function_word_weight)
    {
        return Err(KeywordError::InvalidInput(
            "function_word_weight must be a finite number in 0.0..=1.0".into(),
        ));
    }
    if !options
        .heading_weight
        .is_finite()
        || options.heading_weight < 0.0
    {
        return Err(KeywordError::InvalidInput(
            "heading_weight must be a finite nonnegative number".into(),
        ));
    }
    if !options
        .xquad_lambda
        .is_finite()
        || !(0.0..=1.0).contains(&options.xquad_lambda)
    {
        return Err(KeywordError::InvalidInput(
            "xquad_lambda must be a finite number in 0.0..=1.0".into(),
        ));
    }
    if !options
        .xquad_gamma
        .is_finite()
        || !(0.0..=1.0).contains(&options.xquad_gamma)
    {
        return Err(KeywordError::InvalidInput(
            "xquad_gamma must be a finite number in 0.0..=1.0".into(),
        ));
    }
    Ok(())
}

fn boosted_term_query(term: Term, weight: f32) -> Box<dyn Query> {
    let query = TermQuery::new(term, IndexRecordOption::WithFreqs);
    if (weight - 1.0).abs() < f32::EPSILON {
        Box::new(query)
    } else {
        Box::new(BoostQuery::new(Box::new(query), weight))
    }
}

/// Score `doc_id` with a freshly positioned Tantivy scorer without violating
/// `DocSet::seek`'s `doc <= target` precondition when the first match is past `doc_id`.
fn score_doc(scorer: &mut dyn Scorer, doc_id: DocId) -> Option<f32> {
    let current = scorer.doc();
    if current == doc_id {
        return Some(scorer.score());
    }
    if current > doc_id {
        return None;
    }
    (scorer.seek(doc_id) == doc_id).then(|| scorer.score())
}

fn is_markdown_path(relative_path: &str) -> bool {
    Path::new(relative_path)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
}

/// True when the raw chunk body contains `<` and fails the unstripped `keyword_input_hash`
/// check, meaning interior HTML scaffolding may have been excluded during chunk hashing.
fn should_strip_scaffolding(
    keyword_context: bool,
    context_prefix: &str,
    code_language: Option<&str>,
    raw_body: &str,
    document_config_hash: Option<&[u8]>,
    keyword_input_hash: &[u8],
) -> bool {
    if !raw_body.contains('<') {
        return false;
    }
    let Some(config) = document_config_hash else {
        return false;
    };
    let effective_prefix = if keyword_context { context_prefix } else { "" };
    let full_text = assemble_index_text(effective_prefix, code_language, raw_body);
    hash_length_delimited(&[b"keyword", config, full_text.as_bytes()]) != keyword_input_hash
}

/// Split stored `context_prefix` into `(heading_context, search_label)` matching how
/// `build_and_publish_locked` feeds Tantivy's `index_text` and `search_label` fields.
fn split_keyword_context<'a>(
    keyword_context: bool,
    context_prefix: &'a str,
    code_language: Option<&str>,
    body: &str,
    document_config_hash: Option<&[u8]>,
    keyword_input_hash: &[u8],
) -> (String, &'a str) {
    if !keyword_context {
        return (String::new(), "");
    }
    if context_prefix.is_empty() {
        return (String::new(), "");
    }

    let full_text = assemble_index_text(context_prefix, code_language, body);
    // Label ingestion hashes the complete text with the base chunker config,
    // while document state records the config enriched with the label cache.
    let has_label = document_config_hash.is_some_and(|config| {
        hash_length_delimited(&[b"keyword", config, full_text.as_bytes()]) != keyword_input_hash
    });
    if has_label {
        let (label, headings) = context_prefix
            .split_once('\n')
            .unwrap_or((context_prefix, ""));
        (headings.to_owned(), label)
    } else {
        (context_prefix.to_owned(), "")
    }
}

/// Collect every matching `(score, DocAddress)` so deterministic tie-breaking includes
/// all documents tied at the cutoff rank.
struct AllMatchesCollector;

impl Collector for AllMatchesCollector {
    type Fruit = Vec<(Score, DocAddress)>;
    type Child = AllMatchesSegmentCollector;

    fn for_segment(
        &self,
        segment_local_id: u32,
        _segment: &SegmentReader,
    ) -> tantivy::Result<Self::Child> {
        Ok(AllMatchesSegmentCollector {
            segment_local_id,
            matches: Vec::new(),
        })
    }

    fn requires_scoring(&self) -> bool {
        true
    }

    fn merge_fruits(&self, segment_fruits: Vec<Self::Fruit>) -> tantivy::Result<Self::Fruit> {
        let total_len = segment_fruits
            .iter()
            .map(Vec::len)
            .sum();
        let mut merged = Vec::with_capacity(total_len);
        for mut fruit in segment_fruits {
            merged.append(&mut fruit);
        }
        Ok(merged)
    }
}

struct AllMatchesSegmentCollector {
    segment_local_id: u32,
    matches: Vec<(Score, DocAddress)>,
}

impl SegmentCollector for AllMatchesSegmentCollector {
    type Fruit = Vec<(Score, DocAddress)>;

    fn collect(&mut self, doc: DocId, score: Score) {
        self.matches
            .push((score, DocAddress::new(self.segment_local_id, doc)));
    }

    fn harvest(self) -> Self::Fruit {
        self.matches
    }
}
