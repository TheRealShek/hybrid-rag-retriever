use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OpenFlags, TransactionBehavior};
use rustix::fs::{CWD, FlockOperation, RenameFlags, flock, renameat_with};
use tantivy::collector::{Collector, SegmentCollector};
use tantivy::query::{BooleanQuery, ConstScoreQuery, Occur, Query, TermQuery};
use tantivy::schema::{
    BytesOptions, Field, IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing, TextOptions,
    Value,
};
use tantivy::tokenizer::{LowerCaser, SimpleTokenizer, TextAnalyzer};
use tantivy::{
    DocAddress, DocId, Index, IndexReader, IndexWriter, ReloadPolicy, Score, SegmentReader,
    TantivyDocument, TantivyError, Term,
};

use crate::bm25::compare_ranked_hits;
use crate::chunking::assemble_index_text;

/// Subdirectory inside `--data-dir` holding the Tantivy keyword index.
pub const KEYWORD_INDEX_DIR: &str = "keyword-index";

/// Registered Tantivy analyzer name matching `crate::bm25::tokenize_simple`.
pub const SIMPLE_LOWER_TOKENIZER: &str = "simple_lower";

/// Default candidate depth per retrieval method (from `docs/SPEC.md`).
pub const DEFAULT_CANDIDATE_LIMIT: usize = 50;

const WRITER_HEAP_BYTES: usize = 50_000_000;
const FINGERPRINT_FILE: &str = "corpus.blake3";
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
        let index_text = builder.add_text_field(
            "index_text",
            TextOptions::default().set_indexing_options(text_indexing),
        );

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
        })
    }

    fn to_document(self, entry: &KeywordDocument<'_>) -> TantivyDocument {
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
}

impl KeywordIndex {
    /// Build an in-memory keyword index for tests and side-by-side comparison with
    /// [`crate::bm25::ReferenceBm25`].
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
            writer.add_document(fields.to_document(entry))?;
        }
        writer.commit()?;
        drop(writer);

        let reader = index.reader()?;
        Ok(Self {
            index,
            reader,
            fields,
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
        })
    }

    /// Return `true` when `data_dir/keyword-index` exists and its stored fingerprint
    /// matches the current `corpus.sqlite3` document and chunk state.
    pub fn is_up_to_date(data_dir: &Path) -> Result<bool, KeywordError> {
        let Some(stored) = stored_fingerprint(data_dir) else {
            return Ok(false);
        };
        let db_path = data_dir.join("corpus.sqlite3");
        let connection = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )?;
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
        if hits.is_empty() {
            return Ok(Vec::new());
        }

        let db_path = data_dir.join("corpus.sqlite3");
        let connection = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )?;
        let mut statement = connection.prepare_cached(
            "SELECT original FROM documents
             WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3 AND revision = ?4",
        )?;

        let mut passages = Vec::with_capacity(hits.len());
        for hit in hits {
            let original: Vec<u8> = statement.query_row(
                rusqlite::params![
                    &hit.tenant_id,
                    &hit.source_id,
                    &hit.relative_path,
                    hit.revision
                        .as_slice()
                ],
                |row| row.get(0),
            )?;
            let slice = original
                .get(hit.start_byte..hit.end_byte)
                .ok_or_else(|| {
                    KeywordError::CorruptRecord(format!(
                        "byte range {}..{} out of bounds for {}/{}",
                        hit.start_byte, hit.end_byte, hit.source_id, hit.relative_path
                    ))
                })?;
            let text = std::str::from_utf8(slice).map_err(|error| {
                KeywordError::CorruptRecord(format!(
                    "invalid UTF-8 for {}/{} {}..{}: {error}",
                    hit.source_id, hit.relative_path, hit.start_byte, hit.end_byte
                ))
            })?;
            passages.push(text.to_owned());
        }

        Ok(passages)
    }

    /// Search eligible chunks matching any distinct literal query term within one tenant
    /// and optional source subset. Results are ordered by descending BM25 score, then
    /// ascending source ID, relative path, start byte, and end byte (including ties at
    /// the `limit` cutoff).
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
            return Ok(Vec::new());
        }

        // Nest text SHOULD clauses inside a required MUST sub-query so scope filters
        // never turn term matching optional.
        let text_clauses: Vec<(Occur, Box<dyn Query>)> = terms
            .into_iter()
            .map(|term_text| {
                let term = Term::from_field_text(
                    self.fields
                        .index_text,
                    &term_text,
                );
                (
                    Occur::Should,
                    Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs)) as Box<dyn Query>,
                )
            })
            .collect();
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
            return Ok(Vec::new());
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
            hits.push(
                self.fields
                    .hit_from_document(&document, score)?,
            );
        }

        hits.sort_by(|left, right| {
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
        Ok(hits)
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
    let index = KeywordIndex::open_with_reload_policy(data_dir, ReloadPolicy::Manual)?;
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

    let db_path = data_dir.join("corpus.sqlite3");
    let mut connection = Connection::open_with_flags(
        &db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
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

        let mut writer: IndexWriter = index.writer(WRITER_HEAP_BYTES)?;
        {
            let mut doc_statement = transaction.prepare(
                "SELECT tenant_id, source_id, relative_path, revision, original
                 FROM documents
                 ORDER BY tenant_id, source_id, relative_path",
            )?;
            let mut chunk_statement = transaction.prepare_cached(
                "SELECT chunk_index, start_byte, end_byte, heading_path_json,
                        context_prefix, code_language, token_count
                 FROM chunks
                 WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3 AND revision = ?4
                 ORDER BY chunk_index",
            )?;

            // Fetch each document's original bytes once instead of duplicating the blob per chunk.
            let mut doc_rows = doc_statement.query([])?;
            while let Some(doc_row) = doc_rows.next()? {
                let tenant_id: String = doc_row.get(0)?;
                let source_id: String = doc_row.get(1)?;
                let relative_path: String = doc_row.get(2)?;
                let revision_vec: Vec<u8> = doc_row.get(3)?;
                let revision: [u8; 32] = revision_vec
                    .try_into()
                    .map_err(|_| KeywordError::CorruptRecord("revision must be 32 bytes".into()))?;
                let original: Vec<u8> = doc_row.get(4)?;

                let mut chunk_rows = chunk_statement.query(rusqlite::params![
                    &tenant_id,
                    &source_id,
                    &relative_path,
                    revision.as_slice(),
                ])?;
                while let Some(chunk_row) = chunk_rows.next()? {
                    let chunk_index: i64 = chunk_row.get(0)?;
                    let start_byte: i64 = chunk_row.get(1)?;
                    let end_byte: i64 = chunk_row.get(2)?;
                    let heading_path_json: String = chunk_row.get(3)?;
                    let context_prefix: String = chunk_row.get(4)?;
                    let code_language: Option<String> = chunk_row.get(5)?;
                    let token_count: i64 = chunk_row.get(6)?;

                    let start = usize::try_from(start_byte)
                        .map_err(|_| KeywordError::CorruptRecord("negative start_byte".into()))?;
                    let end = usize::try_from(end_byte)
                        .map_err(|_| KeywordError::CorruptRecord("negative end_byte".into()))?;
                    let slice = original.get(start..end).ok_or_else(|| {
                        KeywordError::CorruptRecord(format!(
                            "byte range {start}..{end} out of bounds for {source_id}/{relative_path}"
                        ))
                    })?;
                    let passage = std::str::from_utf8(slice).map_err(|error| {
                        KeywordError::CorruptRecord(format!(
                            "invalid UTF-8 in {source_id}/{relative_path} {start}..{end}: {error}"
                        ))
                    })?;
                    let index_text =
                        assemble_index_text(&context_prefix, code_language.as_deref(), passage);

                    writer.add_document(fields.to_document(&KeywordDocument {
                        tenant_id: &tenant_id,
                        source_id: &source_id,
                        relative_path: &relative_path,
                        revision,
                        chunk_index: chunk_index as u64,
                        range: start..end,
                        heading_path_json: &heading_path_json,
                        token_count: token_count as usize,
                        index_text: &index_text,
                    }))?;
                }
            }
        }
        writer.commit()?;
        drop(writer);
        drop(index);
        fs::write(staging_dir.join(FINGERPRINT_FILE), &fingerprint)?;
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
    let index = match KeywordIndex::open_with_reload_policy(data_dir, ReloadPolicy::Manual) {
        Ok(index) => index,
        Err(KeywordError::MissingIndex(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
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
        .map(|text| {
            text.trim()
                .to_owned()
        })
}

/// Compute a deterministic BLAKE3 fingerprint of the document revisions and chunk
/// keyword input hashes currently stored in SQLite so stale keyword indexes are detected
/// even on unchanged retries after an interrupted rebuild.
pub(crate) fn corpus_fingerprint(connection: &Connection) -> Result<String, rusqlite::Error> {
    let mut hasher = blake3::Hasher::new();
    let mut doc_stmt = connection.prepare(
        "SELECT tenant_id, source_id, relative_path, revision
         FROM documents
         ORDER BY tenant_id, source_id, relative_path",
    )?;
    let mut doc_rows = doc_stmt.query([])?;
    while let Some(row) = doc_rows.next()? {
        for index in 0..3 {
            let value: String = row.get(index)?;
            hasher.update(&(value.len() as u64).to_le_bytes());
            hasher.update(value.as_bytes());
        }
        let revision: Vec<u8> = row.get(3)?;
        hasher.update(&(revision.len() as u64).to_le_bytes());
        hasher.update(&revision);
    }

    hasher.update(b"|chunks|");
    let mut chunk_stmt = connection.prepare(
        "SELECT tenant_id, source_id, relative_path, revision, chunk_index, keyword_input_hash
         FROM chunks
         ORDER BY tenant_id, source_id, relative_path, chunk_index",
    )?;
    let mut chunk_rows = chunk_stmt.query([])?;
    while let Some(row) = chunk_rows.next()? {
        for index in 0..3 {
            let value: String = row.get(index)?;
            hasher.update(&(value.len() as u64).to_le_bytes());
            hasher.update(value.as_bytes());
        }
        let revision: Vec<u8> = row.get(3)?;
        let chunk_index: i64 = row.get(4)?;
        let keyword_hash: Vec<u8> = row.get(5)?;
        hasher.update(&revision);
        hasher.update(&chunk_index.to_le_bytes());
        hasher.update(&keyword_hash);
    }

    Ok(hasher
        .finalize()
        .to_hex()
        .to_string())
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
