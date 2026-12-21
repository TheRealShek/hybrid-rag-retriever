use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OpenFlags};
use tantivy::collector::{Collector, SegmentCollector};
use tantivy::query::{BooleanQuery, ConstScoreQuery, Occur, Query, TermQuery};
use tantivy::schema::{
    BytesOptions, Field, IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing, TextOptions,
    Value,
};
use tantivy::tokenizer::{LowerCaser, SimpleTokenizer, TextAnalyzer};
use tantivy::{
    DocAddress, DocId, Index, IndexReader, IndexWriter, Score, SegmentReader, TantivyDocument,
    TantivyError, Term,
};

use crate::chunking::assemble_index_text;

/// Subdirectory inside `--data-dir` holding the Tantivy keyword index.
pub const KEYWORD_INDEX_DIR: &str = "keyword-index";

/// Registered Tantivy analyzer name matching `crate::bm25::tokenize_simple`.
pub const SIMPLE_LOWER_TOKENIZER: &str = "simple_lower";

/// Default candidate depth per retrieval method (from `docs/SPEC.md`).
pub const DEFAULT_CANDIDATE_LIMIT: usize = 50;

const WRITER_HEAP_BYTES: usize = 50_000_000;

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
#[derive(Debug)]
pub enum KeywordError {
    InvalidInput(String),
    Filesystem(io::Error),
    Database(rusqlite::Error),
    Index(TantivyError),
    MissingIndex(PathBuf),
    CorruptRecord(String),
}

impl fmt::Display for KeywordError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => formatter.write_str(message),
            Self::Filesystem(error) => write!(formatter, "keyword index I/O: {error}"),
            Self::Database(error) => write!(formatter, "SQLite: {error}"),
            Self::Index(error) => write!(formatter, "Tantivy: {error}"),
            Self::MissingIndex(path) => {
                write!(formatter, "keyword index not found at {path:?}")
            }
            Self::CorruptRecord(message) => write!(formatter, "corrupt keyword record: {message}"),
        }
    }
}

impl std::error::Error for KeywordError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Filesystem(error) => Some(error),
            Self::Database(error) => Some(error),
            Self::Index(error) => Some(error),
            Self::InvalidInput(_) | Self::MissingIndex(_) | Self::CorruptRecord(_) => None,
        }
    }
}

impl From<io::Error> for KeywordError {
    fn from(error: io::Error) -> Self {
        Self::Filesystem(error)
    }
}

impl From<rusqlite::Error> for KeywordError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Database(error)
    }
}

impl From<TantivyError> for KeywordError {
    fn from(error: TantivyError) -> Self {
        Self::Index(error)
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

    /// Rebuild `.hrr/keyword-index` cleanly from `corpus.sqlite3` inside `data_dir`.
    /// Stages into a sibling directory before swapping so a mid-build failure never
    /// leaves a half-written index behind.
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite cannot be read, any stored chunk range is invalid, or
    /// Tantivy fails to create or commit the index.
    pub fn build_from_sqlite(data_dir: &Path) -> Result<Self, KeywordError> {
        let db_path = data_dir.join("corpus.sqlite3");
        let connection = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )?;

        let final_dir = data_dir.join(KEYWORD_INDEX_DIR);
        let staging_dir = data_dir.join("keyword-index.staging");
        if staging_dir.exists() {
            fs::remove_dir_all(&staging_dir)?;
        }
        fs::create_dir_all(&staging_dir)?;

        let (schema, fields) = KeywordSchema::build();
        let index = Index::create_in_dir(&staging_dir, schema)?;
        register_tokenizer(&index);

        let mut writer: IndexWriter = index.writer(WRITER_HEAP_BYTES)?;
        {
            let mut statement = connection.prepare(
                "SELECT c.tenant_id, c.source_id, c.relative_path, c.revision, c.chunk_index,
                        c.start_byte, c.end_byte, c.heading_path_json, c.context_prefix,
                        c.code_language, c.token_count, d.original
                 FROM chunks c
                 JOIN documents d
                   ON d.tenant_id = c.tenant_id
                  AND d.source_id = c.source_id
                  AND d.relative_path = c.relative_path
                  AND d.revision = c.revision
                 ORDER BY c.tenant_id, c.source_id, c.relative_path, c.chunk_index",
            )?;
            let mut rows = statement.query([])?;
            while let Some(row) = rows.next()? {
                let tenant_id: String = row.get(0)?;
                let source_id: String = row.get(1)?;
                let relative_path: String = row.get(2)?;
                let revision_vec: Vec<u8> = row.get(3)?;
                let revision: [u8; 32] = revision_vec
                    .try_into()
                    .map_err(|_| KeywordError::CorruptRecord("revision must be 32 bytes".into()))?;
                let chunk_index: i64 = row.get(4)?;
                let start_byte: i64 = row.get(5)?;
                let end_byte: i64 = row.get(6)?;
                let heading_path_json: String = row.get(7)?;
                let context_prefix: String = row.get(8)?;
                let code_language: Option<String> = row.get(9)?;
                let token_count: i64 = row.get(10)?;
                let original: Vec<u8> = row.get(11)?;

                let start = usize::try_from(start_byte)
                    .map_err(|_| KeywordError::CorruptRecord("negative start_byte".into()))?;
                let end = usize::try_from(end_byte)
                    .map_err(|_| KeywordError::CorruptRecord("negative end_byte".into()))?;
                let slice = original
                    .get(start..end)
                    .ok_or_else(|| {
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
        writer.commit()?;
        drop(writer);
        drop(index);

        if final_dir.exists() {
            fs::remove_dir_all(&final_dir)?;
        }
        fs::rename(&staging_dir, &final_dir)?;

        Self::open(data_dir)
    }

    /// Open an existing keyword index under `data_dir/keyword-index`.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory is missing, cannot be opened, or lacks expected fields.
    pub fn open(data_dir: &Path) -> Result<Self, KeywordError> {
        let index_dir = data_dir.join(KEYWORD_INDEX_DIR);
        if !index_dir.is_dir() {
            return Err(KeywordError::MissingIndex(index_dir));
        }

        let index = Index::open_in_dir(&index_dir)?;
        register_tokenizer(&index);
        let fields = KeywordSchema::from_schema(&index.schema())?;
        let reader = index.reader()?;
        Ok(Self {
            index,
            reader,
            fields,
        })
    }

    /// Return the total number of indexed chunk documents across all tenants.
    pub fn doc_count(&self) -> u64 {
        self.reader
            .searcher()
            .num_docs()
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
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| {
                    left.source_id
                        .cmp(&right.source_id)
                })
                .then_with(|| {
                    left.relative_path
                        .cmp(&right.relative_path)
                })
                .then_with(|| {
                    left.start_byte
                        .cmp(&right.start_byte)
                })
                .then_with(|| {
                    left.end_byte
                        .cmp(&right.end_byte)
                })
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
