use std::path::Path;

use rusqlite::{Connection, OpenFlags, params};

use super::CORPUS_FILE;

/// The source, revision and byte range that identify one chunk in the corpus.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ChunkLocation<Text = String> {
    pub tenant_id: Text,
    pub source_id: Text,
    pub relative_path: Text,
    pub revision: [u8; 32],
    pub start_byte: usize,
    pub end_byte: usize,
}

impl ChunkLocation {
    /// Borrow the location strings for a corpus read.
    pub fn borrowed(&self) -> ChunkLocation<&str> {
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

/// Errors while reading a document revision or chunk from the corpus.
#[derive(Debug, thiserror::Error)]
pub enum CorpusReadError {
    #[error("SQLite: {0}")]
    Database(#[from] rusqlite::Error),
    #[error("corrupt corpus record: {0}")]
    CorruptRecord(String),
}

pub(crate) fn open_for_read(data_dir: &Path) -> rusqlite::Result<Connection> {
    Connection::open_with_flags(
        data_dir.join(CORPUS_FILE),
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )
}

/// Fetch original chunk text by location in the same order as the supplied locations.
///
/// # Errors
///
/// Returns an error if a document revision is missing, its range is invalid, or
/// SQLite cannot read the corpus.
pub fn load_chunk_texts<'a>(
    data_dir: &Path,
    locations: impl IntoIterator<Item = ChunkLocation<&'a str>>,
) -> Result<Vec<String>, CorpusReadError> {
    let mut locations = locations
        .into_iter()
        .peekable();
    if locations
        .peek()
        .is_none()
    {
        return Ok(Vec::new());
    }

    load_chunk_texts_from(&open_for_read(data_dir)?, locations)
}

pub(crate) fn load_chunk_texts_from<'a>(
    connection: &Connection,
    locations: impl IntoIterator<Item = ChunkLocation<&'a str>>,
) -> Result<Vec<String>, CorpusReadError> {
    let locations = locations.into_iter();
    let mut statement = connection.prepare_cached(
        "SELECT original FROM documents
         WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3 AND revision = ?4",
    )?;

    let mut texts = Vec::with_capacity(
        locations
            .size_hint()
            .0,
    );
    for location in locations {
        let original: Vec<u8> = statement.query_row(
            params![
                location.tenant_id,
                location.source_id,
                location.relative_path,
                location
                    .revision
                    .as_slice(),
            ],
            |row| row.get(0),
        )?;
        texts.push(chunk_text(&original, &location)?.to_owned());
    }

    Ok(texts)
}

/// Original passage text plus indexing metadata for one chunk, loaded only for `--explain`.
pub(crate) struct ChunkDetail {
    pub(crate) text: String,
    pub(crate) canonical_text: String,
    #[cfg_attr(not(feature = "embeddings"), allow(dead_code))]
    pub(crate) heading_path_json: String,
    pub(crate) context_prefix: String,
    pub(crate) code_language: Option<String>,
    #[cfg_attr(not(feature = "embeddings"), allow(dead_code))]
    pub(crate) token_count: usize,
    pub(crate) keyword_input_hash: Vec<u8>,
    pub(crate) document_config_hash: Option<Vec<u8>>,
}

/// Fetch original chunk text and indexing metadata by location in caller order.
pub(crate) fn load_chunk_details_from<'a>(
    connection: &Connection,
    locations: impl IntoIterator<Item = ChunkLocation<&'a str>>,
) -> Result<Vec<ChunkDetail>, CorpusReadError> {
    let locations = locations.into_iter();
    let mut document_statement = connection.prepare_cached(
        "SELECT original FROM documents
         WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3 AND revision = ?4",
    )?;
    let mut chunk_statement = connection.prepare_cached(
        "SELECT heading_path_json, context_prefix, code_language, token_count,
                keyword_input_hash, config_hash
         FROM chunks LEFT JOIN document_chunk_state
             USING (tenant_id, source_id, relative_path, revision)
         WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3
               AND revision = ?4 AND start_byte = ?5 AND end_byte = ?6",
    )?;

    let mut details = Vec::with_capacity(
        locations
            .size_hint()
            .0,
    );
    let mut scaffolding_cache = crate::ingest::CachedDocScaffolding::default();
    for location in locations {
        let original: Vec<u8> = document_statement.query_row(
            params![
                location.tenant_id,
                location.source_id,
                location.relative_path,
                location
                    .revision
                    .as_slice(),
            ],
            |row| row.get(0),
        )?;
        let raw_text = chunk_text(&original, &location)?;
        let canonical_text = scaffolding_cache
            .canonical_body(&location, &original, raw_text)
            .into_owned();
        let text = raw_text.to_owned();
        let detail = chunk_statement.query_row(
            params![
                location.tenant_id,
                location.source_id,
                location.relative_path,
                location
                    .revision
                    .as_slice(),
                location.start_byte as i64,
                location.end_byte as i64,
            ],
            |row| {
                Ok(ChunkDetail {
                    text,
                    canonical_text,
                    heading_path_json: row.get(0)?,
                    context_prefix: row.get(1)?,
                    code_language: row.get(2)?,
                    token_count: row.get::<_, i64>(3)? as usize,
                    keyword_input_hash: row.get(4)?,
                    document_config_hash: row.get(5)?,
                })
            },
        )?;
        details.push(detail);
    }

    Ok(details)
}

fn chunk_text<'a>(
    original: &'a [u8],
    location: &ChunkLocation<&str>,
) -> Result<&'a str, CorpusReadError> {
    let ChunkLocation {
        source_id,
        relative_path,
        start_byte,
        end_byte,
        ..
    } = *location;
    let slice = original
        .get(start_byte..end_byte)
        .ok_or_else(|| {
            CorpusReadError::CorruptRecord(format!(
                "byte range {start_byte}..{end_byte} out of bounds for {source_id}/{relative_path}"
            ))
        })?;
    std::str::from_utf8(slice).map_err(|error| {
        CorpusReadError::CorruptRecord(format!(
            "invalid UTF-8 for {source_id}/{relative_path} {start_byte}..{end_byte}: {error}"
        ))
    })
}

pub(crate) struct StoredChunk<'a> {
    pub(crate) location: ChunkLocation<&'a str>,
    pub(crate) chunk_index: u64,
    pub(crate) heading_path_json: String,
    pub(crate) context_prefix: String,
    pub(crate) keyword_input_hash: Vec<u8>,
    pub(crate) document_config_hash: Option<Vec<u8>>,
    pub(crate) code_language: Option<String>,
    pub(crate) token_count: usize,
    pub(crate) text: &'a str,
    /// Borrowed original document bytes for lazy scaffolding resolution without refetching.
    pub(crate) original: &'a [u8],
}

/// Traverse one caller-pinned corpus snapshot, fetching each document body only once.
pub(crate) fn visit_chunks<E>(
    connection: &Connection,
    mut visit: impl FnMut(StoredChunk<'_>) -> Result<(), E>,
) -> Result<(), E>
where
    E: From<rusqlite::Error> + From<CorpusReadError>,
{
    let mut documents = connection.prepare(
        "SELECT tenant_id, source_id, relative_path, revision, original
         FROM documents ORDER BY tenant_id, source_id, relative_path",
    )?;
    let mut chunks = connection.prepare_cached(
        "SELECT chunk_index, start_byte, end_byte, heading_path_json,
                context_prefix, code_language, token_count, keyword_input_hash, config_hash
         FROM chunks LEFT JOIN document_chunk_state
             USING (tenant_id, source_id, relative_path, revision)
         WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3 AND revision = ?4
         ORDER BY chunk_index",
    )?;

    let mut document_rows = documents.query([])?;
    while let Some(document) = document_rows.next()? {
        let tenant_id: String = document.get(0)?;
        let source_id: String = document.get(1)?;
        let relative_path: String = document.get(2)?;
        let revision: Vec<u8> = document.get(3)?;
        let revision = <[u8; 32]>::try_from(revision)
            .map_err(|_| CorpusReadError::CorruptRecord("revision must be 32 bytes".into()))?;
        let original: Vec<u8> = document.get(4)?;
        let mut chunk_rows = chunks.query(params![
            &tenant_id,
            &source_id,
            &relative_path,
            revision.as_slice()
        ])?;

        while let Some(chunk) = chunk_rows.next()? {
            visit(read_chunk(
                chunk,
                &tenant_id,
                &source_id,
                &relative_path,
                revision,
                &original,
            )?)?;
        }
    }
    Ok(())
}

fn read_chunk<'a>(
    row: &rusqlite::Row<'_>,
    tenant_id: &'a str,
    source_id: &'a str,
    relative_path: &'a str,
    revision: [u8; 32],
    original: &'a [u8],
) -> Result<StoredChunk<'a>, CorpusReadError> {
    let start_byte = usize::try_from(row.get::<_, i64>(1)?)
        .map_err(|_| CorpusReadError::CorruptRecord("negative start_byte".into()))?;
    let end_byte = usize::try_from(row.get::<_, i64>(2)?)
        .map_err(|_| CorpusReadError::CorruptRecord("negative end_byte".into()))?;
    let location = ChunkLocation {
        tenant_id,
        source_id,
        relative_path,
        revision,
        start_byte,
        end_byte,
    };
    let text = chunk_text(original, &location)?;

    Ok(StoredChunk {
        location,
        chunk_index: row.get::<_, i64>(0)? as u64,
        heading_path_json: row.get(3)?,
        context_prefix: row.get(4)?,
        keyword_input_hash: row.get(7)?,
        document_config_hash: row.get(8)?,
        code_language: row.get(5)?,
        token_count: row.get::<_, i64>(6)? as usize,
        text,
        original,
    })
}

/// Compute a deterministic BLAKE3 fingerprint of the document revisions and chunk
/// keyword input hashes currently stored in SQLite so stale keyword indexes are detected
/// even on unchanged retries after an interrupted rebuild.
pub(crate) fn corpus_fingerprint(connection: &Connection) -> Result<String, rusqlite::Error> {
    fingerprint(connection, false)
}

#[cfg(feature = "embeddings")]
pub(crate) fn vector_fingerprint(connection: &Connection) -> Result<String, rusqlite::Error> {
    fingerprint(connection, true)
}

fn fingerprint(connection: &Connection, vector: bool) -> Result<String, rusqlite::Error> {
    let mut hasher = blake3::Hasher::new();
    // Preserve legacy corpus fingerprints when keyword_context uses the default (`true`).
    if !vector && !super::keyword_context_enabled(connection)? {
        hasher.update(b"kw-ctx=0|");
    }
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
    let mut chunk_stmt = connection.prepare(if vector {
        "SELECT tenant_id, source_id, relative_path, revision, chunk_index, vector_input_hash,
                start_byte, end_byte
         FROM chunks ORDER BY tenant_id, source_id, relative_path, chunk_index"
    } else {
        "SELECT tenant_id, source_id, relative_path, revision, chunk_index, keyword_input_hash
         FROM chunks ORDER BY tenant_id, source_id, relative_path, chunk_index"
    })?;
    let mut chunk_rows = chunk_stmt.query([])?;
    while let Some(row) = chunk_rows.next()? {
        for index in 0..3 {
            let value: String = row.get(index)?;
            hasher.update(&(value.len() as u64).to_le_bytes());
            hasher.update(value.as_bytes());
        }
        let revision: Vec<u8> = row.get(3)?;
        let chunk_index: i64 = row.get(4)?;
        let input_hash: Vec<u8> = row.get(5)?;
        hasher.update(&revision);
        hasher.update(&chunk_index.to_le_bytes());
        hasher.update(&input_hash);
        if vector {
            for column in 6..8 {
                hasher.update(
                    &row.get::<_, i64>(column)?
                        .to_le_bytes(),
                );
            }
        }
    }

    Ok(hasher
        .finalize()
        .to_hex()
        .to_string())
}
