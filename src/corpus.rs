mod read;

#[cfg(feature = "embeddings")]
pub(crate) use read::vector_fingerprint;
pub use read::{ChunkLocation, CorpusReadError, load_chunk_texts};
pub(crate) use read::{
    corpus_fingerprint, load_chunk_details_from, load_chunk_texts_from, open_for_read, visit_chunks,
};

use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::{Connection, OpenFlags, OptionalExtension, params};

use crate::ingest::Chunk;

const CORPUS_FILE: &str = "corpus.sqlite3";

const SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS sources (
        tenant_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        root BLOB NOT NULL,
        PRIMARY KEY (tenant_id, source_id)
    ) STRICT;
    CREATE TABLE IF NOT EXISTS documents (
        tenant_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        relative_path TEXT NOT NULL,
        revision BLOB NOT NULL CHECK (length(revision) = 32),
        original BLOB NOT NULL,
        PRIMARY KEY (tenant_id, source_id, relative_path),
        FOREIGN KEY (tenant_id, source_id) REFERENCES sources (tenant_id, source_id)
    ) STRICT;
    CREATE TABLE IF NOT EXISTS document_chunk_state (
        tenant_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        relative_path TEXT NOT NULL,
        revision BLOB NOT NULL CHECK (length(revision) = 32),
        config_hash BLOB NOT NULL CHECK (length(config_hash) = 32),
        PRIMARY KEY (tenant_id, source_id, relative_path),
        FOREIGN KEY (tenant_id, source_id, relative_path)
            REFERENCES documents (tenant_id, source_id, relative_path)
            ON DELETE CASCADE
    ) STRICT;
    CREATE TABLE IF NOT EXISTS chunks (
        tenant_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        relative_path TEXT NOT NULL,
        revision BLOB NOT NULL CHECK (length(revision) = 32),
        chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
        start_byte INTEGER NOT NULL CHECK (start_byte >= 0),
        end_byte INTEGER NOT NULL CHECK (end_byte > start_byte),
        heading_path_json TEXT NOT NULL,
        context_prefix TEXT NOT NULL,
        code_language TEXT,
        token_count INTEGER NOT NULL CHECK (token_count > 0),
        content_hash BLOB NOT NULL CHECK (length(content_hash) = 32),
        keyword_input_hash BLOB NOT NULL CHECK (length(keyword_input_hash) = 32),
        vector_input_hash BLOB NOT NULL CHECK (length(vector_input_hash) = 32),
        PRIMARY KEY (tenant_id, source_id, relative_path, revision, chunk_index),
        FOREIGN KEY (tenant_id, source_id, relative_path)
            REFERENCES documents (tenant_id, source_id, relative_path)
            ON DELETE CASCADE
    ) STRICT;
    CREATE TABLE IF NOT EXISTS chunk_questions (
        tenant_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        relative_path TEXT NOT NULL,
        revision BLOB NOT NULL,
        chunk_index INTEGER NOT NULL,
        beginner TEXT NOT NULL,
        technical TEXT NOT NULL,
        practical TEXT NOT NULL,
        PRIMARY KEY (tenant_id, source_id, relative_path, revision, chunk_index),
        FOREIGN KEY (tenant_id, source_id, relative_path, revision, chunk_index)
            REFERENCES chunks ON DELETE CASCADE
    ) STRICT;
    CREATE TABLE IF NOT EXISTS corpus_settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    ) STRICT;";

pub(crate) enum Change {
    Added,
    Updated,
}

pub(crate) enum PreviousState {
    Missing,
    Unchanged,
    NeedsRechunk,
    Changed,
}

pub(crate) fn open_for_write(data_dir: &Path) -> rusqlite::Result<Connection> {
    let connection = Connection::open_with_flags(
        data_dir.join(CORPUS_FILE),
        OpenFlags::default() | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
    connection.busy_timeout(Duration::ZERO)?;
    connection.pragma_update(None, "foreign_keys", true)?;

    Ok(connection)
}

pub(crate) fn bind_source(
    connection: &Connection,
    tenant: &str,
    source: &str,
    root: &Path,
) -> rusqlite::Result<Option<PathBuf>> {
    connection.execute_batch(SCHEMA)?;
    let root_bytes = root
        .as_os_str()
        .as_bytes();
    let stored: Option<Vec<u8>> = connection
        .query_row(
            "SELECT root FROM sources WHERE tenant_id = ?1 AND source_id = ?2",
            params![tenant, source],
            |row| row.get(0),
        )
        .optional()?;

    match stored {
        Some(stored) if stored != root_bytes => {
            Ok(Some(std::ffi::OsString::from_vec(stored).into()))
        }
        Some(_) => Ok(None),
        None => {
            connection.execute(
                "INSERT INTO sources (tenant_id, source_id, root) VALUES (?1, ?2, ?3)",
                params![tenant, source, root_bytes],
            )?;
            Ok(None)
        }
    }
}

const KEYWORD_CONTEXT_SETTING: &str = "keyword_context";

fn parse_keyword_context_setting(raw: &str) -> rusqlite::Result<bool> {
    match raw {
        "1" => Ok(true),
        "0" => Ok(false),
        other => Err(rusqlite::Error::FromSqlConversionFailure(
            0,
            rusqlite::types::Type::Text,
            format!("invalid corpus_settings {KEYWORD_CONTEXT_SETTING} value: {other:?}").into(),
        )),
    }
}

/// Bind whether BM25 indexes include `context_prefix` for this data directory.
/// Existing corpora created without `corpus_settings` default to `true`.
pub(crate) fn bind_keyword_context(
    connection: &Connection,
    enabled: bool,
) -> rusqlite::Result<Option<bool>> {
    connection.execute_batch(SCHEMA)?;

    let stored: Option<String> = connection
        .query_row(
            "SELECT value FROM corpus_settings WHERE key = ?1",
            params![KEYWORD_CONTEXT_SETTING],
            |row| row.get(0),
        )
        .optional()?;

    if let Some(raw) = stored {
        let existing = parse_keyword_context_setting(&raw)?;
        return Ok((existing != enabled).then_some(existing));
    }

    let has_documents: bool = connection.query_row(
        "SELECT EXISTS (SELECT 1 FROM documents LIMIT 1)",
        [],
        |row| row.get(0),
    )?;
    if has_documents && !enabled {
        return Ok(Some(true));
    }

    connection.execute(
        "INSERT INTO corpus_settings (key, value) VALUES (?1, ?2)",
        params![KEYWORD_CONTEXT_SETTING, if enabled { "1" } else { "0" }],
    )?;
    Ok(None)
}

/// Return whether BM25 should index `context_prefix` (defaults to `true` for legacy corpora).
pub(crate) fn keyword_context_enabled(connection: &Connection) -> rusqlite::Result<bool> {
    let table_exists: bool = connection.query_row(
        "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'corpus_settings')",
        [],
        |row| row.get(0),
    )?;
    if !table_exists {
        return Ok(true);
    }

    let stored: Option<String> = connection
        .query_row(
            "SELECT value FROM corpus_settings WHERE key = ?1",
            params![KEYWORD_CONTEXT_SETTING],
            |row| row.get(0),
        )
        .optional()?;
    match stored {
        Some(raw) => parse_keyword_context_setting(&raw),
        None => Ok(true),
    }
}

pub(crate) struct DocumentKey<'a> {
    pub(crate) tenant: &'a str,
    pub(crate) source: &'a str,
    pub(crate) relative_path: &'a str,
}

pub(crate) fn check_document_state(
    connection: &Connection,
    key: &DocumentKey<'_>,
    revision: &[u8; 32],
    config_hash: &[u8; 32],
) -> rusqlite::Result<PreviousState> {
    let previous_revision: Option<Vec<u8>> = connection
        .query_row(
            "SELECT revision FROM documents
             WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3",
            params![key.tenant, key.source, key.relative_path],
            |row| row.get(0),
        )
        .optional()?;

    let Some(previous_revision) = previous_revision else {
        return Ok(PreviousState::Missing);
    };
    if previous_revision.as_slice() != revision.as_slice() {
        return Ok(PreviousState::Changed);
    }

    let stored_config: Option<Vec<u8>> = connection
        .query_row(
            "SELECT config_hash FROM document_chunk_state
             WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3 AND revision = ?4",
            params![
                key.tenant,
                key.source,
                key.relative_path,
                revision.as_slice()
            ],
            |row| row.get(0),
        )
        .optional()?;

    if stored_config.as_deref() == Some(config_hash.as_slice()) {
        Ok(PreviousState::Unchanged)
    } else {
        Ok(PreviousState::NeedsRechunk)
    }
}

pub(crate) fn save_document_and_chunks(
    connection: &mut rusqlite::Transaction<'_>,
    key: &DocumentKey<'_>,
    bytes: &[u8],
    revision: &[u8; 32],
    config_hash: &[u8; 32],
    chunks: &[Chunk],
    state: PreviousState,
) -> rusqlite::Result<Change> {
    let is_new = matches!(state, PreviousState::Missing);
    let savepoint = connection.savepoint()?;

    if !matches!(state, PreviousState::NeedsRechunk) {
        savepoint.execute(
            "INSERT INTO documents (tenant_id, source_id, relative_path, revision, original)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT (tenant_id, source_id, relative_path) DO UPDATE
             SET revision = excluded.revision, original = excluded.original",
            params![
                key.tenant,
                key.source,
                key.relative_path,
                revision.as_slice(),
                bytes
            ],
        )?;
    }

    savepoint.execute(
        "DELETE FROM chunks WHERE tenant_id = ?1 AND source_id = ?2 AND relative_path = ?3",
        params![key.tenant, key.source, key.relative_path],
    )?;

    {
        let mut insert_chunk = savepoint.prepare_cached(
            "INSERT INTO chunks (
                tenant_id, source_id, relative_path, revision, chunk_index,
                start_byte, end_byte, heading_path_json, context_prefix, code_language,
                token_count, content_hash, keyword_input_hash, vector_input_hash
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
        )?;
        for (chunk_index, chunk) in chunks
            .iter()
            .enumerate()
        {
            let heading_path_json = encode_json_string_array(&chunk.heading_path);
            insert_chunk.execute(params![
                key.tenant,
                key.source,
                key.relative_path,
                revision.as_slice(),
                chunk_index as i64,
                chunk
                    .range
                    .start as i64,
                chunk
                    .range
                    .end as i64,
                heading_path_json,
                &chunk.context_prefix,
                chunk
                    .code_language
                    .as_deref(),
                chunk.token_count as i64,
                chunk
                    .content_hash
                    .as_slice(),
                chunk
                    .keyword_input_hash
                    .as_slice(),
                chunk
                    .vector_input_hash
                    .as_slice(),
            ])?;

            if let Some([beginner, technical, practical]) = &chunk.questions {
                savepoint
                    .prepare_cached("INSERT INTO chunk_questions (tenant_id, source_id, relative_path, revision, chunk_index, beginner, technical, practical) VALUES (?1,?2,?3,?4,?5,?6,?7,?8)")?
                    .execute(params![
                        key.tenant,
                        key.source,
                        key.relative_path,
                        revision.as_slice(),
                        chunk_index as i64,
                        beginner,
                        technical,
                        practical
                    ])?;
            }
        }
    }

    savepoint.execute(
        "INSERT INTO document_chunk_state (tenant_id, source_id, relative_path, revision, config_hash)
         VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT (tenant_id, source_id, relative_path) DO UPDATE
         SET revision = excluded.revision, config_hash = excluded.config_hash",
        params![
            key.tenant,
            key.source,
            key.relative_path,
            revision.as_slice(),
            config_hash.as_slice(),
        ],
    )?;

    savepoint.commit()?;
    Ok(if is_new {
        Change::Added
    } else {
        Change::Updated
    })
}

fn encode_json_string_array(items: &[std::sync::Arc<str>]) -> String {
    let borrowed: Vec<&str> = items
        .iter()
        .map(AsRef::as_ref)
        .collect();
    serde_json::to_string(&borrowed).expect("serializing &[&str] to JSON cannot fail")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updates_preserve_the_other_tenants_document() {
        let mut connection = Connection::open_in_memory().unwrap();
        let mut transaction = connection
            .transaction()
            .unwrap();
        let root = Path::new("/book");
        let config_hash = [7u8; 32];
        for tenant in ["one", "two"] {
            assert!(
                bind_source(&transaction, tenant, "book", root)
                    .unwrap()
                    .is_none()
            );
            let revision = *blake3::hash(b"original").as_bytes();
            let key = DocumentKey {
                tenant,
                source: "book",
                relative_path: "intro.md",
            };
            let state = check_document_state(&transaction, &key, &revision, &config_hash).unwrap();
            let added = save_document_and_chunks(
                &mut transaction,
                &key,
                b"original",
                &revision,
                &config_hash,
                &[],
                state,
            );
            assert!(matches!(added, Ok(Change::Added)));
        }

        let key_one = DocumentKey {
            tenant: "one",
            source: "book",
            relative_path: "intro.md",
        };
        let original_rev = *blake3::hash(b"original").as_bytes();
        let unchanged =
            check_document_state(&transaction, &key_one, &original_rev, &config_hash).unwrap();
        assert!(matches!(unchanged, PreviousState::Unchanged));

        let edited_rev = *blake3::hash(b"edited").as_bytes();
        let changed =
            check_document_state(&transaction, &key_one, &edited_rev, &config_hash).unwrap();
        assert!(matches!(changed, PreviousState::Changed));
        let updated = save_document_and_chunks(
            &mut transaction,
            &key_one,
            b"edited",
            &edited_rev,
            &config_hash,
            &[],
            changed,
        );
        assert!(matches!(updated, Ok(Change::Updated)));
        transaction
            .commit()
            .unwrap();

        for (tenant, expected) in [("one", b"edited".as_slice()), ("two", b"original")] {
            let (original, revision): (Vec<u8>, Vec<u8>) = connection
                .query_row(
                    "SELECT original, revision FROM documents WHERE tenant_id = ?1",
                    [tenant],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap();
            assert_eq!(original, expected);
            assert_eq!(revision, blake3::hash(expected).as_bytes());
        }
    }

    #[test]
    fn failed_chunk_insert_rolls_back_the_document_savepoint() {
        let mut connection = Connection::open_in_memory().unwrap();
        let mut transaction = connection
            .transaction()
            .unwrap();
        assert!(
            bind_source(&transaction, "one", "book", Path::new("/book"))
                .unwrap()
                .is_none()
        );

        let key = DocumentKey {
            tenant: "one",
            source: "book",
            relative_path: "doc.md",
        };
        let old_rev = *blake3::hash(b"old").as_bytes();
        let config_hash = [3u8; 32];
        let old_chunk = Chunk {
            range: 0..3,
            heading_path: vec![std::sync::Arc::from("Old")],
            context_prefix: "Old".into(),
            code_language: None,
            token_count: 3,
            content_hash: [1u8; 32],
            keyword_input_hash: [2u8; 32],
            vector_input_hash: [3u8; 32],
            questions: None,
            has_scaffolding: false,
        };
        save_document_and_chunks(
            &mut transaction,
            &key,
            b"old",
            &old_rev,
            &config_hash,
            &[old_chunk],
            PreviousState::Missing,
        )
        .unwrap();

        let previous_limit = transaction
            .set_limit(rusqlite::limits::Limit::SQLITE_LIMIT_LENGTH, 64)
            .unwrap();
        let new_rev = *blake3::hash(b"new").as_bytes();
        let oversized_chunk = Chunk {
            range: 0..3,
            heading_path: vec![],
            context_prefix: "x".repeat(80),
            code_language: None,
            token_count: 80,
            content_hash: [4u8; 32],
            keyword_input_hash: [5u8; 32],
            vector_input_hash: [6u8; 32],
            questions: None,
            has_scaffolding: false,
        };
        let error = save_document_and_chunks(
            &mut transaction,
            &key,
            b"new",
            &new_rev,
            &config_hash,
            &[oversized_chunk],
            PreviousState::Changed,
        )
        .err()
        .expect("expected SQLITE_TOOBIG during chunk insert");
        assert_eq!(error.sqlite_error_code(), Some(rusqlite::ErrorCode::TooBig));

        transaction
            .set_limit(rusqlite::limits::Limit::SQLITE_LIMIT_LENGTH, previous_limit)
            .unwrap();
        transaction
            .commit()
            .unwrap();

        let original: Vec<u8> = connection
            .query_row(
                "SELECT original FROM documents WHERE relative_path = 'doc.md'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let chunk_count: i64 = connection
            .query_row("SELECT count(*) FROM chunks", [], |row| row.get(0))
            .unwrap();
        let state_rev: Vec<u8> = connection
            .query_row(
                "SELECT revision FROM document_chunk_state WHERE relative_path = 'doc.md'",
                [],
                |row| row.get(0),
            )
            .unwrap();

        assert_eq!(original, b"old");
        assert_eq!(chunk_count, 1);
        assert_eq!(state_rev, old_rev);
    }

    #[test]
    fn json_string_array_escapes_special_characters() {
        let items = [
            std::sync::Arc::from("Plain"),
            std::sync::Arc::from("Quote \" and \\slash\nline"),
        ];
        assert_eq!(
            encode_json_string_array(&items),
            "[\"Plain\",\"Quote \\\" and \\\\slash\\nline\"]"
        );
    }
}
