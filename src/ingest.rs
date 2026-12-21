mod files;
mod store;

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

use crate::chunking::{
    ChunkError, Chunker, DEFAULT_MAX_TOKENS, DEFAULT_TOKENIZER_BLAKE3, DEFAULT_TOKENIZER_PATH,
};
use crate::discovery::{DiscoveryError, scan_source};
use crate::parsing::{DocumentFormat, parse_document};

/// Summary of a completed import.
#[derive(Debug, Default)]
pub struct IngestReport {
    pub added: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub chunks_written: usize,
    pub failures: Vec<DocumentFailure>,
}

/// A document that could not be imported. Its previous revision, if any, is retained.
#[derive(Debug)]
pub struct DocumentFailure {
    pub relative_path: String,
    pub error: io::Error,
}

/// An error that prevented the import from committing.
#[derive(Debug)]
pub enum IngestError {
    InvalidInput(String),
    Discovery(DiscoveryError),
    Chunking(ChunkError),
    Filesystem(io::Error),
    SourceChanged(PathBuf),
    Database(rusqlite::Error),
}

impl fmt::Display for IngestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => formatter.write_str(message),
            Self::Discovery(error) => error.fmt(formatter),
            Self::Chunking(error) => error.fmt(formatter),
            Self::Filesystem(error) => error.fmt(formatter),
            Self::SourceChanged(path) => {
                write!(formatter, "source changed during import at {path:?}")
            }
            Self::Database(error) => write!(formatter, "SQLite: {error}"),
        }
    }
}

impl std::error::Error for IngestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Discovery(error) => Some(error),
            Self::Chunking(error) => Some(error),
            Self::Filesystem(error) => Some(error),
            Self::Database(error) => Some(error),
            Self::InvalidInput(_) | Self::SourceChanged(_) => None,
        }
    }
}

impl From<io::Error> for IngestError {
    fn from(error: io::Error) -> Self {
        Self::Filesystem(error)
    }
}

impl From<rusqlite::Error> for IngestError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Database(error)
    }
}

impl From<ChunkError> for IngestError {
    fn from(error: ChunkError) -> Self {
        Self::Chunking(error)
    }
}

/// Import original document bytes and their chunks using the default pinned BGE tokenizer.
///
/// # Errors
///
/// Returns an error if the pinned tokenizer cannot be loaded/verified, the scope is invalid,
/// the scan fails, a source changes during a read, or the SQLite transaction fails.
pub fn ingest(
    root: &Path,
    tenant: &str,
    source: &str,
    data_dir: &Path,
) -> Result<IngestReport, IngestError> {
    let chunker = Chunker::from_pinned_file(
        Path::new(DEFAULT_TOKENIZER_PATH),
        DEFAULT_TOKENIZER_BLAKE3,
        DEFAULT_MAX_TOKENS,
    )?;
    ingest_with_chunker(root, tenant, source, data_dir, &chunker)
}

/// Import original document bytes and derived chunks under one tenant and source in a
/// single SQLite transaction.
///
/// # Errors
///
/// Returns an error on invalid scope, a failed scan, a source that changes during
/// a read, or a failed transaction. Individual read, UTF-8, and chunking errors are reported.
pub fn ingest_with_chunker(
    root: &Path,
    tenant: &str,
    source: &str,
    data_dir: &Path,
    chunker: &Chunker,
) -> Result<IngestReport, IngestError> {
    if tenant
        .trim()
        .is_empty()
        || source
            .trim()
            .is_empty()
    {
        return Err(IngestError::InvalidInput(
            "tenant and source must be nonblank".into(),
        ));
    }

    let (discovered, root_fd) = scan_source(root).map_err(IngestError::Discovery)?;
    let data_dir = files::prepare_data_dir(data_dir, &discovered.root)?;
    let mut connection = store::open(&data_dir)?;
    let mut transaction =
        connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    store::bind_source(&transaction, tenant, source, &discovered.root)?;
    let max_document_bytes =
        transaction.limit(rusqlite::limits::Limit::SQLITE_LIMIT_LENGTH)? as u64;
    let config_hash = chunker.config_hash();

    let mut report = IngestReport::default();
    for relative_path in discovered.relative_paths {
        let bytes =
            match files::read_document(&root_fd, Path::new(&relative_path), max_document_bytes) {
                Ok(Some(bytes)) => bytes,
                Ok(None) => {
                    return Err(IngestError::SourceChanged(
                        discovered
                            .root
                            .join(relative_path),
                    ));
                }
                Err(error) => {
                    report
                        .failures
                        .push(DocumentFailure {
                            relative_path,
                            error,
                        });
                    continue;
                }
            };

        let revision = *blake3::hash(&bytes).as_bytes();
        let key = store::DocumentKey {
            tenant,
            source,
            relative_path: &relative_path,
        };
        let state = store::check_document_state(&transaction, &key, &revision, config_hash)?;
        if matches!(state, store::PreviousState::Unchanged) {
            report.unchanged += 1;
            continue;
        }

        let text = match std::str::from_utf8(&bytes) {
            Ok(text) => text,
            Err(error) => {
                report
                    .failures
                    .push(DocumentFailure {
                        relative_path,
                        error: io::Error::new(io::ErrorKind::InvalidData, error),
                    });
                continue;
            }
        };
        let filename = Path::new(&relative_path)
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or(&relative_path);
        let format = document_format(Path::new(&relative_path));
        let parsed = parse_document(text, filename, format);
        let chunks = match chunker.chunk_document(text, &parsed) {
            Ok(chunks) => chunks,
            Err(error) => {
                report
                    .failures
                    .push(DocumentFailure {
                        relative_path,
                        error: io::Error::new(io::ErrorKind::InvalidData, error),
                    });
                continue;
            }
        };

        match store::save_document_and_chunks(
            &mut transaction,
            &key,
            &bytes,
            &revision,
            config_hash,
            &chunks,
            state,
        ) {
            Ok(store::Change::Added) => {
                report.added += 1;
                report.chunks_written += chunks.len();
            }
            Ok(store::Change::Updated) => {
                report.updated += 1;
                report.chunks_written += chunks.len();
            }
            Err(error) if error.sqlite_error_code() == Some(rusqlite::ErrorCode::TooBig) => {
                report
                    .failures
                    .push(DocumentFailure {
                        relative_path,
                        error: io::Error::new(io::ErrorKind::InvalidData, error),
                    });
            }
            Err(error) => return Err(error.into()),
        }
    }

    files::verify_root(&discovered.root, &root_fd)?;
    if !report
        .failures
        .is_empty()
        && report.added + report.updated + report.unchanged == 0
    {
        transaction.rollback()?;
    } else {
        transaction.commit()?;
    }

    Ok(report)
}

fn document_format(path: &Path) -> DocumentFormat {
    match path
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("md") => DocumentFormat::Markdown,
        _ => DocumentFormat::PlainText,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    #[test]
    fn oversized_document_keeps_its_previous_revision_during_a_partial_import() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let fixture =
            std::env::temp_dir().join(format!("hrr-ingest-{}-{nonce}", std::process::id()));
        let root = fixture.join("book");
        let data_dir = fixture.join("data");
        fs::create_dir_all(&root).unwrap();
        let oversized = root.join("oversized.txt");
        fs::write(&oversized, "previous").unwrap();
        let chunker =
            Chunker::from_file(Path::new(DEFAULT_TOKENIZER_PATH), DEFAULT_MAX_TOKENS).unwrap();
        ingest_with_chunker(&root, "rust", "book", &data_dir, &chunker).unwrap();

        let connection = store::open(&data_dir).unwrap();
        let limit = connection
            .limit(rusqlite::limits::Limit::SQLITE_LIMIT_LENGTH)
            .unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(&oversized)
            .unwrap()
            .set_len(limit as u64 + 1)
            .unwrap();
        fs::write(root.join("valid.md"), "# Valid\n\nBody text.").unwrap();

        let report = ingest_with_chunker(&root, "rust", "book", &data_dir, &chunker).unwrap();
        let original: Vec<u8> = connection
            .query_row(
                "SELECT original FROM documents WHERE relative_path = 'oversized.txt'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        drop(connection);
        fs::remove_dir_all(fixture).unwrap();

        assert_eq!(report.added, 1);
        assert_eq!(
            report
                .failures
                .len(),
            1
        );
        assert_eq!(report.failures[0].relative_path, "oversized.txt");
        assert_eq!(original, b"previous");
    }
}
