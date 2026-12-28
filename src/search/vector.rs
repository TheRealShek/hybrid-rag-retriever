#[cfg(feature = "embeddings")]
mod build;
#[cfg(feature = "embeddings")]
pub(super) mod embedding;

#[cfg(feature = "embeddings")]
pub use build::{VectorBuildError, VectorCorpusError, VectorPassageDetail};
#[cfg(feature = "embeddings")]
pub use embedding::{EmbeddingDevice, EmbeddingError, QwenPassageEncoder};

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

#[cfg(feature = "embeddings")]
use rusqlite::OptionalExtension;
use rusqlite::{Connection, OpenFlags, params};

use super::{DEFAULT_CANDIDATE_LIMIT, compare_ranked_hits};
use crate::corpus::ChunkLocation;

/// Width of the normalized Qwen3-Embedding-0.6B output.
pub const EMBEDDING_DIMENSIONS: usize = 1024;
const ROW_BYTES: usize = EMBEDDING_DIMENSIONS * size_of::<f32>();
const MAPPING_FILE: &str = "vector-map.sqlite3";
const VECTORS_FILE: &str = "vectors.f32";
const SCHEMA: &str = "
    CREATE TABLE occurrences (
        tenant_id TEXT NOT NULL,
        source_id TEXT NOT NULL,
        relative_path TEXT NOT NULL,
        revision BLOB NOT NULL CHECK (length(revision) = 32),
        start_byte INTEGER NOT NULL CHECK (start_byte >= 0),
        end_byte INTEGER NOT NULL CHECK (end_byte > start_byte),
        vector_row INTEGER NOT NULL CHECK (vector_row >= 0),
        questions_json TEXT,
        PRIMARY KEY (tenant_id, source_id, relative_path, revision, start_byte, end_byte)
    ) STRICT;";

/// Corpus location used as the identity of a vector search hit.
pub type VectorOccurrence = ChunkLocation;

/// One occurrence and its unit-length embedding to store.
pub struct VectorDocument {
    pub occurrence: VectorOccurrence,
    pub embedding: [f32; EMBEDDING_DIMENSIONS],
}

/// A matching occurrence and its cosine similarity to the query vector.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorHit<'a> {
    pub occurrence: &'a VectorOccurrence,
    pub score: f32,
    /// Generated question that won the match, or None for the original passage.
    pub matched_question: Option<&'a str>,
    pub(super) has_questions: bool,
}

/// Errors from storing, opening or searching an exact vector index.
#[derive(Debug, thiserror::Error)]
pub enum VectorError {
    #[error("vector index I/O: {0}")]
    Io(#[from] io::Error),
    #[error("vector occurrence mapping: {0}")]
    Database(#[from] rusqlite::Error),
    #[error("invalid vector occurrence")]
    InvalidOccurrence,
    #[error("expected a finite unit-length vector")]
    InvalidVector,
    #[error("invalid vector file or occurrence row mapping")]
    InvalidRow,
    #[error("vector search requires a tenant and nonblank source IDs")]
    InvalidScope,
}

struct RowReference {
    row_index: usize,
    questions: Option<Box<[String; 3]>>,
    occurrence: VectorOccurrence,
}

type Embedding = [f32; EMBEDDING_DIMENSIONS];
type WriteDocument<'a> =
    dyn FnMut(VectorOccurrence, Option<&[String; 3]>, &[Embedding]) -> Result<(), VectorError> + 'a;

type Sources = BTreeMap<String, Vec<RowReference>>;

/// A loaded vector snapshot with exact search over the requested tenant and sources.
pub struct VectorIndex {
    #[cfg(feature = "embeddings")]
    snapshot_fingerprint: Option<String>,
    vectors: Vec<[f32; EMBEDDING_DIMENSIONS]>,
    tenants: BTreeMap<String, Sources>,
}

impl VectorIndex {
    /// Write embeddings and their occurrence mapping in a fresh directory.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory exists, a document is invalid, or writing
    /// fails. A write failure cleans up the directory when possible.
    pub fn create(
        directory: &Path,
        documents: impl IntoIterator<Item = VectorDocument>,
    ) -> Result<(), VectorError> {
        Self::create_snapshot(directory, |write| {
            for document in documents {
                write(
                    document.occurrence,
                    None,
                    std::slice::from_ref(&document.embedding),
                )?;
            }
            Ok(None)
        })
    }

    fn create_snapshot<E: From<VectorError>>(
        directory: &Path,
        produce: impl FnOnce(&mut WriteDocument<'_>) -> Result<Option<String>, E>,
    ) -> Result<(), E> {
        fs::create_dir(directory).map_err(VectorError::from)?;
        let mapping_path = directory.join(MAPPING_FILE);
        let vectors_path = directory.join(VECTORS_FILE);
        let mut created_files = Vec::with_capacity(2);
        let result = (|| -> Result<(), E> {
            drop(File::create_new(&mapping_path).map_err(VectorError::from)?);
            created_files.push(&mapping_path);
            let vectors = File::create_new(&vectors_path).map_err(VectorError::from)?;
            created_files.push(&vectors_path);

            write_snapshot(&mapping_path, vectors, produce)
        })();
        result.inspect_err(|_| {
            for path in created_files {
                let _ = fs::remove_file(path);
            }
            let _ = fs::remove_dir(directory);
        })
    }

    /// Load and validate a persisted vector snapshot and its references.
    ///
    /// # Errors
    ///
    /// Returns an error for missing or inconsistent files, malformed records, or
    /// invalid vectors.
    pub fn open(directory: &Path) -> Result<Self, VectorError> {
        let connection = Connection::open_with_flags(
            directory.join(MAPPING_FILE),
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )?;
        #[cfg(feature = "embeddings")]
        let snapshot_fingerprint = {
            let has_fingerprint = connection.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'corpus_snapshot')",
            [],
            |row| row.get::<_, bool>(0),
        )?;
            if has_fingerprint {
                connection
                    .query_row(
                        "SELECT fingerprint FROM corpus_snapshot WHERE id = 1",
                        [],
                        |row| row.get(0),
                    )
                    .optional()?
            } else {
                None
            }
        };
        let has_questions: bool = connection.query_row(
            "SELECT EXISTS(SELECT 1 FROM pragma_table_info('occurrences') WHERE name='questions_json')",
            [], |row| row.get(0),
        )?;
        let column = if has_questions {
            "questions_json"
        } else {
            "NULL"
        };
        let mut statement = connection.prepare(&format!(
            "SELECT tenant_id, source_id, relative_path, revision, start_byte, end_byte, vector_row, {column}
             FROM occurrences ORDER BY vector_row"
        ))?;
        let mut rows = statement.query([])?;
        let mut file = BufReader::new(File::open(directory.join(VECTORS_FILE))?);
        let mut index = Self {
            #[cfg(feature = "embeddings")]
            snapshot_fingerprint,
            vectors: Vec::new(),
            tenants: BTreeMap::new(),
        };

        let mut last_group = None;
        while let Some(row) = rows.next()? {
            let occurrence = VectorOccurrence {
                tenant_id: row.get(0)?,
                source_id: row.get(1)?,
                relative_path: row.get(2)?,
                revision: row.get(3)?,
                start_byte: read_offset(row, 4)?,
                end_byte: read_offset(row, 5)?,
            };
            validate_occurrence(&occurrence)?;
            let row_index = read_offset(row, 6)?;
            let questions: Option<Box<[String; 3]>> = row
                .get::<_, Option<String>>(7)?
                .map(|raw| serde_json::from_str(&raw).map_err(|_| VectorError::InvalidRow))
                .transpose()?;
            if questions
                .as_deref()
                .is_some_and(|q| !crate::ingest::valid_questions(q))
            {
                return Err(VectorError::InvalidRow);
            }
            let count = if questions.is_some() { 4 } else { 1 };
            if row_index
                == index
                    .vectors
                    .len()
            {
                for _ in 0..count {
                    index
                        .vectors
                        .push(read_vector(&mut file)?);
                }
                last_group = Some((row_index, questions.clone()));
            } else if !matches!(&last_group, Some((start, previous)) if *start == row_index && previous == &questions)
            {
                return Err(VectorError::InvalidRow);
            }

            index
                .tenants
                .entry(
                    occurrence
                        .tenant_id
                        .clone(),
                )
                .or_default()
                .entry(
                    occurrence
                        .source_id
                        .clone(),
                )
                .or_default()
                .push(RowReference {
                    row_index,
                    questions,
                    occurrence,
                });
        }

        if file.read(&mut [0])? != 0 {
            return Err(VectorError::InvalidRow);
        }

        Ok(index)
    }

    /// Return up to 50 matches, best first. An empty source slice selects all
    /// sources within the tenant.
    ///
    /// # Errors
    ///
    /// Returns an error if the scope has blank IDs or the query is not a finite,
    /// unit-length vector.
    pub fn search(
        &self,
        query: &[f32; EMBEDDING_DIMENSIONS],
        tenant: &str,
        sources: &[&str],
    ) -> Result<Vec<VectorHit<'_>>, VectorError> {
        self.search_with_limit(query, tenant, sources, DEFAULT_CANDIDATE_LIMIT)
    }

    pub(crate) fn search_with_limit(
        &self,
        query: &[f32; EMBEDDING_DIMENSIONS],
        tenant: &str,
        sources: &[&str],
        limit: usize,
    ) -> Result<Vec<VectorHit<'_>>, VectorError> {
        if tenant
            .trim()
            .is_empty()
            || sources
                .iter()
                .any(|source| {
                    source
                        .trim()
                        .is_empty()
                })
        {
            return Err(VectorError::InvalidScope);
        }

        validate_vector(query)?;
        let Some(tenant_sources) = self
            .tenants
            .get(tenant)
        else {
            return Ok(Vec::new());
        };

        let mut best = BinaryHeap::with_capacity(limit);
        for (source, references) in tenant_sources {
            if !sources.is_empty() && !sources.contains(&source.as_str()) {
                continue;
            }

            for reference in references {
                let similarity = |row: usize| -> f64 {
                    self.vectors[row]
                        .iter()
                        .zip(query)
                        .map(|(&value, &query_value)| f64::from(value) * f64::from(query_value))
                        .sum()
                };
                let mut score = similarity(reference.row_index);
                let mut matched_question = None;
                if let Some(questions) = &reference.questions {
                    for (offset, question) in questions
                        .iter()
                        .enumerate()
                    {
                        let candidate = similarity(reference.row_index + offset + 1);
                        if candidate > score {
                            score = candidate;
                            matched_question = Some(question.as_str());
                        }
                    }
                }
                let candidate = Ranked(VectorHit {
                    score: (score as f32).clamp(-1.0, 1.0),
                    occurrence: &reference.occurrence,
                    matched_question,
                    has_questions: reference
                        .questions
                        .is_some(),
                });
                if best.len() < limit {
                    best.push(candidate);
                } else if let Some(mut worst) = best.peek_mut()
                    && candidate < *worst
                {
                    *worst = candidate;
                }
            }
        }

        Ok(best
            .into_sorted_vec()
            .into_iter()
            .map(|ranked| ranked.0)
            .collect())
    }
}

fn write_snapshot<E: From<VectorError>>(
    mapping_path: &Path,
    vectors: File,
    produce: impl FnOnce(&mut WriteDocument<'_>) -> Result<Option<String>, E>,
) -> Result<(), E> {
    let mut connection = Connection::open_with_flags(
        mapping_path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )
    .map_err(VectorError::from)?;
    let transaction = connection
        .transaction()
        .map_err(VectorError::from)?;
    transaction
        .execute_batch(SCHEMA)
        .map_err(VectorError::from)?;
    let mut file = BufWriter::new(vectors);

    let fingerprint = {
        let mut insert = transaction
            .prepare("INSERT INTO occurrences VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)")
            .map_err(VectorError::from)?;
        let mut row_index = 0;
        produce(&mut |occurrence, questions, embeddings| {
            if embeddings.len() != if questions.is_some() { 4 } else { 1 } {
                return Err(VectorError::InvalidRow);
            }
            let questions_json = questions
                .map(serde_json::to_string)
                .transpose()
                .map_err(|_| VectorError::InvalidRow)?;
            validate_occurrence(&occurrence)?;
            insert.execute(params![
                occurrence.tenant_id,
                occurrence.source_id,
                occurrence.relative_path,
                occurrence.revision,
                sqlite_offset(occurrence.start_byte)?,
                sqlite_offset(occurrence.end_byte)?,
                sqlite_offset(row_index)?,
                questions_json,
            ])?;
            for embedding in embeddings {
                validate_vector(embedding)?;
                for value in embedding {
                    file.write_all(&value.to_le_bytes())?;
                }
                row_index += 1;
            }
            Ok(())
        })?
    };
    if let Some(fingerprint) = fingerprint {
        transaction
            .execute_batch(
                "CREATE TABLE corpus_snapshot (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                fingerprint TEXT NOT NULL
            ) STRICT",
            )
            .map_err(VectorError::from)?;
        transaction
            .execute("INSERT INTO corpus_snapshot VALUES (1, ?1)", [fingerprint])
            .map_err(VectorError::from)?;
    }

    // A reader can see the mapping only after the complete vector file is on disk.
    file.flush()
        .map_err(VectorError::from)?;
    file.get_ref()
        .sync_all()
        .map_err(VectorError::from)?;
    transaction
        .commit()
        .map_err(VectorError::from)?;
    Ok(())
}

fn sqlite_offset(offset: usize) -> Result<i64, VectorError> {
    i64::try_from(offset).map_err(|_| VectorError::InvalidRow)
}

fn read_offset(row: &rusqlite::Row<'_>, column: usize) -> Result<usize, VectorError> {
    usize::try_from(row.get::<_, i64>(column)?).map_err(|_| VectorError::InvalidRow)
}

/// Read exactly one little-endian row, rejecting truncated rows and invalid vectors.
fn read_vector(file: &mut impl Read) -> Result<[f32; EMBEDDING_DIMENSIONS], VectorError> {
    let mut bytes = [0; ROW_BYTES];
    file.read_exact(&mut bytes)
        .map_err(|error| {
            if error.kind() == io::ErrorKind::UnexpectedEof {
                VectorError::InvalidRow
            } else {
                error.into()
            }
        })?;

    let mut vector = [0.0; EMBEDDING_DIMENSIONS];
    for (value, bytes) in vector
        .iter_mut()
        .zip(
            bytes
                .as_chunks::<4>()
                .0,
        )
    {
        *value = f32::from_le_bytes(*bytes);
    }
    validate_vector(&vector)?;
    Ok(vector)
}

fn validate_vector(vector: &[f32; EMBEDDING_DIMENSIONS]) -> Result<(), VectorError> {
    let norm_squared: f64 = vector
        .iter()
        .map(|&value| f64::from(value).powi(2))
        .sum();
    if (norm_squared - 1.0).abs() <= 1e-5 {
        Ok(())
    } else {
        Err(VectorError::InvalidVector)
    }
}

fn validate_occurrence(occurrence: &VectorOccurrence) -> Result<(), VectorError> {
    if occurrence
        .tenant_id
        .trim()
        .is_empty()
        || occurrence
            .source_id
            .trim()
            .is_empty()
        || occurrence
            .relative_path
            .is_empty()
        || occurrence.start_byte >= occurrence.end_byte
    {
        return Err(VectorError::InvalidOccurrence);
    }

    Ok(())
}

/// The heap keeps its worst retained match at the root.
struct Ranked<'a>(VectorHit<'a>);

impl Ord for Ranked<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        fn key<'a>(hit: &VectorHit<'a>) -> (f32, &'a str, &'a str, usize, usize) {
            let occurrence = hit.occurrence;
            (
                hit.score,
                occurrence
                    .source_id
                    .as_str(),
                occurrence
                    .relative_path
                    .as_str(),
                occurrence.start_byte,
                occurrence.end_byte,
            )
        }

        compare_ranked_hits(key(&self.0), key(&other.0)).then_with(|| {
            self.0
                .occurrence
                .revision
                .cmp(
                    &other
                        .0
                        .occurrence
                        .revision,
                )
        })
    }
}

impl PartialOrd for Ranked<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Ranked<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Ranked<'_> {}
