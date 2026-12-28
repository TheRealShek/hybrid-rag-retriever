use std::num::NonZeroUsize;
use std::path::Path;

use rusqlite::{OptionalExtension, params};

use super::embedding::{MODEL_BLAKE3, QUERY_INSTRUCTION, TOKENIZER_BLAKE3, WEIGHTS_BLAKE3};
use super::{
    EmbeddingError, QwenPassageEncoder, VectorError, VectorIndex, VectorOccurrence, WriteDocument,
};
use crate::{
    corpus,
    ingest::{CachedDocScaffolding, assemble_index_text},
};

const BATCH_SIZE: NonZeroUsize = NonZeroUsize::new(8).unwrap();

/// Errors from building a vector snapshot from an ingested corpus.
#[derive(Debug, thiserror::Error)]
pub enum VectorBuildError {
    #[error("reading corpus chunks: {0}")]
    Corpus(#[from] corpus::CorpusReadError),
    #[error("embedding corpus chunks: {0}")]
    Embedding(#[from] EmbeddingError),
    #[error(transparent)]
    Storage(#[from] VectorError),
}

impl From<rusqlite::Error> for VectorBuildError {
    fn from(error: rusqlite::Error) -> Self {
        Self::Corpus(error.into())
    }
}

impl VectorIndex {
    /// Build a fresh vector snapshot from one read snapshot of the ingested corpus.
    ///
    /// Embeds passages with their stored context in bounded batches. The
    /// caller supplies a new output directory and can reopen it with [Self::open].
    /// Build while ingestion is idle because the read transaction spans inference.
    /// Resolve hits against the same corpus revision used for the build.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory exists or if reading, embedding, or
    /// writing fails. A failed build cleans up the new directory when possible.
    pub fn build_from_sqlite(
        data_dir: &Path,
        directory: &Path,
        encoder: &mut QwenPassageEncoder,
    ) -> Result<(), VectorBuildError> {
        Self::build_from_sqlite_with_batch_size(data_dir, directory, encoder, BATCH_SIZE)
    }

    /// Build a fresh snapshot with a caller-selected maximum passage batch size.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [Self::build_from_sqlite].
    pub fn build_from_sqlite_with_batch_size(
        data_dir: &Path,
        directory: &Path,
        encoder: &mut QwenPassageEncoder,
        batch_size: NonZeroUsize,
    ) -> Result<(), VectorBuildError> {
        let batch_size = batch_size.get();
        Self::create_snapshot(directory, |write| {
            let mut connection = corpus::open_for_read(data_dir)?;
            let transaction = connection.transaction()?;
            let fingerprint = Self::fingerprint_corpus(&transaction)?;
            let window_size = batch_size
                .saturating_mul(16)
                .min(1024);
            let mut batch = Vec::with_capacity(window_size);
            let mut scaffolding_cache = CachedDocScaffolding::default();

            let has_questions: bool = transaction.query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type='table' AND name='chunk_questions')",
                [], |row| row.get(0),
            )?;
            let mut lookup = has_questions.then(|| transaction.prepare(
                "SELECT beginner, technical, practical FROM chunk_questions
                 WHERE tenant_id=?1 AND source_id=?2 AND relative_path=?3 AND revision=?4 AND chunk_index=?5"
            )).transpose()?;

            corpus::visit_chunks(&transaction, |chunk| {
                let location = chunk.location;
                let questions = match &mut lookup {
                    Some(statement) => statement
                        .query_row(
                            params![
                                location.tenant_id,
                                location.source_id,
                                location.relative_path,
                                location.revision,
                                chunk.chunk_index as i64
                            ],
                            |row| Ok([row.get(0)?, row.get(1)?, row.get(2)?]),
                        )
                        .optional()?,
                    None => None,
                };
                let canonical_body =
                    scaffolding_cache.canonical_body(&location, chunk.original, chunk.text);
                let text = assemble_index_text(
                    vector_prefix(&chunk.context_prefix, questions.is_some()),
                    chunk
                        .code_language
                        .as_deref(),
                    &canonical_body,
                );
                batch.push(PendingPassage {
                    occurrence: VectorOccurrence {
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
                        start_byte: location.start_byte,
                        end_byte: location.end_byte,
                    },
                    text,
                    questions,
                });
                if batch.len() == window_size {
                    write_window(encoder, &mut batch, batch_size, write)?;
                }
                Ok::<_, VectorBuildError>(())
            })?;

            write_window(encoder, &mut batch, batch_size, write)?;
            Ok(Some(fingerprint))
        })
    }
}

fn vector_prefix(prefix: &str, has_questions: bool) -> &str {
    if has_questions {
        prefix
            .split_once('\n')
            .map_or("", |(_, headings)| headings)
    } else {
        prefix
    }
}

struct PendingPassage {
    occurrence: VectorOccurrence,
    text: String,
    questions: Option<[String; 3]>,
}

/// Batch similar lengths together, then restore contiguous passage/question groups on disk.
fn write_window(
    encoder: &mut QwenPassageEncoder,
    window: &mut Vec<PendingPassage>,
    batch_size: usize,
    write: &mut WriteDocument<'_>,
) -> Result<(), VectorBuildError> {
    let mut inputs = Vec::new();
    for passage in window.iter() {
        inputs.push(
            passage
                .text
                .as_str(),
        );
        if let Some(questions) = &passage.questions {
            inputs.extend(
                questions
                    .iter()
                    .map(String::as_str),
            );
        }
    }

    let mut order: Vec<_> = (0..inputs.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(inputs[i].len()));
    let mut embeddings = vec![[0.0; super::EMBEDDING_DIMENSIONS]; inputs.len()];
    for indices in order.chunks(batch_size) {
        let texts: Vec<_> = indices
            .iter()
            .map(|&i| inputs[i])
            .collect();
        for (&index, vector) in indices
            .iter()
            .zip(encoder.embed_passages(&texts)?)
        {
            embeddings[index] = vector;
        }
    }

    // Restore the occurrence order before writing each contiguous group.
    let mut remaining = embeddings.as_slice();
    for passage in window.drain(..) {
        let count = if passage
            .questions
            .is_some()
        {
            4
        } else {
            1
        };
        let (group, rest) = remaining.split_at(count);
        write(
            passage.occurrence,
            passage
                .questions
                .as_ref(),
            group,
        )?;
        remaining = rest;
    }
    Ok(())
}

/// Errors from resolving vector hits against their source corpus.
#[derive(Debug, thiserror::Error)]
pub enum VectorCorpusError {
    #[error("vector snapshot does not match this corpus and encoder; build a fresh snapshot")]
    StaleSnapshot,
    #[error("reading corpus chunks: {0}")]
    Corpus(#[from] corpus::CorpusReadError),
}

/// Original passage text and corpus context metadata for one vector hit, loaded only for `--explain`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorPassageDetail {
    pub text: String,
    pub heading_path_json: String,
    pub context_prefix: String,
    pub code_language: Option<String>,
    pub token_count: usize,
}

impl VectorIndex {
    /// Resolve vector hits against the same corpus version used to build this index.
    ///
    /// # Errors
    ///
    /// Returns an error if the snapshot is stale or unbound, or a passage cannot be read.
    pub fn load_corpus_passages(
        &self,
        data_dir: &Path,
        hits: &[super::VectorHit<'_>],
    ) -> Result<Vec<String>, VectorCorpusError> {
        let mut connection =
            corpus::open_for_read(data_dir).map_err(corpus::CorpusReadError::from)?;
        let transaction = connection
            .transaction()
            .map_err(corpus::CorpusReadError::from)?;
        let fingerprint =
            Self::fingerprint_corpus(&transaction).map_err(corpus::CorpusReadError::from)?;
        self.verify_fingerprint(&fingerprint)?;

        Ok(corpus::load_chunk_texts_from(
            &transaction,
            hits.iter()
                .map(|hit| {
                    hit.occurrence
                        .borrowed()
                }),
        )?)
    }

    /// Resolve vector hits together with stored heading/context metadata in a single
    /// verified read transaction.
    ///
    /// # Errors
    ///
    /// Returns an error if the snapshot is stale or unbound, or a passage or its chunk
    /// metadata cannot be read.
    pub fn load_corpus_details(
        &self,
        data_dir: &Path,
        hits: &[super::VectorHit<'_>],
    ) -> Result<Vec<VectorPassageDetail>, VectorCorpusError> {
        let mut connection =
            corpus::open_for_read(data_dir).map_err(corpus::CorpusReadError::from)?;
        let transaction = connection
            .transaction()
            .map_err(corpus::CorpusReadError::from)?;
        let fingerprint =
            Self::fingerprint_corpus(&transaction).map_err(corpus::CorpusReadError::from)?;
        self.verify_fingerprint(&fingerprint)?;

        let details = corpus::load_chunk_details_from(
            &transaction,
            hits.iter()
                .map(|hit| {
                    hit.occurrence
                        .borrowed()
                }),
        )?;
        Ok(details
            .into_iter()
            .zip(hits)
            .map(|(detail, hit)| VectorPassageDetail {
                text: detail.text,
                heading_path_json: detail.heading_path_json,
                context_prefix: vector_prefix(&detail.context_prefix, hit.has_questions).to_owned(),
                code_language: detail.code_language,
                token_count: detail.token_count,
            })
            .collect())
    }

    pub(crate) fn verify_fingerprint(&self, fingerprint: &str) -> Result<(), VectorCorpusError> {
        if self
            .snapshot_fingerprint
            .as_deref()
            == Some(fingerprint)
        {
            Ok(())
        } else {
            Err(VectorCorpusError::StaleSnapshot)
        }
    }

    /// Bind a snapshot to its corpus and embedding space. Bump the version when
    /// passage or query preprocessing changes incompatibly.
    pub(crate) fn fingerprint_corpus(
        connection: &rusqlite::Connection,
    ) -> rusqlite::Result<String> {
        let corpus = corpus::vector_fingerprint(connection)?;
        let mut hasher = blake3::Hasher::new();
        for part in [
            "hrr-vector-v3",
            MODEL_BLAKE3,
            WEIGHTS_BLAKE3,
            TOKENIZER_BLAKE3,
            QUERY_INSTRUCTION,
            &corpus,
        ] {
            hasher.update(part.as_bytes());
        }
        Ok(hasher
            .finalize()
            .to_hex()
            .to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::vector_prefix;

    #[test]
    fn only_question_enriched_vectors_drop_the_label() {
        assert_eq!(
            vector_prefix("label\nBook > Chapter", true),
            "Book > Chapter"
        );
        assert_eq!(vector_prefix("label", true), "");
        assert_eq!(
            vector_prefix("label\nBook > Chapter", false),
            "label\nBook > Chapter"
        );
    }
}
