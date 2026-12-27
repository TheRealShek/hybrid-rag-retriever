use std::num::NonZeroUsize;
use std::path::Path;

use super::embedding::MODEL_BLAKE3;
use super::{
    BgePassageEncoder, EmbeddingError, VectorDocument, VectorError, VectorIndex, VectorOccurrence,
    WriteDocument,
};
use crate::{
    DEFAULT_TOKENIZER_BLAKE3, corpus,
    ingest::{CachedDocScaffolding, assemble_index_text},
};

const BATCH_SIZE: NonZeroUsize = NonZeroUsize::new(16).unwrap();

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
        encoder: &mut BgePassageEncoder,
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
        encoder: &mut BgePassageEncoder,
        batch_size: NonZeroUsize,
    ) -> Result<(), VectorBuildError> {
        let batch_size = batch_size.get();
        Self::create_snapshot(directory, |write| {
            let mut connection = corpus::open_for_read(data_dir)?;
            let transaction = connection.transaction()?;
            let fingerprint = Self::fingerprint_corpus(&transaction)?;
            let mut batch = Vec::with_capacity(batch_size);
            let mut scaffolding_cache = CachedDocScaffolding::default();

            corpus::visit_chunks(&transaction, |chunk| {
                let location = chunk.location;
                let canonical_body =
                    scaffolding_cache.canonical_body(&location, chunk.original, chunk.text);
                let text = assemble_index_text(
                    &chunk.context_prefix,
                    chunk
                        .code_language
                        .as_deref(),
                    &canonical_body,
                );
                batch.push((
                    VectorOccurrence {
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
                ));
                if batch.len() == batch_size {
                    write_batch(encoder, &mut batch, write)?;
                }
                Ok::<_, VectorBuildError>(())
            })?;

            write_batch(encoder, &mut batch, write)?;
            Ok(Some(fingerprint))
        })
    }
}

fn write_batch(
    encoder: &mut BgePassageEncoder,
    batch: &mut Vec<(VectorOccurrence, String)>,
    write: &mut WriteDocument<'_>,
) -> Result<(), VectorBuildError> {
    let passages: Vec<_> = batch
        .iter()
        .map(|(_, text)| text.as_str())
        .collect();
    let embeddings = encoder.embed_passages(&passages)?;
    for ((occurrence, _), embedding) in batch
        .drain(..)
        .zip(embeddings)
    {
        write(VectorDocument {
            occurrence,
            embedding,
        })?;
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
            .map(|detail| VectorPassageDetail {
                text: detail.text,
                heading_path_json: detail.heading_path_json,
                context_prefix: detail.context_prefix,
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
            "hrr-vector-v2",
            MODEL_BLAKE3,
            DEFAULT_TOKENIZER_BLAKE3,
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
