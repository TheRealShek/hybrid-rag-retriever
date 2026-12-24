use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use ort::session::Session;
use ort::value::Tensor;
use tokenizers::utils::padding::pad_encodings;
use tokenizers::{Encoding, PaddingParams, Tokenizer};

use super::EMBEDDING_DIMENSIONS;
use crate::DEFAULT_TOKENIZER_BLAKE3;

pub(super) const MODEL_BLAKE3: &str =
    "a85e4bee6a35baf214890310353795aa2bd220484d6237db953e841d7b10cb20";
const MAX_INPUT_TOKENS: usize = 512;
const QUERY_INSTRUCTION: &str = "Represent this sentence for searching relevant passages: ";

/// Failure while loading or running the pinned BGE encoder.
#[derive(Debug, thiserror::Error)]
pub enum EmbeddingError {
    #[error("could not read embedding artifact {path}")]
    ArtifactIo {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("embedding artifact {path} has BLAKE3 {actual}, expected {expected}")]
    DigestMismatch {
        path: PathBuf,
        actual: String,
        expected: &'static str,
    },
    #[error("embedding tokenizer: {0}")]
    Tokenizer(String),
    #[error("could not load ONNX Runtime: {0}")]
    RuntimeLoad(#[from] ort::LoadDynamicError),
    #[error("ONNX Runtime: {0}")]
    Runtime(#[from] ort::Error),
    #[error("embedding input has {count} tokens, exceeding {MAX_INPUT_TOKENS}")]
    InputTooLong { count: usize },
    #[error("unexpected last_hidden_state for sequence length {token_count}")]
    OutputShape { token_count: usize },
    #[error("embedding has a zero or non-finite norm")]
    InvalidNorm,
}

/// CPU passage and query encoder for the pinned BGE-small-en-v1.5 ONNX export.
pub struct BgePassageEncoder {
    tokenizer: Tokenizer,
    session: Session,
}

impl BgePassageEncoder {
    /// Verify the local model and tokenizer, then open a CPU inference session.
    ///
    /// Set `ORT_DYLIB_PATH` to use a specific ONNX Runtime library. Otherwise the
    /// loader looks for `libonnxruntime.so`. ONNX Runtime is loaded once per process.
    ///
    /// # Errors
    ///
    /// Returns an error if the artifacts cannot be read, fail digest verification,
    /// or cannot be loaded into the tokenizer or ONNX Runtime.
    pub fn new(model_path: &Path, tokenizer_path: &Path) -> Result<Self, EmbeddingError> {
        let tokenizer_bytes = read_pinned(tokenizer_path, DEFAULT_TOKENIZER_BLAKE3)?;
        let mut tokenizer = Tokenizer::from_bytes(&tokenizer_bytes)
            .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))?;
        tokenizer
            .with_truncation(None)
            .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))?;
        tokenizer.with_padding(None);

        let model_bytes = read_pinned(model_path, MODEL_BLAKE3)?;
        let runtime_path = std::env::var_os("ORT_DYLIB_PATH")
            .filter(|path| !path.is_empty())
            .unwrap_or_else(|| "libonnxruntime.so".into());
        let environment = ort::init_from(runtime_path)?.build()?;
        let session = Session::builder(&environment)?.commit_from_memory(&model_bytes)?;

        Ok(Self { tokenizer, session })
    }

    /// Encode one passage as a 384-element unit-length vector.
    ///
    /// # Errors
    ///
    /// Returns an error if tokenization fails, the passage exceeds 512 tokens
    /// including special tokens, or inference fails or produces an invalid vector.
    pub fn embed_passage(
        &mut self,
        passage: &str,
    ) -> Result<[f32; EMBEDDING_DIMENSIONS], EmbeddingError> {
        self.embed_one(passage)
    }

    /// Encode a batch of passages in input order, padding to the longest passage.
    ///
    /// An empty batch returns an empty vector.
    ///
    /// # Errors
    ///
    /// Returns an error if any passage exceeds 512 tokens including special
    /// tokens, tokenization fails, or inference fails or produces an invalid vector.
    pub fn embed_passages(
        &mut self,
        passages: &[&str],
    ) -> Result<Vec<[f32; EMBEDDING_DIMENSIONS]>, EmbeddingError> {
        if passages.is_empty() {
            return Ok(Vec::new());
        }

        let mut encodings = passages
            .iter()
            .map(|passage| self.encode_input(passage))
            .collect::<Result<Vec<_>, _>>()?;
        // BGE's BERT tokenizer uses right padding with [PAD] and type ID 0.
        pad_encodings(&mut encodings, &PaddingParams::default())
            .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))?;

        self.embed_encodings(&encodings)
    }

    /// Encode one query with the BGE English retrieval instruction.
    ///
    /// # Errors
    ///
    /// Returns an error if the query exceeds 512 tokens including the instruction
    /// and special tokens, tokenization fails, or inference fails or produces an
    /// invalid vector.
    pub fn embed_query(
        &mut self,
        query: &str,
    ) -> Result<[f32; EMBEDDING_DIMENSIONS], EmbeddingError> {
        self.embed_one(&format!("{QUERY_INSTRUCTION}{query}"))
    }

    fn embed_one(&mut self, text: &str) -> Result<[f32; EMBEDDING_DIMENSIONS], EmbeddingError> {
        let encoding = self.encode_input(text)?;
        let token_count = encoding.len();
        self.embed_encodings(&[encoding])?
            .pop()
            .ok_or(EmbeddingError::OutputShape { token_count })
    }

    fn encode_input(&self, text: &str) -> Result<Encoding, EmbeddingError> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))?;
        let token_count = encoding.len();
        if token_count > MAX_INPUT_TOKENS {
            return Err(EmbeddingError::InputTooLong { count: token_count });
        }

        Ok(encoding)
    }

    /// Run ONNX over nonempty encodings of equal length, including any padding.
    fn embed_encodings(
        &mut self,
        encodings: &[Encoding],
    ) -> Result<Vec<[f32; EMBEDDING_DIMENSIONS]>, EmbeddingError> {
        let batch_size = encodings.len();
        let token_count = encodings[0].len();

        // The ONNX inputs store one contiguous row per passage, including padding.
        let make_tensor = |field: fn(&Encoding) -> &[u32]| {
            let mut values = Vec::with_capacity(batch_size * token_count);
            for encoding in encodings {
                values.extend(
                    field(encoding)
                        .iter()
                        .copied()
                        .map(i64::from),
                );
            }
            Tensor::from_array(([batch_size, token_count], values))
        };

        let outputs = self
            .session
            .run(ort::inputs! {
                "input_ids" => make_tensor(Encoding::get_ids)?,
                "attention_mask" => make_tensor(Encoding::get_attention_mask)?,
                "token_type_ids" => make_tensor(Encoding::get_type_ids)?,
            })?;

        let shape_error = || EmbeddingError::OutputShape { token_count };
        let hidden_state = outputs
            .get("last_hidden_state")
            .ok_or_else(shape_error)?;
        let (shape, values) = hidden_state.try_extract_tensor::<f32>()?;
        if **shape
            != [
                batch_size as i64,
                token_count as i64,
                EMBEDDING_DIMENSIONS as i64,
            ]
        {
            return Err(shape_error());
        }

        // Each output row starts with the CLS vector, followed by every other token.
        values
            .chunks_exact(token_count * EMBEDDING_DIMENSIONS)
            .map(|passage| {
                let first_token = passage
                    .first_chunk::<EMBEDDING_DIMENSIONS>()
                    .ok_or_else(shape_error)?;
                normalize(first_token)
            })
            .collect()
    }
}

/// Return the verified bytes so the caller loads the same content that was hashed.
fn read_pinned(path: &Path, expected: &'static str) -> Result<Vec<u8>, EmbeddingError> {
    let bytes = fs::read(path).map_err(|source| EmbeddingError::ArtifactIo {
        path: path.to_owned(),
        source,
    })?;
    let actual = blake3::hash(&bytes).to_hex();
    if actual.as_str() != expected {
        return Err(EmbeddingError::DigestMismatch {
            path: path.to_owned(),
            actual: actual.to_string(),
            expected,
        });
    }

    Ok(bytes)
}

fn normalize(
    vector: &[f32; EMBEDDING_DIMENSIONS],
) -> Result<[f32; EMBEDDING_DIMENSIONS], EmbeddingError> {
    let norm = vector
        .iter()
        .map(|&value| f64::from(value).powi(2))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err(EmbeddingError::InvalidNorm);
    }

    Ok(vector.map(|value| (f64::from(value) / norm) as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_and_non_finite_norms() {
        for invalid in [0.0, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                normalize(&[invalid; EMBEDDING_DIMENSIONS]),
                Err(EmbeddingError::InvalidNorm)
            ));
        }
    }
}
