use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

use crate::DEFAULT_TOKENIZER_BLAKE3;

const MODEL_BLAKE3: &str = "a85e4bee6a35baf214890310353795aa2bd220484d6237db953e841d7b10cb20";
const MAX_INPUT_TOKENS: usize = 512;
const EMBEDDING_DIMENSIONS: usize = 384;

/// Failure while loading or running the pinned BGE passage encoder.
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
    #[error("passage has {count} tokens with special tokens, exceeding {MAX_INPUT_TOKENS}")]
    InputTooLong { count: usize },
    #[error("expected last_hidden_state with shape [1, {token_count}, {EMBEDDING_DIMENSIONS}]")]
    OutputShape { token_count: usize },
    #[error("embedding has a zero or non-finite norm")]
    InvalidNorm,
}

/// Single-passage CPU encoder for the pinned BGE-small-en-v1.5 ONNX export.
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
        let encoding = self
            .tokenizer
            .encode(passage, true)
            .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))?;
        let token_count = encoding.len();
        if token_count > MAX_INPUT_TOKENS {
            return Err(EmbeddingError::InputTooLong { count: token_count });
        }

        let make_tensor = |values: &[u32]| {
            let values: Vec<i64> = values
                .iter()
                .copied()
                .map(i64::from)
                .collect();
            Tensor::from_array(([1, token_count], values))
        };
        let outputs = self
            .session
            .run(ort::inputs! {
                "input_ids" => make_tensor(encoding.get_ids())?,
                "attention_mask" => make_tensor(encoding.get_attention_mask())?,
                "token_type_ids" => make_tensor(encoding.get_type_ids())?,
            })?;

        let shape_error = || EmbeddingError::OutputShape { token_count };
        let hidden_state = outputs
            .get("last_hidden_state")
            .ok_or_else(shape_error)?;
        let (shape, values) = hidden_state.try_extract_tensor::<f32>()?;
        if **shape != [1, token_count as i64, EMBEDDING_DIMENSIONS as i64] {
            return Err(shape_error());
        }

        let first_token = values
            .first_chunk::<EMBEDDING_DIMENSIONS>()
            .ok_or_else(shape_error)?;
        normalize(first_token)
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
