pub(in crate::search) mod device;

pub use device::EmbeddingDevice;

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::utils::padding::pad_encodings;
use tokenizers::{Encoding, PaddingParams, Tokenizer};

use super::EMBEDDING_DIMENSIONS;

use device::{Placement, cpu_session, cuda_out_of_memory, cuda_session, environment};

pub(super) const MODEL_BLAKE3: &str =
    "f14aaf76dceed340247626caef6ca690d569aca28537a2aa31401e58594f4792";
pub(super) const TOKENIZER_BLAKE3: &str =
    "a3017f88114f37eeff338619e99f16ba9ba3127a4b0d110617bc56f9dc50899a";
pub(super) const WEIGHTS_BLAKE3: &str =
    "1dfbb96405414c200a9e05c0f4a8b29f0233978f9355a9c9b9348cf122dbcab4";
const MAX_INPUT_TOKENS: usize = 1024;
pub(super) const QUERY_INSTRUCTION: &str =
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:";

/// Failure while loading or running the pinned Qwen3 encoder.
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
    #[error("CUDA inference unavailable: {0}")]
    CudaUnavailable(String),
    #[error("could not write or read the ONNX warm-up profile: {0}")]
    ProfileIo(#[source] io::Error),
    #[error("invalid ONNX warm-up profile: {0}")]
    ProfileFormat(#[source] serde_json::Error),
    #[error("embedding input has {count} tokens, exceeding {MAX_INPUT_TOKENS}")]
    InputTooLong { count: usize },
    #[error("unexpected pooled output for sequence length {token_count}")]
    OutputShape { token_count: usize },
    #[error("expected one finite Nemotron logit per query and passage")]
    InvalidLogits,
    #[error("embedding has a zero or non-finite norm")]
    InvalidNorm,
}

/// Passage and query encoder for the pinned Qwen3-Embedding-0.6B ONNX export.
pub struct QwenPassageEncoder {
    tokenizer: Tokenizer,
    session: Session,
    environment: Environment,
    placement: Placement,
    cuda_batch_limit: usize,
    cuda_encoded: bool,
    // CPU fallback rechecks both artifacts before opening a new session.
    fallback_model: Option<PathBuf>,
    fallback_warning: Option<String>,
}

impl QwenPassageEncoder {
    /// Verify the local model and tokenizer, then open a CPU inference session.
    ///
    /// Set `ORT_DYLIB_PATH` to use a specific ONNX Runtime library. Otherwise the
    /// loader looks for `libonnxruntime.so`. ONNX Runtime is loaded once per process.
    ///
    /// # Errors
    ///
    /// Returns an error if the artifacts cannot be read, fail digest verification,
    /// or cannot be loaded into the tokenizer or ONNX Runtime.
    pub fn new(model_path: &Path) -> Result<Self, EmbeddingError> {
        Self::with_device(model_path, EmbeddingDevice::Cpu)
    }

    /// Open the pinned encoder on the requested device. CUDA modes profile a
    /// synthetic warm-up to verify placement before accepting corpus text.
    ///
    /// # Errors
    ///
    /// Returns an error if artifacts or ONNX Runtime cannot be loaded, or if
    /// explicit CUDA cannot be verified.
    pub fn with_device(model_path: &Path, device: EmbeddingDevice) -> Result<Self, EmbeddingError> {
        verify_model(model_path)?;
        let tokenizer_bytes = read_pinned(
            &model_path.with_file_name("tokenizer.json"),
            TOKENIZER_BLAKE3,
        )?;
        let mut tokenizer = Tokenizer::from_bytes(&tokenizer_bytes)
            .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))?;
        tokenizer
            .with_truncation(None)
            .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))?;
        tokenizer.with_padding(None);

        let environment = environment()?;
        let mut fallback_warning = None;
        let (session, placement) = if device == EmbeddingDevice::Cpu {
            (cpu_session(&environment, model_path)?, Placement::Cpu)
        } else {
            let warmup = tokenizer
                .encode("Warm-up for Qwen3 inference.", true)
                .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))?;
            match cuda_session(
                &environment,
                model_path,
                &warmup,
                ort::ep::CUDA::default()
                    .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested),
            ) {
                Ok(session) => session,
                Err(error @ EmbeddingError::CudaUnavailable(_))
                    if device == EmbeddingDevice::Auto =>
                {
                    fallback_warning = Some(format!("{error}; using CPU"));
                    (cpu_session(&environment, model_path)?, Placement::Cpu)
                }
                Err(error) => return Err(error),
            }
        };
        let fallback_model = (device == EmbeddingDevice::Auto
            && !matches!(placement, Placement::Cpu))
        .then(|| model_path.to_owned());

        Ok(Self {
            tokenizer,
            session,
            environment,
            placement,
            cuda_batch_limit: usize::MAX,
            cuda_encoded: false,
            fallback_model,
            fallback_warning,
        })
    }

    /// Report the warm-up's verified placement or the devices that encoded data.
    pub fn device(&self) -> &'static str {
        if self.cuda_encoded && matches!(self.placement, Placement::Cpu) {
            "cuda+cpu-fallback"
        } else {
            self.placement
                .name()
        }
    }

    /// Consume a CUDA fallback diagnostic, if one occurred since the last call.
    pub fn take_fallback_warning(&mut self) -> Option<String> {
        self.fallback_warning
            .take()
    }

    /// Encode one passage as a 1024-element unit-length vector.
    ///
    /// # Errors
    ///
    /// Returns an error if tokenization fails, the passage exceeds 1024 tokens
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
    /// Returns an error if any passage exceeds 1024 tokens including special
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
        // Left padding keeps the final EOS token at the same position in every row.
        pad_encodings(
            &mut encodings,
            &PaddingParams {
                direction: tokenizers::PaddingDirection::Left,
                pad_id: 151643,
                pad_token: "<|endoftext|>".to_owned(),
                ..Default::default()
            },
        )
        .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))?;

        self.embed_encodings(&encodings)
    }

    /// Encode one query with the Qwen3 English retrieval instruction.
    ///
    /// # Errors
    ///
    /// Returns an error if the query exceeds 1024 tokens including the instruction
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
        if matches!(self.placement, Placement::Cpu) {
            return run_embeddings(&mut self.session, encodings);
        }

        let mut embeddings = Vec::with_capacity(encodings.len());
        while embeddings.len() < encodings.len() {
            let remaining = &encodings[embeddings.len()..];
            let size = remaining
                .len()
                .min(self.cuda_batch_limit);
            match run_embeddings(&mut self.session, &remaining[..size]) {
                Ok(batch) => {
                    self.cuda_encoded = true;
                    embeddings.extend(batch);
                }
                Err(EmbeddingError::Runtime(error)) if cuda_out_of_memory(&error) => {
                    if size > 1 {
                        self.cuda_batch_limit = size / 2;
                        continue;
                    }

                    let Some(model_path) = &self.fallback_model else {
                        return Err(EmbeddingError::Runtime(error));
                    };
                    verify_model(model_path)?;
                    self.session = cpu_session(&self.environment, model_path)?;
                    self.placement = Placement::Cpu;
                    self.fallback_warning = Some(format!(
                        "CUDA ran out of memory at batch size one; using CPU: {error}"
                    ));
                    embeddings.extend(run_embeddings(&mut self.session, remaining)?);
                }
                Err(error) => return Err(error),
            }
        }
        Ok(embeddings)
    }
}

/// Run one ONNX batch over nonempty encodings of equal length.
fn run_embeddings(
    session: &mut Session,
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

    let positions: Vec<i64> = encodings
        .iter()
        .flat_map(|encoding| {
            let mut next = 0;
            encoding
                .get_attention_mask()
                .iter()
                .map(move |&mask| {
                    let position = next;
                    next += i64::from(mask);
                    position
                })
        })
        .collect();

    let outputs = session.run(ort::inputs! {
        "input_ids" => make_tensor(Encoding::get_ids)?,
        "attention_mask" => make_tensor(Encoding::get_attention_mask)?,
        "position_ids" => Tensor::from_array(([batch_size, token_count], positions))?,
    })?;

    let shape_error = || EmbeddingError::OutputShape { token_count };
    let pooled = outputs
        .get("embedding")
        .ok_or_else(shape_error)?;
    let (shape, values) = pooled.try_extract_tensor::<f32>()?;
    if **shape != [batch_size as i64, EMBEDDING_DIMENSIONS as i64] {
        return Err(shape_error());
    }

    values
        .as_chunks::<EMBEDDING_DIMENSIONS>()
        .0
        .iter()
        .map(normalize)
        .collect()
}

fn verify_model(path: &Path) -> Result<(), EmbeddingError> {
    verify(path, MODEL_BLAKE3)?;
    verify(&path.with_file_name("model_fp16.onnx_data"), WEIGHTS_BLAKE3)
}

pub(in crate::search) fn verify(path: &Path, expected: &'static str) -> Result<(), EmbeddingError> {
    let mut hasher = blake3::Hasher::new();
    fs::File::open(path)
        .and_then(|file| hasher.update_reader(file))
        .map_err(|source| EmbeddingError::ArtifactIo {
            path: path.to_owned(),
            source,
        })?;
    let actual = hasher
        .finalize()
        .to_hex();
    if actual.as_str() != expected {
        return Err(EmbeddingError::DigestMismatch {
            path: path.to_owned(),
            actual: actual.to_string(),
            expected,
        });
    }
    Ok(())
}

/// Return the verified bytes so the caller loads the same content that was hashed.
pub(in crate::search) fn read_pinned(
    path: &Path,
    expected: &'static str,
) -> Result<Vec<u8>, EmbeddingError> {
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

    #[test]
    #[ignore = "requires the pinned Qwen3 model, CUDA-enabled ONNX Runtime, and a GPU"]
    fn cuda_retries_a_batch_that_exceeds_the_arena() {
        let mut encoder = limited_cuda_encoder(1400, EmbeddingDevice::Cuda);
        let text = "hello ".repeat(510);
        let passages = vec![text.as_str(); 64];
        let embeddings = encoder
            .embed_passages(&passages)
            .unwrap();

        assert!(encoder.cuda_batch_limit < passages.len());
        assert_eq!(embeddings.len(), passages.len());
        assert!(matches!(encoder.device(), "cuda" | "cuda+cpu"));
        assert!(
            encoder
                .take_fallback_warning()
                .is_none()
        );
    }

    #[test]
    #[ignore = "requires the pinned Qwen3 model, CUDA-enabled ONNX Runtime, and a GPU"]
    fn cuda_memory_exhaustion_at_one_only_falls_back_in_auto() {
        let text = "hello ".repeat(510);
        let mut explicit = limited_cuda_encoder(1150, EmbeddingDevice::Cuda);
        assert!(matches!(
            explicit.embed_passage(&text),
            Err(EmbeddingError::Runtime(error)) if cuda_out_of_memory(&error)
        ));
        drop(explicit);

        let mut auto = limited_cuda_encoder(1150, EmbeddingDevice::Auto);
        assert!(
            auto.embed_passage(&text)
                .is_ok()
        );
        assert_eq!(auto.device(), "cpu");
        assert!(
            auto.take_fallback_warning()
                .unwrap()
                .contains("batch size one")
        );
    }

    fn limited_cuda_encoder(memory_mib: usize, device: EmbeddingDevice) -> QwenPassageEncoder {
        let model_path =
            PathBuf::from(std::env::var_os("HRR_QWEN_MODEL").expect("set HRR_QWEN_MODEL"));
        let mut encoder =
            QwenPassageEncoder::with_device(&model_path, EmbeddingDevice::Cpu).unwrap();
        let warmup = encoder
            .encode_input("Warm up.")
            .unwrap();
        let provider = ort::ep::CUDA::default()
            .with_memory_limit(memory_mib * 1024 * 1024)
            .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested);
        (encoder.session, encoder.placement) =
            cuda_session(&encoder.environment, &model_path, &warmup, provider).unwrap();
        if device == EmbeddingDevice::Auto {
            encoder.fallback_model = Some(model_path);
        }
        encoder
    }
}
