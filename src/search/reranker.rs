use std::fs::File;
use std::path::{Path, PathBuf};

use ort::session::Session;
use ort::value::Tensor;
use tokenizers::{Encoding, Tokenizer, TruncationParams};

use super::vector::embedding::device::{
    Placement, cuda_out_of_memory, environment, profiled_session,
};
use super::vector::embedding::read_pinned;
use super::{EmbeddingDevice, EmbeddingError, HybridPassage};

const TOKENIZER: &str = "51e63f3c7d58ec06403bc442606644976fb4b92b45171faebcd67927d8a437eb";
const CPU_GRAPH: &str = "9fff2259766e860fcb69004653e57467256301d3695f078cac1705f330b8a0f7";
const CPU_DATA: &str = "18ec64e46eae054a43e015af27b06fcf1a76bab9e439315f5704287726a1715a";
const CUDA_GRAPH: &str = "55db0283a60eb26a0c76093613ce99bf150556a5c864fbc03f806013b653451d";
const CUDA_DATA: &str = "91eb3d2c21b5ec7f961732f1591a5be62c89a68ae9d3a084bb2d46bd914f1499";
const PAD: i64 = 128001;

/// A reusable Nemotron reranking session for resolved hybrid passages.
pub struct Nemotron {
    tokenizer: Tokenizer,
    session: Session,
    placement: Placement,
    depth: usize,
    batch_size: usize,
    fallback: Option<PathBuf>,
    warning: Option<String>,
}

impl Nemotron {
    /// Load the verified model directory prepared by scripts/setup-reranker.py.
    ///
    /// # Errors
    ///
    /// Returns an error for missing or invalid assets or unavailable inference.
    pub fn new(root: &Path, device: EmbeddingDevice) -> Result<Self, EmbeddingError> {
        let bytes = read_pinned(&root.join("tokenizer.json"), TOKENIZER)?;
        let mut tokenizer = Tokenizer::from_bytes(bytes)
            .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))?;
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: 1024,
                ..Default::default()
            }))
            .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))?;

        let mut warning = None;
        let (session, placement) = if device == EmbeddingDevice::Cpu {
            (cpu(root)?, Placement::Cpu)
        } else {
            let graph = root.join("cuda.onnx");
            verify(&graph, CUDA_GRAPH)?;
            verify(&root.join("cuda.data"), CUDA_DATA)?;
            let sample = encode(&tokenizer, "warmup", "test passage")?;
            // Bound the reranker arena so BGE and the display retain headroom on a 6 GiB GPU.
            let provider = ort::ep::CUDA::default()
                .with_memory_limit(3840 * 1024 * 1024)
                .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested);
            match profiled_session(
                &environment()?,
                provider,
                |builder| builder.commit_from_file(graph),
                |session| logits(session, &[&sample]).map(|_| ()),
            ) {
                Ok(pair) => pair,
                Err(error @ EmbeddingError::CudaUnavailable(_))
                    if device == EmbeddingDevice::Auto =>
                {
                    warning = Some(format!("{error}; using CPU for Nemotron"));
                    (cpu(root)?, Placement::Cpu)
                }
                Err(error) => return Err(error),
            }
        };
        Ok(Self {
            tokenizer,
            session,
            placement,
            depth: 20,
            batch_size: 2,
            fallback: (device == EmbeddingDevice::Auto && !matches!(placement, Placement::Cpu))
                .then(|| root.to_owned()),
            warning,
        })
    }

    /// Limit scoring to this many leading fused candidates.
    pub fn set_depth(&mut self, depth: std::num::NonZeroUsize) {
        self.depth = depth.get();
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn device(&self) -> &'static str {
        self.placement
            .name()
    }

    pub fn take_fallback_warning(&mut self) -> Option<String> {
        self.warning
            .take()
    }

    /// Rescore the configured prefix, retaining fusion order for equal logits.
    ///
    /// # Errors
    ///
    /// Failed tokenization or inference leaves the original ordering intact.
    pub fn rerank(
        &mut self,
        query: &str,
        passages: &mut [HybridPassage],
    ) -> Result<(), EmbeddingError> {
        let count = self
            .depth
            .min(passages.len());
        let passages = &mut passages[..count];
        let encodings = passages
            .iter()
            .map(|p| encode(&self.tokenizer, query, &p.text))
            .collect::<Result<Vec<_>, _>>()?;
        let mut order: Vec<_> = (0..passages.len()).collect();
        // Allocate for the longest batch first so shorter batches can reuse its buffers.
        order.sort_by_key(|&index| std::cmp::Reverse(encodings[index].len()));

        let mut scores = vec![0.0; passages.len()];
        let mut start = 0;
        while start < order.len() {
            let end = (start + self.batch_size).min(order.len());
            let indices = &order[start..end];
            let batch: Vec<_> = indices
                .iter()
                .map(|&i| &encodings[i])
                .collect();
            match logits(&mut self.session, &batch) {
                Ok(values) => {
                    for (&index, score) in indices
                        .iter()
                        .zip(values)
                    {
                        scores[index] = score;
                    }
                    start = end;
                }
                Err(EmbeddingError::Runtime(error))
                    if !matches!(self.placement, Placement::Cpu) && cuda_out_of_memory(&error) =>
                {
                    if self.batch_size > 1 {
                        self.batch_size /= 2;
                        continue;
                    }
                    let Some(root) = self
                        .fallback
                        .take()
                    else {
                        return Err(error.into());
                    };
                    self.session = cpu(&root)?;
                    self.placement = Placement::Cpu;
                    self.warning = Some(format!(
                        "Nemotron CUDA ran out of memory; using CPU: {error}"
                    ));
                    start = 0;
                }
                Err(error) => return Err(error),
            }
        }
        apply_scores(passages, scores);
        Ok(())
    }
}

fn apply_scores(passages: &mut [HybridPassage], scores: Vec<f32>) {
    for (passage, score) in passages
        .iter_mut()
        .zip(scores)
    {
        passage.rerank_score = Some(score);
    }
    passages.sort_by(|a, b| {
        b.score()
            .total_cmp(&a.score())
    });
}

fn verify(path: &Path, expected: &'static str) -> Result<(), EmbeddingError> {
    let mut hasher = blake3::Hasher::new();
    File::open(path)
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

fn cpu(root: &Path) -> Result<Session, EmbeddingError> {
    let graph = root.join("model.onnx");
    verify(&graph, CPU_GRAPH)?;
    verify(&root.join("model.onnx_data"), CPU_DATA)?;
    // Avoid a second resident copy of the large projection matrices on CPU.
    Ok(Session::builder(&environment()?)?
        .with_prepacking(false)
        .map_err(ort::Error::from)?
        .with_no_environment_execution_providers()
        .map_err(ort::Error::from)?
        .commit_from_file(graph)?)
}

fn encode(tokenizer: &Tokenizer, query: &str, text: &str) -> Result<Encoding, EmbeddingError> {
    tokenizer
        .encode(format!("question:{query} \n \n passage:{text}"), true)
        .map_err(|error| EmbeddingError::Tokenizer(error.to_string()))
}

fn logits(session: &mut Session, batch: &[&Encoding]) -> Result<Vec<f32>, EmbeddingError> {
    let (shape, ids, mask) = left_pad(batch);
    let output = session.run(ort::inputs! {
        "input_ids" => Tensor::from_array((shape, ids))?,
        "attention_mask" => Tensor::from_array((shape, mask))?,
    })?;
    let (shape, scores) = output
        .get("logits")
        .ok_or(EmbeddingError::InvalidLogits)?
        .try_extract_tensor::<f32>()?;
    if **shape != [batch.len() as i64, 1]
        || scores
            .iter()
            .any(|value| !value.is_finite())
    {
        return Err(EmbeddingError::InvalidLogits);
    }
    Ok(scores.to_vec())
}

fn left_pad(batch: &[&Encoding]) -> ([usize; 2], Vec<i64>, Vec<i64>) {
    let width = batch
        .iter()
        .map(|e| e.len())
        .max()
        .unwrap_or(0);
    let shape = [batch.len(), width];
    let mut ids = vec![PAD; batch.len() * width];
    let mut mask = vec![0i64; ids.len()];
    for (row, encoding) in batch
        .iter()
        .enumerate()
    {
        let end = (row + 1) * width;
        let start = end - encoding.len();
        for (target, token) in ids[start..end]
            .iter_mut()
            .zip(encoding.get_ids())
        {
            *target = i64::from(*token);
        }
        mask[start..end].fill(1);
    }

    (shape, ids, mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChunkLocation, FusedHit};

    fn passage(path: &str, text: &str) -> HybridPassage {
        HybridPassage {
            hit: FusedHit {
                location: ChunkLocation {
                    tenant_id: "ws".into(),
                    source_id: "docs".into(),
                    relative_path: path.into(),
                    revision: [0; 32],
                    start_byte: 0,
                    end_byte: text.len(),
                },
                score: 0.75,
                bm25_rank: Some(1),
                vector_rank: None,
            },
            text: text.into(),
            rerank_score: None,
        }
    }

    #[test]
    fn equal_logits_preserve_fusion_order_and_backfill_stays_last() {
        let mut passages = ["a", "b", "c", "d"].map(|id| passage(id, id));
        apply_scores(&mut passages[..3], vec![-9.0, -2.0, -2.0]);
        assert_eq!(
            passages
                .each_ref()
                .map(|p| p
                    .text
                    .as_str()),
            ["b", "c", "a", "d"]
        );
        assert_eq!(passages[0].score(), -2.0);
        assert_eq!(
            passages[0]
                .hit
                .score,
            0.75
        );
        assert_eq!(passages[3].rerank_score, None);
    }

    #[test]
    fn left_padding_masks_only_inserted_tokens() {
        let short = Encoding::from_tokens(vec![tokenizers::Token::new(17, "a".into(), (0, 1))], 0);
        let mut long = short.clone();
        long.merge_with(short.clone(), false);
        let (shape, ids, mask) = left_pad(&[&long, &short]);
        assert_eq!(shape, [2, 2]);
        assert_eq!(ids, [17, 17, PAD, 17]);
        assert_eq!(mask, [1, 1, 0, 1]);
    }

    #[test]
    #[ignore = "requires HRR_NEMOTRON_TEST_DIR, ONNX Runtime and prepared Nemotron assets"]
    fn model_ranks_relevant_text_first_across_batches() {
        let root = PathBuf::from(std::env::var_os("HRR_NEMOTRON_TEST_DIR").unwrap());
        let mut model = Nemotron::new(&root, EmbeddingDevice::Auto).unwrap();
        let mut passages = [
            passage("a", "Water freezes at zero degrees Celsius."),
            passage("b", "Mars is a planet."),
            passage("c", "The moon orbits Earth."),
            passage("d", "A cow eats grass."),
            passage(
                "e",
                "The capital of France is Paris, a city on the river Seine.",
            ),
        ];
        model
            .rerank("What is the capital of France?", &mut passages)
            .unwrap();
        assert_eq!(
            passages[0]
                .hit
                .location
                .relative_path,
            "e"
        );
        assert!(
            passages
                .windows(2)
                .all(|pair| pair[0].score() >= pair[1].score())
        );
    }
}
