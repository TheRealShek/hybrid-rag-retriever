#![cfg(feature = "embeddings")]

use std::path::Path;
use std::path::PathBuf;

use hrr::{BgePassageEncoder, DEFAULT_TOKENIZER_PATH, EmbeddingError};

#[test]
fn rejects_a_model_with_the_wrong_digest_before_loading_the_runtime() {
    let tokenizer_path = Path::new(DEFAULT_TOKENIZER_PATH);
    let result = BgePassageEncoder::new(Path::new("Cargo.toml"), tokenizer_path);
    assert!(
        matches!(result, Err(EmbeddingError::DigestMismatch { path, .. }) if path == Path::new("Cargo.toml"))
    );
}

#[test]
#[ignore = "requires the pinned BGE model and ONNX Runtime CPU library"]
fn cpu_passage_matches_pytorch() {
    let model_path = PathBuf::from(std::env::var_os("HRR_BGE_MODEL").expect("set HRR_BGE_MODEL"));
    let mut encoder =
        BgePassageEncoder::new(&model_path, Path::new(DEFAULT_TOKENIZER_PATH)).unwrap();

    let expected: Vec<f32> =
        serde_json::from_str(include_str!("fixtures/bge-passage-pytorch.json")).unwrap();
    let actual = encoder
        .embed_passage("Tokio tasks run concurrently.")
        .unwrap();
    assert_eq!(actual.len(), expected.len());

    let norm = |vector: &[f32]| {
        vector
            .iter()
            .map(|&value| f64::from(value).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let actual_norm = norm(&actual);
    assert!(
        (actual_norm - 1.0).abs() < 1e-6,
        "output norm: {actual_norm}"
    );
    let dot: f64 = actual
        .iter()
        .zip(&expected)
        .map(|(&actual, &expected)| f64::from(actual) * f64::from(expected))
        .sum();
    let cosine = dot / (actual_norm * norm(&expected));
    eprintln!("CPU / PyTorch cosine agreement: {cosine:.9}");
    assert!(cosine >= 0.999);

    let oversized = "hello ".repeat(511);
    assert!(matches!(
        encoder.embed_passage(&oversized),
        Err(EmbeddingError::InputTooLong { count: 513 })
    ));
}
