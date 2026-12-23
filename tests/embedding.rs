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
fn cpu_embeddings_match_pytorch() {
    let model_path = PathBuf::from(std::env::var_os("HRR_BGE_MODEL").expect("set HRR_BGE_MODEL"));
    let mut encoder =
        BgePassageEncoder::new(&model_path, Path::new(DEFAULT_TOKENIZER_PATH)).unwrap();

    let short_passage = "Tokio tasks run concurrently.";
    let long_passage = "Use a channel to send messages between tasks.";
    let short_reference = include_str!("fixtures/bge-passage-pytorch.json");
    let long_reference = include_str!("fixtures/bge-longer-passage-pytorch.json");
    let query_reference = include_str!("fixtures/bge-query-pytorch.json");
    let standalone = encoder
        .embed_passage(short_passage)
        .unwrap();
    assert_matches_pytorch("single passage", &standalone, short_reference);

    let batch = encoder
        .embed_passages(&[short_passage, long_passage])
        .unwrap();
    assert_eq!(batch.len(), 2);
    assert_matches_pytorch("padded passage", &batch[0], short_reference);
    assert_matches_pytorch("longer passage", &batch[1], long_reference);
    assert!(
        encoder
            .embed_passages(&[])
            .unwrap()
            .is_empty()
    );

    let query = encoder
        .embed_query("How do I send messages between tasks?")
        .unwrap();
    assert_matches_pytorch("query", &query, query_reference);

    let oversized = "hello ".repeat(511);
    assert!(matches!(
        encoder.embed_passages(&[short_passage, &oversized]),
        Err(EmbeddingError::InputTooLong { count: 513 })
    ));

    let oversized_with_instruction = "hello ".repeat(503);
    let at_limit_with_instruction = "hello ".repeat(502);
    assert!(
        encoder
            .embed_query(&at_limit_with_instruction)
            .is_ok()
    );
    assert!(matches!(
        encoder.embed_query(&oversized_with_instruction),
        Err(EmbeddingError::InputTooLong { count: 513 })
    ));
}

fn assert_matches_pytorch(label: &str, actual: &[f32], reference: &str) {
    let expected: Vec<f32> = serde_json::from_str(reference).unwrap();
    assert_eq!(actual.len(), expected.len());

    let norm = |vector: &[f32]| {
        vector
            .iter()
            .map(|&value| f64::from(value).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let actual_norm = norm(actual);
    assert!(
        (actual_norm - 1.0).abs() < 1e-6,
        "{label} output norm: {actual_norm}"
    );
    let dot: f64 = actual
        .iter()
        .zip(&expected)
        .map(|(&actual, &expected)| f64::from(actual) * f64::from(expected))
        .sum();
    let cosine = dot / (actual_norm * norm(&expected));
    eprintln!("{label} CPU / PyTorch cosine agreement: {cosine:.9}");
    assert!(cosine >= 0.999, "{label} cosine agreement: {cosine}");
}
