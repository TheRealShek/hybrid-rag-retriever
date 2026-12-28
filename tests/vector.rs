use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use hrr::{
    KeywordIndex, VectorDocument, VectorError, VectorIndex, VectorOccurrence, ingest,
    load_chunk_texts,
};
use rusqlite::Connection;

fn fresh_snapshot() -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("hrr-vector-{}-{nonce}", std::process::id()))
}

fn unit_vector(first: f32, second: f32) -> [f32; hrr::EMBEDDING_DIMENSIONS] {
    let mut vector = [0.0; hrr::EMBEDDING_DIMENSIONS];
    vector[0] = first;
    vector[1] = second;
    vector
}

fn document(
    tenant: &str,
    source: &str,
    path: &str,
    vector: [f32; hrr::EMBEDDING_DIMENSIONS],
) -> VectorDocument {
    VectorDocument {
        occurrence: VectorOccurrence {
            tenant_id: tenant.into(),
            source_id: source.into(),
            relative_path: path.into(),
            revision: *blake3::hash(path.as_bytes()).as_bytes(),
            start_byte: 0,
            end_byte: 12,
        },
        embedding: vector,
    }
}

#[test]
fn keyword_and_vector_hits_resolve_to_the_same_ingested_chunk() {
    let directory = fresh_snapshot();
    let source = directory.join("source");
    let data = directory.join("data");
    let vectors = data.join("vectors");
    fs::create_dir_all(&source).unwrap();
    let text = "Use a channel to send messages between tasks.";
    fs::write(source.join("channels.txt"), text).unwrap();
    ingest(&source, "rust", "tokio", &data).unwrap();

    let keyword = KeywordIndex::build_from_sqlite(&data).unwrap();
    let keyword_hits = keyword
        .search("channel", "rust", Some(&["tokio"]), 5)
        .unwrap();
    let occurrence = VectorOccurrence {
        tenant_id: "rust".into(),
        source_id: "tokio".into(),
        relative_path: "channels.txt".into(),
        revision: *blake3::hash(text.as_bytes()).as_bytes(),
        start_byte: 0,
        end_byte: text.len(),
    };
    let query = unit_vector(1.0, 0.0);
    VectorIndex::create(
        &vectors,
        [VectorDocument {
            occurrence,
            embedding: query,
        }],
    )
    .unwrap();
    let vector = VectorIndex::open(&vectors).unwrap();
    let vector_hits = vector
        .search(&query, "rust", &["tokio"])
        .unwrap();

    assert_eq!(keyword_hits.len(), 1);
    assert_eq!(vector_hits.len(), 1);
    assert_eq!(
        keyword_hits[0].location(),
        vector_hits[0]
            .occurrence
            .borrowed()
    );
    assert_eq!(
        KeywordIndex::load_passages(&data, &keyword_hits).unwrap(),
        [text]
    );
    assert_eq!(
        load_chunk_texts(
            &data,
            vector_hits
                .iter()
                .map(|hit| hit
                    .occurrence
                    .borrowed())
        )
        .unwrap(),
        [text]
    );

    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn reopens_snapshot_and_ranks_only_eligible_chunks() {
    let directory = fresh_snapshot();
    let query = unit_vector(1.0, 0.0);
    VectorIndex::create(
        &directory,
        [
            document("rust", "tokio", "tasks.md", unit_vector(0.0, 1.0)),
            document("other", "tokio", "private.md", query),
            document("rust", "tokio", "channels.md", unit_vector(0.8, 0.6)),
            document("rust", "book", "threads.md", unit_vector(0.6, 0.8)),
        ],
    )
    .unwrap();

    let index = VectorIndex::open(&directory).unwrap();
    let hits = index
        .search(&query, "rust", &["tokio"])
        .unwrap();
    let ranked: Vec<_> = hits
        .iter()
        .map(|hit| {
            (
                hit.occurrence
                    .relative_path
                    .as_str(),
                hit.score,
            )
        })
        .collect();
    assert_eq!(ranked, [("channels.md", 0.8), ("tasks.md", 0.0)]);
    assert_eq!(
        index
            .search(&query, "rust", &[])
            .unwrap()
            .len(),
        3
    );
    assert!(
        index
            .search(&query, "rust", &["absent"])
            .unwrap()
            .is_empty()
    );
    assert!(
        index
            .search(&query, "absent", &[])
            .unwrap()
            .is_empty()
    );
    assert!(matches!(
        index.search(&query, "", &[]),
        Err(VectorError::InvalidScope)
    ));
    assert!(matches!(
        index.search(&[0.0; hrr::EMBEDDING_DIMENSIONS], "rust", &[]),
        Err(VectorError::InvalidVector)
    ));
    assert!(VectorIndex::create(&directory, []).is_err());

    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn bounded_ranking_matches_full_sort_including_ties_at_the_cutoff() {
    let directory = fresh_snapshot();
    let query = unit_vector(1.0, 0.0);
    let mut reference = Vec::new();
    let documents = (0..65)
        .rev()
        .map(|id| {
            let source = if id % 2 == 0 { "a" } else { "b" };
            let path = format!("{id:02}.md");
            let (score, second) = if id % 7 == 0 { (1.0, 0.0) } else { (0.0, 1.0) };
            reference.push((score, source, path.clone()));
            document("rust", source, &path, unit_vector(score, second))
        });
    VectorIndex::create(&directory, documents).unwrap();
    let index = VectorIndex::open(&directory).unwrap();

    reference.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| {
                left.1
                    .cmp(right.1)
            })
            .then_with(|| {
                left.2
                    .cmp(&right.2)
            })
    });
    let hits = index
        .search(&query, "rust", &[])
        .unwrap();
    let actual: Vec<_> = hits
        .iter()
        .map(|hit| {
            (
                hit.score,
                hit.occurrence
                    .source_id
                    .as_str(),
                hit.occurrence
                    .relative_path
                    .as_str(),
            )
        })
        .collect();
    let expected: Vec<_> = reference
        .iter()
        .take(50)
        .map(|(score, source, path)| (*score, *source, path.as_str()))
        .collect();
    assert_eq!(actual, expected);

    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn detects_invalid_writes_and_corrupt_rows() {
    let directory = fresh_snapshot();
    let unit = unit_vector(1.0, 0.0);
    assert!(matches!(
        VectorIndex::create(
            &directory,
            [document(
                "rust",
                "tokio",
                "bad.md",
                [f32::NAN; hrr::EMBEDDING_DIMENSIONS]
            )]
        ),
        Err(VectorError::InvalidVector)
    ));
    assert!(!directory.exists());

    VectorIndex::create(&directory, [document("rust", "tokio", "tasks.md", unit)]).unwrap();
    let path = directory.join("vectors.f32");
    let mut bytes = fs::read(&path).unwrap();
    assert_eq!(bytes.len(), hrr::EMBEDDING_DIMENSIONS * 4);
    assert_eq!(bytes[..4], 1.0_f32.to_le_bytes());

    fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    assert!(matches!(
        VectorIndex::open(&directory),
        Err(VectorError::InvalidRow)
    ));
    bytes[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    fs::write(&path, &bytes).unwrap();
    assert!(matches!(
        VectorIndex::open(&directory),
        Err(VectorError::InvalidVector)
    ));

    let mapping = Connection::open(directory.join("vector-map.sqlite3")).unwrap();
    mapping
        .execute("UPDATE occurrences SET vector_row = 1", [])
        .unwrap();
    assert!(matches!(
        VectorIndex::open(&directory),
        Err(VectorError::InvalidRow)
    ));

    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn question_vectors_share_one_rank_and_prefer_the_passage_on_ties() {
    use std::io::Write;

    let directory = fresh_snapshot();
    let query = unit_vector(1.0, 0.0);
    let passage = unit_vector(0.0, 1.0);
    VectorIndex::create(&directory, [document("rust", "book", "doc.md", passage)]).unwrap();
    let mapping = Connection::open(directory.join("vector-map.sqlite3")).unwrap();
    mapping
        .execute(
            "UPDATE occurrences SET questions_json = ?1",
            [r#"["First?", "Second?", "Third?"]"#],
        )
        .unwrap();
    assert!(VectorIndex::open(&directory).is_err());

    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(directory.join("vectors.f32"))
        .unwrap();
    for vector in [passage, query, query] {
        for value in vector {
            file.write_all(&value.to_le_bytes())
                .unwrap();
        }
    }
    drop(file);

    let index = VectorIndex::open(&directory).unwrap();
    let hits = index
        .search(&query, "rust", &["book"])
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].matched_question, Some("Second?"));
    assert_eq!(hits[0].score, 1.0);
    assert!(
        index
            .search(&passage, "rust", &[])
            .unwrap()[0]
            .matched_question
            .is_none()
    );
    assert!(
        index
            .search(&query, "other", &[])
            .unwrap()
            .is_empty()
    );

    mapping
        .execute(
            "UPDATE occurrences SET questions_json=?1",
            [r#"["First?", "first ?", "Third?"]"#],
        )
        .unwrap();
    assert!(matches!(
        VectorIndex::open(&directory),
        Err(VectorError::InvalidRow)
    ));
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn shared_vector_row_keeps_both_chunk_locations() {
    let directory = fresh_snapshot();
    let query = unit_vector(1.0, 0.0);
    VectorIndex::create(
        &directory,
        [document("rust", "tokio", "channels.md", query)],
    )
    .unwrap();
    let mapping = Connection::open(directory.join("vector-map.sqlite3")).unwrap();
    mapping
        .execute(
            "INSERT INTO occurrences SELECT tenant_id, source_id, 'tasks.md', revision,
                start_byte, end_byte, vector_row, questions_json FROM occurrences",
            [],
        )
        .unwrap();
    mapping
        .execute("ALTER TABLE occurrences DROP COLUMN questions_json", [])
        .unwrap();
    drop(mapping);

    let index = VectorIndex::open(&directory).unwrap();
    let hits = index
        .search(&query, "rust", &[])
        .unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(
        hits[0]
            .occurrence
            .relative_path,
        "channels.md"
    );
    assert_eq!(
        hits[1]
            .occurrence
            .relative_path,
        "tasks.md"
    );
    assert_eq!(hits[0].score, hits[1].score);

    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn failed_snapshot_write_preserves_unrelated_files() {
    let directory = fresh_snapshot();
    let unrelated = directory.join("unrelated.txt");
    let documents = std::iter::once_with(|| {
        fs::write(&unrelated, "keep me").unwrap();
        document("rust", "tokio", "bad.md", [0.0; hrr::EMBEDDING_DIMENSIONS])
    });

    assert!(matches!(
        VectorIndex::create(&directory, documents),
        Err(VectorError::InvalidVector)
    ));
    assert_eq!(fs::read_to_string(&unrelated).unwrap(), "keep me");
    assert_eq!(
        fs::read_dir(&directory)
            .unwrap()
            .count(),
        1
    );

    fs::remove_dir_all(directory).unwrap();
}

#[cfg(feature = "embeddings")]
#[test]
#[ignore = "requires the pinned Qwen3 model and ONNX Runtime CPU library"]
fn builds_vector_snapshot_from_ingested_chunks() {
    use hrr::{QwenPassageEncoder, VectorBuildError};

    let root = fresh_snapshot();
    let source = root.join("source");
    let data = root.join("data");
    let vectors = root.join("vectors");
    fs::create_dir_all(&source).unwrap();

    let passage = "# Tokio channels\n\nUse a channel to send messages between tasks.";
    for number in 0..16 {
        fs::write(
            source.join(format!("background-{number:02}.txt")),
            "Tokio tasks run concurrently.",
        )
        .unwrap();
    }
    fs::write(source.join("channels.md"), format!("{passage}\n")).unwrap();
    ingest(&source, "rust", "tokio", &data).unwrap();

    let model_path = PathBuf::from(std::env::var_os("HRR_QWEN_MODEL").expect("set HRR_QWEN_MODEL"));
    let mut encoder = QwenPassageEncoder::new(&model_path).unwrap();
    VectorIndex::build_from_sqlite(&data, &vectors, &mut encoder).unwrap();
    assert!(VectorIndex::build_from_sqlite(&data, &vectors, &mut encoder).is_err());

    let index = VectorIndex::open(&vectors).unwrap();
    let query = encoder
        .embed_query("How do I send messages between tasks?")
        .unwrap();
    let hits = index
        .search(&query, "rust", &["tokio"])
        .unwrap();
    assert_eq!(hits.len(), 17);
    assert_eq!(
        hits[0]
            .occurrence
            .relative_path,
        "channels.md"
    );
    assert_eq!(
        load_chunk_texts(
            &data,
            [hits[0]
                .occurrence
                .borrowed()]
        )
        .unwrap(),
        [passage]
    );
    assert!(
        index
            .search(&query, "other", &[])
            .unwrap()
            .is_empty()
    );

    // Corrupt the last chunk and verify a failed build leaves no snapshot.
    let connection = rusqlite::Connection::open(data.join("corpus.sqlite3")).unwrap();
    connection
        .execute(
            "UPDATE chunks SET end_byte = 9999 WHERE relative_path = 'channels.md'",
            [],
        )
        .unwrap();
    let failed = root.join("failed");
    assert!(matches!(
        VectorIndex::build_from_sqlite(&data, &failed, &mut encoder),
        Err(VectorBuildError::Corpus(_))
    ));
    assert!(!failed.exists());

    fs::remove_dir_all(&root).unwrap();
}
