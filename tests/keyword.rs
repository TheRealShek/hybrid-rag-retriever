use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use hrr::{
    Bm25Document, DEFAULT_BM25_B, DEFAULT_BM25_K1, KeywordDocument, KeywordError, KeywordIndex,
    ReferenceBm25, ingest,
};
use rusqlite::Connection;

fn kw_doc<'a>(
    tenant_id: &'a str,
    source_id: &'a str,
    relative_path: &'a str,
    start: usize,
    text: &'a str,
) -> KeywordDocument<'a> {
    KeywordDocument {
        tenant_id,
        source_id,
        relative_path,
        revision: *blake3::hash(text.as_bytes()).as_bytes(),
        chunk_index: 0,
        range: start..start + text.len(),
        heading_path_json: "[]",
        token_count: 10,
        index_text: text,
    }
}

fn temp_fixture(name: &str) -> std::path::PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hrr-{name}-{}-{nonce}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn tantivy_matches_reference_bm25_on_small_corpus() {
    let texts = [
        ("ws-a", "book", "a.md", "rust ownership"),
        ("ws-a", "book", "b.md", "rust rust memory safety"),
        ("ws-a", "book", "c.md", "tokio async channels"),
    ];
    let ref_docs: Vec<Bm25Document<'_>> = texts
        .iter()
        .map(|&(tenant, source, path, text)| Bm25Document {
            tenant_id: tenant,
            source_id: source,
            relative_path: path,
            range: 0..text.len(),
            text,
        })
        .collect();
    let kw_docs: Vec<KeywordDocument<'_>> = texts
        .iter()
        .map(|&(tenant, source, path, text)| kw_doc(tenant, source, path, 0, text))
        .collect();

    let reference = ReferenceBm25::new(&ref_docs, DEFAULT_BM25_K1, DEFAULT_BM25_B);
    let tantivy = KeywordIndex::new_in_memory(&kw_docs).unwrap();

    let ref_hits = reference.search("rust", "ws-a", None, 10);
    let kw_hits = tantivy
        .search("rust", "ws-a", None, 10)
        .unwrap();

    assert_eq!(ref_hits.len(), kw_hits.len());
    for (ref_hit, kw_hit) in ref_hits
        .iter()
        .zip(&kw_hits)
    {
        assert_eq!(
            ref_docs[ref_hit.document_index].relative_path,
            kw_hit.relative_path
        );
        // Allow small tolerance for Tantivy's 1-byte fieldnorm quantization.
        assert!(
            (ref_hit.score - kw_hit.score).abs() < 0.05,
            "score drift: ref={} tantivy={}",
            ref_hit.score,
            kw_hit.score
        );
    }

    // Duplicate query terms must not inflate scores.
    let repeated = tantivy
        .search("rust RUST", "ws-a", None, 10)
        .unwrap();
    assert_eq!(repeated, kw_hits);
}

#[test]
fn filters_isolate_tenants_and_sources_before_cutoff() {
    let docs = [
        kw_doc("ws-b", "book", "top.md", 0, "e0382 e0382 e0382"),
        kw_doc("ws-a", "reference", "ref.md", 0, "e0382 e0382"),
        kw_doc("ws-a", "book", "book.md", 0, "e0382"),
    ];
    let index = KeywordIndex::new_in_memory(&docs).unwrap();

    let scoped = index
        .search("E0382", "ws-a", Some(&["book"]), 1)
        .unwrap();
    assert_eq!(scoped.len(), 1);
    assert_eq!(scoped[0].tenant_id, "ws-a");
    assert_eq!(scoped[0].source_id, "book");
    assert_eq!(scoped[0].relative_path, "book.md");

    let unknown = index
        .search("E0382", "missing", None, 5)
        .unwrap();
    assert!(unknown.is_empty());
}

#[test]
fn ties_break_deterministically_at_cutoff() {
    let docs = [
        kw_doc("ws-a", "z-src", "a.md", 0, "borrow checker"),
        kw_doc("ws-a", "a-src", "b.md", 0, "borrow checker"),
        kw_doc("ws-a", "a-src", "a.md", 20, "borrow checker"),
        kw_doc("ws-a", "a-src", "a.md", 10, "borrow checker"),
    ];
    let index = KeywordIndex::new_in_memory(&docs).unwrap();

    let top_two = index
        .search("borrow", "ws-a", None, 2)
        .unwrap();
    assert_eq!(top_two.len(), 2);
    assert_eq!(
        (
            top_two[0]
                .source_id
                .as_str(),
            top_two[0]
                .relative_path
                .as_str(),
            top_two[0].start_byte
        ),
        ("a-src", "a.md", 10)
    );
    assert_eq!(
        (
            top_two[1]
                .source_id
                .as_str(),
            top_two[1]
                .relative_path
                .as_str(),
            top_two[1].start_byte
        ),
        ("a-src", "a.md", 20)
    );
}

#[test]
fn literal_queries_ignore_syntax_and_reject_invalid_inputs() {
    let docs = [kw_doc(
        "ws-a",
        "book",
        "arc.md",
        0,
        "Using Arc<T> with E0382",
    )];
    let index = KeywordIndex::new_in_memory(&docs).unwrap();

    let hits = index
        .search(
            "tenant_id:other AND NOT (\"Arc<T>\" || E0382)",
            "ws-a",
            None,
            5,
        )
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].relative_path, "arc.md");

    assert!(matches!(
        index.search("   ", "ws-a", None, 5),
        Err(KeywordError::InvalidInput(_))
    ));
    assert!(matches!(
        index.search("arc", " ", None, 5),
        Err(KeywordError::InvalidInput(_))
    ));
    assert!(matches!(
        index.search("arc", "ws-a", Some(&[]), 5),
        Err(KeywordError::InvalidInput(_))
    ));
    assert!(matches!(
        index.search("arc", "ws-a", None, 0),
        Err(KeywordError::InvalidInput(_))
    ));
}

#[test]
fn rebuilds_from_sqlite_and_reopens_cleanly() {
    let fixture = temp_fixture("kw-sqlite");
    let root = fixture.join("docs");
    let data_dir = fixture.join("data");
    fs::create_dir_all(&root).unwrap();
    fs::write(
        root.join("ownership.md"),
        "# Ownership\n\nError E0382 happens when using a moved value.\n",
    )
    .unwrap();
    ingest(&root, "ws-a", "book", &data_dir).unwrap();

    let built = KeywordIndex::build_from_sqlite(&data_dir).unwrap();
    assert_eq!(built.doc_count(), 1);
    drop(built);

    let reopened = KeywordIndex::open(&data_dir).unwrap();
    let hits = reopened
        .search("E0382 moved", "ws-a", Some(&["book"]), 5)
        .unwrap();
    assert_eq!(hits.len(), 1);

    let connection = Connection::open(data_dir.join("corpus.sqlite3")).unwrap();
    let original: Vec<u8> = connection
        .query_row(
            "SELECT original FROM documents WHERE tenant_id = 'ws-a' AND source_id = 'book'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    let citation = std::str::from_utf8(&original[hits[0].start_byte..hits[0].end_byte]).unwrap();
    assert!(citation.contains("Error E0382"));

    drop(connection);
    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn build_refuses_to_replace_unrelated_keyword_index_dir() {
    let fixture = temp_fixture("kw-refuse");
    let root = fixture.join("docs");
    let data_dir = fixture.join("data");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("doc.md"), "# Doc\n\nSome text.\n").unwrap();
    ingest(&root, "ws-a", "book", &data_dir).unwrap();

    let foreign_dir = data_dir.join(hrr::KEYWORD_INDEX_DIR);
    fs::create_dir_all(&foreign_dir).unwrap();
    let sentinel = foreign_dir.join("keep.txt");
    fs::write(&sentinel, "do not delete").unwrap();

    let error = KeywordIndex::build_from_sqlite(&data_dir);
    assert!(matches!(error, Err(KeywordError::CorruptRecord(_))));
    assert_eq!(fs::read_to_string(&sentinel).unwrap(), "do not delete");

    fs::remove_dir_all(fixture).unwrap();
}
