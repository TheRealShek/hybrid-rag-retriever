use hrr::{Bm25Document, DEFAULT_BM25_B, DEFAULT_BM25_K1, ReferenceBm25, tokenize_simple};

fn doc<'a>(
    tenant_id: &'a str,
    source_id: &'a str,
    relative_path: &'a str,
    start: usize,
    text: &'a str,
) -> Bm25Document<'a> {
    Bm25Document {
        tenant_id,
        source_id,
        relative_path,
        range: start..start + text.len(),
        text,
    }
}

#[test]
fn simple_tokenizer_lowercases_keeps_numbers_and_splits_identifiers() {
    assert_eq!(tokenize_simple("E0382"), vec!["e0382"]);
    assert_eq!(tokenize_simple("Arc<T>"), vec!["arc", "t"]);
    assert_eq!(
        tokenize_simple("Use Rc<T>::clone(&x) 2 times"),
        vec!["use", "rc", "t", "clone", "x", "2", "times"]
    );
    assert_eq!(tokenize_simple("snake_case"), vec!["snake", "case"]);
}

#[test]
fn hand_calculated_bm25_scores_match_formula() {
    // 3 documents:
    //   d0 (len=2): "rust ownership"
    //   d1 (len=4): "rust rust memory safety"
    //   d2 (len=3): "tokio async channels"
    // avgdl = (2 + 4 + 3) / 3 = 3.0
    let docs = [
        doc("ws-a", "book", "a.md", 0, "rust ownership"),
        doc("ws-a", "book", "b.md", 0, "rust rust memory safety"),
        doc("ws-a", "book", "c.md", 0, "tokio async channels"),
    ];
    let index = ReferenceBm25::new(&docs, DEFAULT_BM25_K1, DEFAULT_BM25_B);
    assert!((index.avg_doc_len() - 3.0).abs() < 1e-6);
    assert_eq!(index.doc_freq("rust"), 2);
    assert_eq!(index.doc_freq("ownership"), 1);

    let expected_idf_rust = (1.0f32 + (3.0 - 2.0 + 0.5) / (2.0 + 0.5)).ln();
    assert!((index.idf("rust") - expected_idf_rust).abs() < 1e-6);

    let norm_d0 = 1.0 - 0.75 + 0.75 * (2.0 / 3.0);
    let expected_d0 = expected_idf_rust * (1.0 * 2.2) / (1.0 + 1.2 * norm_d0);

    let norm_d1 = 1.0 - 0.75 + 0.75 * (4.0 / 3.0);
    let expected_d1 = expected_idf_rust * (2.0 * 2.2) / (2.0 + 1.2 * norm_d1);

    let hits = index.search("rust", "ws-a", None, 10);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].document_index, 1);
    assert_eq!(hits[1].document_index, 0);
    assert!((hits[0].score - expected_d1).abs() < 1e-6);
    assert!((hits[1].score - expected_d0).abs() < 1e-6);

    // Repeating a query term does not double-count its weight.
    let repeated = index.search("rust RUST", "ws-a", None, 10);
    assert_eq!(repeated, hits);
}

#[test]
fn scope_filters_exclude_other_tenants_and_sources_before_limit() {
    let docs = [
        doc("ws-b", "book", "top.md", 0, "e0382 e0382 e0382"),
        doc("ws-a", "reference", "ref.md", 0, "e0382 e0382"),
        doc("ws-a", "book", "book.md", 0, "e0382"),
    ];
    let index = ReferenceBm25::new(&docs, DEFAULT_BM25_K1, DEFAULT_BM25_B);

    // Tenant ws-a sees only its own match even when ws-b ranks higher.
    let tenant_only = index.search("E0382", "ws-a", Some(&["book"]), 1);
    assert_eq!(tenant_only.len(), 1);
    assert_eq!(tenant_only[0].document_index, 2);

    // Empty source list, blank tenant, and unknown scopes return no matches.
    assert!(
        index
            .search("E0382", "ws-a", Some(&[]), 5)
            .is_empty()
    );
    assert!(
        index
            .search("E0382", "  ", None, 5)
            .is_empty()
    );
    assert!(
        index
            .search("E0382", "unknown", None, 5)
            .is_empty()
    );
}

#[test]
fn ties_break_by_source_path_and_byte_range() {
    let docs = [
        doc("ws-a", "z-source", "a.md", 0, "borrow checker"),
        doc("ws-a", "a-source", "b.md", 0, "borrow checker"),
        doc("ws-a", "a-source", "a.md", 20, "borrow checker"),
        doc("ws-a", "a-source", "a.md", 10, "borrow checker"),
    ];
    let index = ReferenceBm25::new(&docs, DEFAULT_BM25_K1, DEFAULT_BM25_B);
    let hits = index.search("borrow", "ws-a", None, 4);
    let order: Vec<usize> = hits
        .iter()
        .map(|hit| hit.document_index)
        .collect();
    assert_eq!(order, vec![3, 2, 1, 0]);
}

#[test]
fn empty_corpus_and_missing_terms_return_empty_results() {
    let empty = ReferenceBm25::new(&[], DEFAULT_BM25_K1, DEFAULT_BM25_B);
    assert!(
        empty
            .search("ownership", "ws-a", None, 5)
            .is_empty()
    );

    let docs = [doc("ws-a", "book", "a.md", 0, "ownership rules")];
    let index = ReferenceBm25::new(&docs, DEFAULT_BM25_K1, DEFAULT_BM25_B);
    assert!(
        index
            .search("nonexistent", "ws-a", None, 5)
            .is_empty()
    );
    assert!(
        index
            .search("!!!", "ws-a", None, 5)
            .is_empty()
    );
    assert!(
        index
            .search("ownership", "ws-a", None, 0)
            .is_empty()
    );
}
