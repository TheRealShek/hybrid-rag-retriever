use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use hrr::{
    Bm25Document, DEFAULT_BM25_B, DEFAULT_BM25_K1, DEFAULT_FUNCTION_WORD_WEIGHT, KeywordDocument,
    KeywordError, KeywordIndex, KeywordSearchOptions, ReferenceBm25, ingest,
    split_multi_intent_query,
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

#[test]
fn body_only_keyword_context_omits_headings_and_rejects_mixed_dir() {
    use hrr::{
        Chunker, DEFAULT_MAX_TOKENS, DEFAULT_TOKENIZER_BLAKE3, DEFAULT_TOKENIZER_PATH, IngestError,
        ingest_with_chunker,
    };
    use std::path::Path;

    let fixture = temp_fixture("kw-body-only");
    let docs = fixture.join("docs");
    let data_dir = fixture.join("data");
    fs::create_dir_all(&docs).unwrap();
    let filler = "Ownership keeps memory safe without a garbage collector. ".repeat(6);
    fs::write(
        docs.join("rc.md"),
        format!("# SmartPointersTitle\n\n{filler}\n\nDropped when the last owner goes away.\n"),
    )
    .unwrap();

    let body_only = Chunker::from_pinned_file(
        Path::new(DEFAULT_TOKENIZER_PATH),
        DEFAULT_TOKENIZER_BLAKE3,
        64,
    )
    .unwrap()
    .with_keyword_context(false);
    ingest_with_chunker(&docs, "ws", "book", &data_dir, &body_only).unwrap();

    // Chunk 1 includes the H1 literally (deduplicated prefix); chunk 2 preserves
    // `context_prefix` in SQLite for vector embeddings while omitting it from BM25.
    let conn = rusqlite::Connection::open(data_dir.join("corpus.sqlite3")).unwrap();
    let prefixes: Vec<String> = {
        let mut stmt = conn
            .prepare("SELECT context_prefix FROM chunks ORDER BY chunk_index")
            .unwrap();
        stmt.query_map([], |row| row.get(0))
            .unwrap()
            .map(Result::unwrap)
            .collect()
    };
    assert!(prefixes.len() >= 2);
    assert_eq!(prefixes[0], "SmartPointersTitle");
    assert_eq!(prefixes[1], "SmartPointersTitle");

    // With max_tokens=64 and full context_prefix preserved, `# SmartPointersTitle` stays
    // in `context_prefix` only (for vectors) and is excluded from BM25 under --no-keyword-context.
    KeywordIndex::build_from_sqlite(&data_dir).unwrap();
    let index = KeywordIndex::open(&data_dir).unwrap();
    assert!(
        index
            .search("SmartPointersTitle", "ws", None, 5)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        index
            .search("owner", "ws", None, 5)
            .unwrap()
            .len(),
        1
    );

    // Mixing keyword_context=true into the same data_dir is rejected:
    let with_ctx = Chunker::from_pinned_file(
        Path::new(DEFAULT_TOKENIZER_PATH),
        DEFAULT_TOKENIZER_BLAKE3,
        DEFAULT_MAX_TOKENS,
    )
    .unwrap();
    let err = ingest_with_chunker(&docs, "ws", "book", &data_dir, &with_ctx);
    assert!(matches!(err, Err(IngestError::InvalidInput(_))));

    // Corrupt corpus_settings value fails closed instead of coercing to true:
    conn.execute(
        "UPDATE corpus_settings SET value = 'invalid' WHERE key = 'keyword_context'",
        [],
    )
    .unwrap();
    assert!(matches!(
        KeywordIndex::build_from_sqlite(&data_dir),
        Err(KeywordError::Database(_))
    ));

    // Legacy corpus without corpus_settings defaults to true and rejects --no-keyword-context:
    let legacy_dir = fixture.join("legacy");
    ingest_with_chunker(&docs, "ws", "book", &legacy_dir, &with_ctx).unwrap();
    let legacy_conn = rusqlite::Connection::open(legacy_dir.join("corpus.sqlite3")).unwrap();
    legacy_conn
        .execute("DROP TABLE corpus_settings", [])
        .unwrap();
    assert!(matches!(
        ingest_with_chunker(&docs, "ws", "book", &legacy_dir, &body_only),
        Err(IngestError::InvalidInput(_))
    ));
    KeywordIndex::build_from_sqlite(&legacy_dir).unwrap();
    let legacy_index = KeywordIndex::open(&legacy_dir).unwrap();
    assert_eq!(
        legacy_index
            .search("SmartPointersTitle", "ws", None, 5)
            .unwrap()
            .len(),
        1
    );

    drop(legacy_index);
    drop(legacy_conn);
    drop(index);
    drop(conn);
    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn search_with_explain_matches_real_scorer_and_handles_edge_cases() {
    let documents = [
        KeywordDocument {
            tenant_id: "ws",
            source_id: "book",
            relative_path: "a.md",
            revision: [1u8; 32],
            chunk_index: 0,
            range: 0..40,
            heading_path_json: "[\"Cargo\"]",
            token_count: 10,
            index_text: "Cargo workspace package member run single",
        },
        KeywordDocument {
            tenant_id: "ws",
            source_id: "book",
            relative_path: "b.md",
            revision: [2u8; 32],
            chunk_index: 0,
            range: 0..32,
            heading_path_json: "[\"Cargo\"]",
            token_count: 8,
            index_text: "cargo cargo cargo debug info",
        },
        KeywordDocument {
            tenant_id: "other",
            source_id: "book",
            relative_path: "c.md",
            revision: [3u8; 32],
            chunk_index: 0,
            range: 0..16,
            heading_path_json: "[\"Other\"]",
            token_count: 4,
            index_text: "unicorn absentterm",
        },
    ];
    let index = KeywordIndex::new_in_memory(&documents).unwrap();

    let query = "Cargo, CARGO! workspace missingTerm";
    let plain = index
        .search(query, "ws", None, 10)
        .unwrap();
    let explained = index
        .search_with_explain(query, "ws", None, 10)
        .unwrap();

    assert_eq!(
        explained.analyzed_terms,
        vec!["cargo", "missingterm", "workspace"]
    );
    assert_eq!(explained.search_label_weight, Some(0.25));
    assert_eq!(
        explained
            .hits
            .len(),
        plain.len()
    );

    for (plain_hit, explained_hit) in plain
        .iter()
        .zip(&explained.hits)
    {
        assert_eq!(&explained_hit.hit, plain_hit);

        let sum: f32 = explained_hit
            .matched_terms
            .iter()
            .map(|term| term.contribution)
            .sum();
        assert!(
            (sum - plain_hit.score).abs() < 1e-5,
            "term sum {sum} != hit score {}",
            plain_hit.score
        );

        for pair in explained_hit
            .matched_terms
            .windows(2)
        {
            assert!(
                pair[0].contribution >= pair[1].contribution,
                "matched terms should be sorted descending: {pair:?}"
            );
        }

        let mut covered: Vec<&str> = explained_hit
            .matched_terms
            .iter()
            .map(|term| {
                term.term
                    .as_str()
            })
            .chain(
                explained_hit
                    .absent_terms
                    .iter()
                    .map(String::as_str),
            )
            .collect();
        covered.sort_unstable();
        assert_eq!(covered, vec!["cargo", "missingterm", "workspace"]);
    }

    // Punctuation-only query returns empty analyzed terms and hits.
    let punctuation = index
        .search_with_explain("!!! ---", "ws", None, 5)
        .unwrap();
    assert!(
        punctuation
            .analyzed_terms
            .is_empty()
    );
    assert!(
        punctuation
            .hits
            .is_empty()
    );

    // Scope-filtered no-match still reports analyzed terms.
    let no_match = index
        .search_with_explain("unicorn", "ws", None, 5)
        .unwrap();
    assert_eq!(no_match.analyzed_terms, vec!["unicorn"]);
    assert!(
        no_match
            .hits
            .is_empty()
    );
}

#[test]
fn load_explain_context_rejects_stale_and_unpinned_snapshots() {
    let fixture = temp_fixture("explain-stale-snapshot");
    let docs = fixture.join("docs");
    let data_dir = fixture.join("data");
    fs::create_dir_all(&docs).unwrap();
    fs::write(docs.join("note.md"), "# Guide\n\nSnapshot token here.\n").unwrap();

    ingest(&docs, "ws", "book", &data_dir).unwrap();
    let pinned = KeywordIndex::build_snapshot(&data_dir).unwrap();
    let explained = pinned
        .search_with_explain("snapshot", "ws", None, 5)
        .unwrap();
    assert_eq!(
        explained
            .hits
            .len(),
        1
    );
    let hit_refs: Vec<_> = explained
        .hits
        .iter()
        .map(|entry| &entry.hit)
        .collect();

    // Unpinned readers have no captured fingerprint and must be rejected.
    let unpinned = KeywordIndex::open(&data_dir).unwrap();
    assert!(matches!(
        unpinned.load_explain_context(&data_dir, &hit_refs),
        Err(KeywordError::InvalidInput(_))
    ));

    // Fresh pinned snapshot loads context cleanly.
    let (keyword_context, contexts) = pinned
        .load_explain_context(&data_dir, &hit_refs)
        .unwrap();
    assert!(keyword_context);
    assert_eq!(contexts.len(), 1);

    // Mutate only chunk metadata for the same document revision.
    let conn = rusqlite::Connection::open(data_dir.join("corpus.sqlite3")).unwrap();
    let changed = conn
        .execute(
            "UPDATE chunks SET context_prefix = 'Changed\nGuide', keyword_input_hash = zeroblob(32)",
            [],
        )
        .unwrap();
    assert_eq!(changed, 1);

    assert!(matches!(
        pinned.load_explain_context(&data_dir, &hit_refs),
        Err(KeywordError::StaleSnapshot)
    ));
    assert!(
        KeywordIndex::open_current_snapshot(&data_dir)
            .unwrap()
            .is_none()
    );

    // Rebuilding the active on-disk index must not make the old pinned snapshot valid.
    KeywordIndex::build_from_sqlite(&data_dir).unwrap();
    assert!(matches!(
        pinned.load_explain_context(&data_dir, &hit_refs),
        Err(KeywordError::StaleSnapshot)
    ));

    // A newly opened current snapshot succeeds against the updated SQLite state.
    let current = KeywordIndex::open_current_snapshot(&data_dir)
        .unwrap()
        .expect("rebuilt index should match SQLite");
    let current_explained = current
        .search_with_explain("snapshot", "ws", None, 5)
        .unwrap();
    let current_refs: Vec<_> = current_explained
        .hits
        .iter()
        .map(|entry| &entry.hit)
        .collect();
    let (_, current_contexts) = current
        .load_explain_context(&data_dir, &current_refs)
        .unwrap();
    // With a differing keyword_input_hash, the first line is classified as a search label.
    assert_eq!(current_contexts[0].heading_context, "Guide");
    assert!(current_contexts[0].has_search_label);

    drop(current);
    drop(unpinned);
    drop(pinned);
    drop(conn);
    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn function_words_downweight_in_natural_queries_but_literal_queries_stay_unmodified() {
    let docs = [
        kw_doc("ws", "book", "z-output.md", 0, "I I I"),
        kw_doc("ws", "book", "workspace.md", 0, "workspace member package"),
    ];
    let index = KeywordIndex::new_in_memory(&docs).unwrap();
    let reference_docs = docs
        .each_ref()
        .map(|doc| Bm25Document {
            tenant_id: doc.tenant_id,
            source_id: doc.source_id,
            relative_path: doc.relative_path,
            range: doc
                .range
                .clone(),
            text: doc.index_text,
        });
    let reference = ReferenceBm25::new(&reference_docs, DEFAULT_BM25_K1, DEFAULT_BM25_B);

    let literal = index
        .search("i", "ws", None, 2)
        .unwrap()[0]
        .score;
    let baseline = KeywordSearchOptions::baseline();
    let weighted = KeywordSearchOptions::weighted(DEFAULT_FUNCTION_WORD_WEIGHT, false);
    for query in [
        "How do I select a workspace?",
        "In Cargo, how can I select a workspace?",
        "HOW SHOULD I select a workspace?",
    ] {
        // Default keeps all terms at 1.0 (unweighted).
        let default_hits = index
            .search(query, "ws", None, 2)
            .unwrap();
        let baseline_hits = index
            .search_with_options(query, "ws", None, 2, &baseline)
            .unwrap();
        assert_eq!(default_hits, baseline_hits);

        // Opt-in function-word weighting downweights `i` to 0.3 when content terms exist.
        let weighted_hits = index
            .search_with_options(query, "ws", None, 2, &weighted)
            .unwrap();
        let weighted_i = weighted_hits
            .iter()
            .find(|hit| hit.relative_path == "z-output.md")
            .unwrap();
        let baseline_i = baseline_hits
            .iter()
            .find(|hit| hit.relative_path == "z-output.md")
            .unwrap();
        assert!((weighted_i.score - baseline_i.score * DEFAULT_FUNCTION_WORD_WEIGHT).abs() < 1e-5);
        assert!(weighted_i.score < literal);

        let explained = index
            .search_with_options_and_explain(query, "ws", None, 2, &weighted)
            .unwrap();
        assert_eq!(explained.score_kind, "bm25");
        let explained_i = explained
            .hits
            .iter()
            .find(|entry| {
                entry
                    .hit
                    .relative_path
                    == "z-output.md"
            })
            .unwrap();
        assert_eq!(explained_i.matched_terms[0].term, "i");
        assert_eq!(
            explained_i.matched_terms[0].weight,
            DEFAULT_FUNCTION_WORD_WEIGHT
        );
        assert!((explained_i.matched_terms[0].contribution - weighted_i.score).abs() < 1e-5);

        let expected = reference.search_with_function_word_weight(
            query,
            "ws",
            None,
            2,
            DEFAULT_FUNCTION_WORD_WEIGHT,
            false,
        );
        let expected_i = expected
            .iter()
            .find(|hit| hit.document_index == 0)
            .unwrap();
        assert!((expected_i.score - weighted_i.score).abs() < 1e-5);
    }

    for query in ["i", "how_do_i", "How do I print `i`?"] {
        assert_eq!(
            index
                .search_with_options(query, "ws", None, 2, &weighted)
                .unwrap()[0]
                .score,
            literal
        );
    }
}

#[test]
fn multi_intent_splitter_handles_separable_queries_and_conservative_bails() {
    let split = split_multi_intent_query(
        "In CI, how do I fail builds on warnings, reject a stale Cargo.lock, and verify minimum rust-version?",
    );
    assert_eq!(split.len(), 3);
    assert!(split[0].starts_with("In CI how do I fail builds"));
    assert!(split[1].starts_with("In CI how do I reject a stale Cargo.lock"));
    assert!(split[2].starts_with("In CI how do I verify minimum rust-version"));

    // Comparisons, identifier/flag lists, orphan pronouns, and single-intent queries bail out.
    for query in [
        "How do I select a workspace?",
        "What is the difference between Cargo.toml and Cargo.lock?",
        "Compare Vec<T>, VecDeque<T>, and LinkedList<T> performance",
        "How do I configure --locked, --offline, and --frozen?",
        "Where does Cargo store credentials, and how do I override that directory?",
        "How do I use `foo, bar, and baz` in Cargo.toml?",
        "How do I run tests without parallel interference and race conditions?",
    ] {
        assert!(
            split_multi_intent_query(query).is_empty(),
            "expected no split for {query:?}"
        );
    }
}

#[test]
fn xquad_merge_respects_scope_dedups_and_reports_transparent_explain() {
    let docs = [
        kw_doc("ws", "book", "a.md", 0, "alpha install binary cargo"),
        kw_doc("ws", "book", "b.md", 0, "beta uninstall binary cargo"),
        kw_doc("ws", "book", "c.md", 0, "gamma format code rustfmt"),
        kw_doc(
            "other-tenant",
            "book",
            "leak.md",
            0,
            "alpha beta gamma cargo rustfmt",
        ),
    ];
    let index = KeywordIndex::new_in_memory(&docs).unwrap();
    let options = KeywordSearchOptions::default();
    let query = "How do I install alpha binary, uninstall beta binary, and format gamma code?";

    let explained = index
        .search_with_options_and_explain(query, "ws", Some(&["book"]), 5, &options)
        .unwrap();
    assert_eq!(explained.score_kind, "xquad_merged");
    assert_eq!(
        explained
            .subqueries
            .len(),
        3
    );
    assert_eq!(
        explained
            .hits
            .len(),
        3
    );
    assert!(
        explained
            .hits
            .iter()
            .all(|entry| entry
                .hit
                .tenant_id
                == "ws")
    );
    assert!(
        explained
            .hits
            .iter()
            .all(|entry| entry
                .merge
                .is_some())
    );
}
