use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use hrr::{
    EvalConfig, EvalError, EvalQuestion, EvidenceSpan, KeywordIndex, RankedSpan, ingest,
    load_questions, run_eval, score_question,
};

fn rev(seed: u8) -> String {
    format!("{seed:02x}").repeat(32)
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
fn spec_worked_example_recall_hit_mrr_and_duplicates() {
    let r = rev(0xaa);
    let question = EvalQuestion {
        id: "q1".into(),
        split: "dev".into(),
        category: "multi_passage".into(),
        origin: "manual".into(),
        tenant: "ws-a".into(),
        sources: None,
        question: "Two-span example?".into(),
        answerable: true,
        evidence: vec![
            EvidenceSpan {
                source: "book".into(),
                path: "a.md".into(),
                revision: r.clone(),
                start_byte: 0,
                end_byte: 100,
                grade: 3,
                group: None,
            },
            EvidenceSpan {
                source: "book".into(),
                path: "b.md".into(),
                revision: r.clone(),
                start_byte: 0,
                end_byte: 50,
                grade: 2,
                group: None,
            },
        ],
    };

    // Rank 1 covers [0..60], rank 2 is irrelevant, rank 3 covers [60..100] (completes span 1),
    // rank 4 repeats [60..100], span 2 is missing.
    let candidates = vec![
        RankedSpan {
            source: "book".into(),
            path: "a.md".into(),
            revision: r.clone(),
            start_byte: 0,
            end_byte: 60,
            score: 10.0,
        },
        RankedSpan {
            source: "book".into(),
            path: "c.md".into(),
            revision: r.clone(),
            start_byte: 0,
            end_byte: 40,
            score: 9.0,
        },
        RankedSpan {
            source: "book".into(),
            path: "a.md".into(),
            revision: r.clone(),
            start_byte: 60,
            end_byte: 100,
            score: 8.0,
        },
        RankedSpan {
            source: "book".into(),
            path: "a.md".into(),
            revision: r.clone(),
            start_byte: 60,
            end_byte: 100,
            score: 7.0,
        },
    ];

    let metrics = score_question(&question, &candidates, &[3, 2], 5);
    assert_eq!(metrics.eligible_spans, 2);
    assert_eq!(metrics.covered_spans, 1);
    assert_eq!(metrics.hit_at_k, Some(1.0));
    assert_eq!(metrics.recall_at_k, Some(0.5));
    assert!(
        (metrics
            .mrr
            .unwrap()
            - 1.0 / 3.0)
            .abs()
            < 1e-9
    );
    assert_eq!(metrics.duplicate_slots, 1);
    // Neither fragment fully contains span 1 (0..100), so individual chunk nDCG is 0.0.
    assert_eq!(metrics.ndcg_at_k, Some(0.0));
}

#[test]
fn alternative_passages_count_once_and_leave_other_requirements_separate() {
    let evidence = |path: &str, group: Option<&str>| EvidenceSpan {
        source: "book".into(),
        path: path.into(),
        revision: rev(1),
        start_byte: 0,
        end_byte: 10,
        grade: 3,
        group: group.map(str::to_owned),
    };
    let question = EvalQuestion {
        id: "alternatives".into(),
        split: "dev".into(),
        category: "multi_passage".into(),
        origin: "manual".into(),
        tenant: "project".into(),
        sources: None,
        question: "Two facts with two ways to find the first?".into(),
        answerable: true,
        evidence: vec![
            evidence("first.md", Some("first")),
            evidence("alternate.md", Some("first")),
            evidence("second.md", None),
        ],
    };
    let hit = |path: &str| RankedSpan {
        source: "book".into(),
        path: path.into(),
        revision: rev(1),
        start_byte: 0,
        end_byte: 10,
        score: 1.0,
    };
    let candidates = [hit("alternate.md"), hit("first.md"), hit("second.md")];

    for limit in [1, 2] {
        let score = score_question(&question, &candidates, &[3, 3, 3], limit);
        assert_eq!(score.eligible_spans, 2);
        assert_eq!(score.covered_spans, 1);
        assert_eq!(score.recall_at_k, Some(0.5));
        assert_eq!(score.hit_at_k, Some(1.0));
        assert_eq!(score.mrr, Some(1.0));
        assert_eq!(score.ndcg_at_k, Some(1.0));
    }
    assert_eq!(
        score_question(&question, &candidates, &[3, 3, 3], 3).recall_at_k,
        Some(1.0)
    );
}

#[test]
fn hand_calculated_ndcg_and_zero_ideal_exclusion() {
    let r = rev(0xbb);
    let question = EvalQuestion {
        id: "q_ndcg".into(),
        split: "dev".into(),
        category: "concept".into(),
        origin: "manual".into(),
        tenant: "ws-a".into(),
        sources: None,
        question: "Graded test?".into(),
        answerable: true,
        evidence: vec![
            EvidenceSpan {
                source: "book".into(),
                path: "a.md".into(),
                revision: r.clone(),
                start_byte: 0,
                end_byte: 20,
                grade: 3,
                group: None,
            },
            EvidenceSpan {
                source: "book".into(),
                path: "b.md".into(),
                revision: r.clone(),
                start_byte: 0,
                end_byte: 20,
                grade: 1,
                group: None,
            },
        ],
    };

    // Rank 1 has grade 1, rank 2 has grade 3.
    let candidates = vec![
        RankedSpan {
            source: "book".into(),
            path: "b.md".into(),
            revision: r.clone(),
            start_byte: 0,
            end_byte: 30,
            score: 5.0,
        },
        RankedSpan {
            source: "book".into(),
            path: "a.md".into(),
            revision: r.clone(),
            start_byte: 0,
            end_byte: 30,
            score: 4.0,
        },
    ];
    let expected_dcg = 1.0 / 2.0f64.log2() + 7.0 / 3.0f64.log2();
    let expected_idcg = 7.0 / 2.0f64.log2() + 1.0 / 3.0f64.log2();
    let metrics = score_question(&question, &candidates, &[3, 1], 5);
    assert!(
        (metrics
            .ndcg_at_k
            .unwrap()
            - expected_dcg / expected_idcg)
            .abs()
            < 1e-9
    );

    // Zero ideal DCG is excluded (`None`).
    let excluded = score_question(&question, &candidates, &[], 5);
    assert_eq!(excluded.ndcg_at_k, None);
}

#[test]
fn validation_rejects_malformed_questions_and_unknown_fields() {
    let fixture = temp_fixture("eval-validate");
    let valid_rev = rev(0xcc);
    let cases = [
        (
            "bad_rev",
            r#"{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","question":"?","answerable":true,"evidence":[{"source":"s","path":"p.md","revision":"short","start_byte":0,"end_byte":5,"grade":3}]}"#
                .to_owned(),
        ),
        (
            "bad_range",
            format!(
                r#"{{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","question":"?","answerable":true,"evidence":[{{"source":"s","path":"p.md","revision":"{valid_rev}","start_byte":5,"end_byte":5,"grade":3}}]}}"#
            ),
        ),
        (
            "dup_label",
            format!(
                r#"{{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","question":"?","answerable":true,"evidence":[{{"source":"s","path":"p.md","revision":"{valid_rev}","start_byte":0,"end_byte":5,"grade":3}},{{"source":"s","path":"p.md","revision":"{valid_rev}","start_byte":0,"end_byte":5,"grade":2}}]}}"#
            ),
        ),
        (
            "no_eligible",
            format!(
                r#"{{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","question":"?","answerable":true,"evidence":[{{"source":"s","path":"p.md","revision":"{valid_rev}","start_byte":0,"end_byte":5,"grade":1}}]}}"#
            ),
        ),
        (
            "empty_sources",
            r#"{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","sources":[],"question":"?","answerable":false,"evidence":[]}"#
                .to_owned(),
        ),
        (
            "blank_source",
            r#"{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","sources":[" "],"question":"?","answerable":false,"evidence":[]}"#
                .to_owned(),
        ),
        (
            "unknown_field",
            r#"{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","question":"?","answerable":false,"evidence":[],"extra":1}"#
                .to_owned(),
        ),
        (
            "only_out_of_scope_evidence",
            format!(
                r#"{{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","sources":["allowed"],"question":"?","answerable":true,"evidence":[{{"source":"other","path":"p.md","revision":"{valid_rev}","start_byte":0,"end_byte":5,"grade":3}}]}}"#
            ),
        ),
        (
            "blank_category",
            r#"{"id":"q1","split":"dev","category":"  ","origin":"m","tenant":"t","question":"?","answerable":false,"evidence":[]}"#
                .to_owned(),
        ),
        (
            "blank_origin",
            r#"{"id":"q1","split":"dev","category":"c","origin":"","tenant":"t","question":"?","answerable":false,"evidence":[]}"#
                .to_owned(),
        ),
        (
            "dup_source_filter",
            r#"{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","sources":["a","a"],"question":"?","answerable":false,"evidence":[]}"#
                .to_owned(),
        ),
        (
            "unanswerable_with_evidence",
            format!(
                r#"{{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","question":"?","answerable":false,"evidence":[{{"source":"s","path":"p.md","revision":"{valid_rev}","start_byte":0,"end_byte":5,"grade":1}}]}}"#
            ),
        ),
        (
            "dup_question_text",
            format!(
                "{}\n{}",
                r#"{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","question":"How does X work?","answerable":false,"evidence":[]}"#,
                r#"{"id":"q2","split":"dev","category":"c","origin":"m","tenant":"t","question":"  how does x work?  ","answerable":false,"evidence":[]}"#
            ),
        ),
        (
            "cross_split_doc_overlap",
            format!(
                r#"{{"id":"q1","split":"dev","category":"c","origin":"m","tenant":"t","question":"First?","answerable":true,"evidence":[{{"source":"s","path":"p.md","revision":"{valid_rev}","start_byte":0,"end_byte":5,"grade":3}}]}}
{{"id":"q2","split":"held_out","category":"c","origin":"m","tenant":"t","question":"Second?","answerable":true,"evidence":[{{"source":"s","path":"p.md","revision":"{valid_rev}","start_byte":6,"end_byte":10,"grade":3}}]}}"#,
            ),
        ),
    ];

    for (name, line) in cases {
        let path = fixture.join(format!("{name}.jsonl"));
        fs::write(&path, line).unwrap();
        assert!(
            load_questions(&path).is_err(),
            "expected validation error for {name}"
        );
    }

    let bad_toml = fixture.join("bad.toml");
    fs::write(
        &bad_toml,
        "questions_path = 'q.jsonl'\nunknown_key = true\n",
    )
    .unwrap();
    assert!(matches!(
        EvalConfig::from_file(&bad_toml),
        Err(EvalError::ConfigParse(_))
    ));

    let typo_mode = fixture.join("typo_mode.toml");
    fs::write(&typo_mode, "questions_path = 'q.jsonl'\nmodes = ['bm52']\n").unwrap();
    assert!(matches!(
        EvalConfig::from_file(&typo_mode),
        Err(EvalError::InvalidInput(_))
    ));

    let dup_mode = fixture.join("dup_mode.toml");
    fs::write(
        &dup_mode,
        "questions_path = 'q.jsonl'\nmodes = ['bm25', 'bm25']\n",
    )
    .unwrap();
    assert!(matches!(
        EvalConfig::from_file(&dup_mode),
        Err(EvalError::InvalidInput(_))
    ));

    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn out_of_scope_evidence_is_excluded_from_recall_hit_and_mrr() {
    let r = rev(0xdd);
    let question = EvalQuestion {
        id: "q_scope".into(),
        split: "dev".into(),
        category: "concept".into(),
        origin: "manual".into(),
        tenant: "ws-a".into(),
        sources: Some(vec!["book".into()]),
        question: "Scoped?".into(),
        answerable: true,
        evidence: vec![
            EvidenceSpan {
                source: "book".into(),
                path: "a.md".into(),
                revision: r.clone(),
                start_byte: 0,
                end_byte: 20,
                grade: 3,
                group: None,
            },
            EvidenceSpan {
                source: "reference".into(),
                path: "b.md".into(),
                revision: r.clone(),
                start_byte: 0,
                end_byte: 20,
                grade: 3,
                group: None,
            },
        ],
    };
    let candidates = vec![RankedSpan {
        source: "book".into(),
        path: "a.md".into(),
        revision: r,
        start_byte: 0,
        end_byte: 25,
        score: 9.0,
    }];
    let metrics = score_question(&question, &candidates, &[3], 5);
    assert_eq!(metrics.eligible_spans, 1);
    assert_eq!(metrics.covered_spans, 1);
    assert_eq!(metrics.recall_at_k, Some(1.0));
    assert_eq!(metrics.hit_at_k, Some(1.0));
    assert_eq!(metrics.mrr, Some(1.0));
    assert_eq!(metrics.ndcg_at_k, Some(1.0));
    assert_eq!(
        metrics
            .candidates
            .len(),
        1
    );
}

#[test]
fn uppercase_revisions_canonicalize_and_catch_case_variant_duplicates() {
    let fixture = temp_fixture("eval-case-rev");
    let docs = fixture.join("docs");
    let data = fixture.join("data");
    fs::create_dir_all(&docs).unwrap();
    let body = "# Case\n\nUppercase hex revision check.\n";
    fs::write(docs.join("case.md"), body).unwrap();
    ingest(&docs, "ws-a", "book", &data).unwrap();

    let rev_upper = blake3::hash(body.as_bytes())
        .to_hex()
        .to_string()
        .to_ascii_uppercase();
    let rev_lower = rev_upper.to_ascii_lowercase();
    let start = body
        .find("Uppercase")
        .unwrap();
    let end = body
        .find("check.")
        .unwrap()
        + "check.".len();

    let dup_case_path = fixture.join("dup_case.jsonl");
    fs::write(
        &dup_case_path,
        serde_json::json!({
            "id": "q1",
            "split": "dev",
            "category": "concept",
            "origin": "manual",
            "tenant": "ws-a",
            "question": "uppercase check",
            "answerable": true,
            "evidence": [
                { "source": "book", "path": "case.md", "revision": rev_upper, "start_byte": start, "end_byte": end, "grade": 3 },
                { "source": "book", "path": "case.md", "revision": rev_lower, "start_byte": start, "end_byte": end, "grade": 2 }
            ]
        })
        .to_string(),
    )
    .unwrap();
    assert!(load_questions(&dup_case_path).is_err());

    let valid_upper_path = fixture.join("valid_upper.jsonl");
    fs::write(
        &valid_upper_path,
        serde_json::json!({
            "id": "q1",
            "split": "dev",
            "category": "concept",
            "origin": "manual",
            "tenant": "ws-a",
            "question": "uppercase check",
            "answerable": true,
            "evidence": [
                { "source": "book", "path": "case.md", "revision": rev_upper, "start_byte": start, "end_byte": end, "grade": 3 }
            ]
        })
        .to_string(),
    )
    .unwrap();
    let config_path = fixture.join("eval.toml");
    fs::write(
        &config_path,
        format!(
            "questions_path = {:?}\ndata_dir = {:?}\nmodes = ['bm25']\nsplit = 'dev'\n",
            valid_upper_path, data
        ),
    )
    .unwrap();
    let report = run_eval(&EvalConfig::from_file(&config_path).unwrap()).unwrap();
    assert_eq!(report.modes[0].mean_hit_at_k, 1.0);
    assert_eq!(report.modes[0].mean_ndcg_at_k, 1.0);

    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn run_eval_marks_unavailable_modes_and_scores_unanswerable_separately() {
    let fixture = temp_fixture("eval-run");
    let docs = fixture.join("docs");
    let data = fixture.join("data");
    fs::create_dir_all(&docs).unwrap();
    let body = "# Ownership\n\nEach value in Rust has an owner and drops when leaving scope.\n";
    fs::write(docs.join("ownership.md"), body).unwrap();
    ingest(&docs, "ws-a", "book", &data).unwrap();
    KeywordIndex::build_from_sqlite(&data).unwrap();

    let rev_hex = blake3::hash(body.as_bytes())
        .to_hex()
        .to_string();
    let start = body
        .find("Each value")
        .unwrap();
    let end = body
        .find("scope.")
        .unwrap()
        + "scope.".len();

    let questions_path = fixture.join("questions.jsonl");
    let lines = format!(
        "{}\n{}\n",
        serde_json::json!({
            "id": "q1",
            "split": "dev",
            "category": "concept",
            "origin": "manual",
            "tenant": "ws-a",
            "sources": ["book"],
            "question": "owner drops leaving scope",
            "answerable": true,
            "evidence": [{
                "source": "book",
                "path": "ownership.md",
                "revision": rev_hex,
                "start_byte": start,
                "end_byte": end,
                "grade": 3
            }]
        }),
        serde_json::json!({
            "id": "q2",
            "split": "dev",
            "category": "unanswerable",
            "origin": "manual",
            "tenant": "ws-a",
            "question": "kubernetes ingress controller",
            "answerable": false,
            "evidence": []
        })
    );
    fs::write(&questions_path, &lines).unwrap();

    let config_path = fixture.join("eval.toml");
    fs::write(
        &config_path,
        format!(
            "questions_path = {:?}\ndata_dir = {:?}\nmodes = ['bm25', 'vector', 'hybrid']\nsplit = 'dev'\n",
            questions_path, data
        ),
    )
    .unwrap();

    let config = EvalConfig::from_file(&config_path).unwrap();
    let report = run_eval(&config).unwrap();
    assert_eq!(
        report.questions_blake3,
        blake3::hash(lines.as_bytes())
            .to_hex()
            .to_string()
    );
    assert_eq!(
        report
            .corpus_fingerprint
            .len(),
        64
    );
    assert_eq!(
        report
            .modes
            .len(),
        3
    );
    assert_eq!(report.modes[0].status, "ok");
    assert_eq!(report.modes[0].answerable_count, 1);
    assert_eq!(report.modes[0].unanswerable_count, 1);
    assert_eq!(report.modes[0].unanswerable_returned, 0);
    assert_eq!(report.modes[0].mean_hit_at_k, 1.0);
    assert_eq!(report.modes[0].mean_recall_at_k, 1.0);
    assert_eq!(report.modes[0].mean_mrr, 1.0);
    assert_eq!(report.modes[0].mean_ndcg_at_k, 1.0);
    assert_eq!(report.modes[1].status, "unavailable");
    assert_eq!(report.modes[2].status, "unavailable");

    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn bm25_eval_counts_repeated_exact_text_across_sources_as_duplicate_slots() {
    let fixture = temp_fixture("eval-bm25-dups");
    let first_dir = fixture.join("first");
    let second_dir = fixture.join("second");
    let data = fixture.join("data");
    fs::create_dir_all(&first_dir).unwrap();
    fs::create_dir_all(&second_dir).unwrap();
    let body = "# Shared\n\nIdentical passage text across two sources.\n";
    fs::write(first_dir.join("doc.md"), body).unwrap();
    fs::write(second_dir.join("copy.md"), body).unwrap();
    ingest(&first_dir, "ws-a", "src-a", &data).unwrap();
    ingest(&second_dir, "ws-a", "src-b", &data).unwrap();

    let rev_hex = blake3::hash(body.as_bytes())
        .to_hex()
        .to_string();
    let start = body
        .find("Identical")
        .unwrap();
    let end = body
        .find("sources.")
        .unwrap()
        + "sources.".len();
    let questions_path = fixture.join("questions.jsonl");
    fs::write(
        &questions_path,
        format!(
            "{}\n",
            serde_json::json!({
                "id": "dup",
                "split": "dev",
                "category": "concept",
                "origin": "manual",
                "tenant": "ws-a",
                "sources": ["src-a", "src-b"],
                "question": "identical passage text",
                "answerable": true,
                "evidence": [{
                    "source": "src-a",
                    "path": "doc.md",
                    "revision": rev_hex,
                    "start_byte": start,
                    "end_byte": end,
                    "grade": 3
                }]
            })
        ),
    )
    .unwrap();
    let config_path = fixture.join("eval.toml");
    fs::write(
        &config_path,
        format!(
            "questions_path = {:?}\ndata_dir = {:?}\nmodes = ['bm25']\nsplit = 'dev'\nresult_limit = 2\n",
            questions_path, data
        ),
    )
    .unwrap();

    let report = run_eval(&EvalConfig::from_file(&config_path).unwrap()).unwrap();
    assert_eq!(report.modes[0].per_question[0].returned_count, 2);
    assert_eq!(report.modes[0].per_question[0].duplicate_slots, 1);
    assert_eq!(report.modes[0].total_duplicate_slots, 1);

    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn whitespace_and_stripped_listing_gaps_bridge_coverage_while_ndcg_stays_strict() {
    for (before_first, after_first) in [("", ""), ("<Listing>\n\n", "\n\n</Listing>")] {
        check_evidence_gap(before_first, after_first);
    }
}

fn check_evidence_gap(before_first: &str, after_first: &str) {
    use hrr::{
        Chunker, DEFAULT_TOKENIZER_BLAKE3, DEFAULT_TOKENIZER_PATH, KeywordIndex,
        ingest_with_chunker,
    };
    use std::path::Path;

    let fixture = temp_fixture("eval-ws-gap");
    let docs = fixture.join("docs");
    let data = fixture.join("data");
    fs::create_dir_all(&docs).unwrap();

    let p1 = "alpha bravo charlie delta echo foxtrot golf hotel india juliet.";
    let p2 = "kilo lima mike november oscar papa quebec romeo sierra tango.";
    let p3 = "uniform victor whiskey xray yankee zulu november oscar papa.";
    let body = format!("# GapTest\n\n{before_first}{p1}{after_first}\n\n{p2}\n\n{p3}\n");
    fs::write(docs.join("gap.md"), &body).unwrap();

    // Force each paragraph into its own chunk to leave a gap between their citations.
    let chunker = Chunker::from_pinned_file(
        Path::new(DEFAULT_TOKENIZER_PATH),
        DEFAULT_TOKENIZER_BLAKE3,
        24,
    )
    .unwrap()
    .with_keyword_context(false);
    ingest_with_chunker(&docs, "ws", "book", &data, &chunker).unwrap();
    KeywordIndex::build_from_sqlite(&data).unwrap();

    let rev = blake3::hash(body.as_bytes())
        .to_hex()
        .to_string();
    let p1_start = body
        .find(p1)
        .unwrap();
    let p2_end = body
        .find(p2)
        .unwrap()
        + p2.len();
    let p3_end = body
        .find(p3)
        .unwrap()
        + p3.len();

    let questions_path = fixture.join("questions.jsonl");
    fs::write(
        &questions_path,
        format!(
            "{}\n{}\n",
            serde_json::json!({
                "id": "ws-bridge",
                "split": "dev",
                "category": "concept",
                "origin": "manual",
                "tenant": "ws",
                "question": "alpha kilo",
                "answerable": true,
                "evidence": [{
                    "source": "book",
                    "path": "gap.md",
                    "revision": rev,
                    "start_byte": p1_start,
                    "end_byte": p2_end,
                    "grade": 3
                }]
            }),
            serde_json::json!({
                "id": "non-ws-gap",
                "split": "dev",
                "category": "concept",
                "origin": "manual",
                "tenant": "ws",
                "question": "alpha uniform",
                "answerable": true,
                "evidence": [{
                    "source": "book",
                    "path": "gap.md",
                    "revision": rev,
                    "start_byte": p1_start,
                    "end_byte": p3_end,
                    "grade": 3
                }]
            }),
        ),
    )
    .unwrap();
    let config_path = fixture.join("eval.toml");
    fs::write(
        &config_path,
        format!(
            "questions_path = {:?}\ndata_dir = {:?}\nmodes = ['bm25']\nsplit = 'dev'\nresult_limit = 2\n",
            questions_path, data
        ),
    )
    .unwrap();

    let report = run_eval(&EvalConfig::from_file(&config_path).unwrap()).unwrap();
    let mode = &report.modes[0];
    let bridged = mode
        .per_question
        .iter()
        .find(|item| item.id == "ws-bridge")
        .unwrap();
    let missing_middle = mode
        .per_question
        .iter()
        .find(|item| item.id == "non-ws-gap")
        .unwrap();

    // Invisible gaps preserve exact citation ranges and strict single-chunk nDCG.
    assert_eq!(bridged.covered_spans, 1);
    assert_eq!(bridged.recall_at_k, Some(1.0));
    assert_eq!(bridged.hit_at_k, Some(1.0));
    assert_eq!(bridged.mrr, Some(0.5));
    assert_eq!(bridged.ndcg_at_k, None);
    assert_eq!(
        bridged
            .candidates
            .len(),
        2
    );
    assert!(
        bridged.candidates[0].end_byte < bridged.candidates[1].start_byte
            || bridged.candidates[1].end_byte < bridged.candidates[0].start_byte
    );

    // Skipping the non-whitespace middle paragraph must not bridge.
    assert_eq!(missing_middle.covered_spans, 0);
    assert_eq!(missing_middle.recall_at_k, Some(0.0));
    assert_eq!(missing_middle.hit_at_k, Some(0.0));
    assert_eq!(missing_middle.ndcg_at_k, None);

    fs::remove_dir_all(fixture).unwrap();
}
