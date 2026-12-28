use std::fs;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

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
fn cached_context_updates_index_inputs_without_changing_source_bytes() {
    let fixture = temp_fixture("context-labels");
    let docs = fixture.join("docs");
    let data = fixture.join("data");
    let labels = fixture.join("labels.jsonl");
    fs::create_dir(&docs).unwrap();
    let source = "Original passage.";
    fs::write(docs.join("passage.txt"), source).unwrap();

    let write_label = |label: &str, heading: &str| {
        fs::write(
            &labels,
            serde_json::json!({
                "source_id": "book",
                "relative_path": "passage.txt",
                "start_byte": 0,
                "end_byte": source.len(),
                "content_hash": blake3::hash(source.as_bytes()).to_hex().to_string(),
                "heading": heading,
                "label": label,
            })
            .to_string(),
        )
        .unwrap();
    };
    let ingest = || {
        Command::new(env!("CARGO_BIN_EXE_hrr"))
            .arg("--data-dir")
            .arg(&data)
            .arg("--json")
            .arg("ingest")
            .arg(&docs)
            .args(["--tenant", "ws", "--source", "book", "--context-labels"])
            .arg(&labels)
            .output()
            .unwrap()
    };

    let index = data.join("keyword-index/corpus.blake3");
    write_label("firstlabel", "passage.txt");
    let first = ingest();
    assert!(
        first
            .status
            .success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let fingerprint = fs::read(&index).unwrap();

    let search = |query| {
        let result = Command::new(env!("CARGO_BIN_EXE_hrr"))
            .arg("--data-dir")
            .arg(&data)
            .args([
                "--json", "search", query, "--tenant", "ws", "--source", "book",
            ])
            .output()
            .unwrap();
        assert!(
            result
                .status
                .success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&result.stdout).unwrap()
    };
    let label_hit = search("firstlabel");
    let body_hit = search("Original");
    let label_score = label_hit["results"][0]["score"]
        .as_f64()
        .unwrap();
    let body_score = body_hit["results"][0]["score"]
        .as_f64()
        .unwrap();
    assert!((label_score / body_score - 0.25).abs() < 1e-6);

    let combined_hit = search("Original firstlabel");
    let combined_score = combined_hit["results"][0]["score"]
        .as_f64()
        .unwrap();
    assert!((combined_score - (body_score + label_score)).abs() < 1e-6);

    let repeated = ingest();
    assert!(
        repeated
            .status
            .success()
    );
    let report: serde_json::Value = serde_json::from_slice(&repeated.stdout).unwrap();
    assert_eq!(report["unchanged"], 1);

    let long_label = format!("secondlabel {}", "extra ".repeat(600));
    write_label(&long_label, "passage.txt");
    let updated = ingest();
    assert!(
        updated
            .status
            .success(),
        "{}",
        String::from_utf8_lossy(&updated.stderr)
    );
    let updated_fingerprint = fs::read(&index).unwrap();
    assert_ne!(updated_fingerprint, fingerprint);
    let db = rusqlite::Connection::open(data.join("corpus.sqlite3")).unwrap();
    let (body, start, end, prefix, tokens): (Vec<u8>, i64, i64, String, i64) = db
        .query_row(
            "SELECT original, start_byte, end_byte, context_prefix, token_count
         FROM chunks JOIN documents USING (tenant_id, source_id, relative_path, revision)",
            [],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            },
        )
        .unwrap();
    assert_eq!(&body[start as usize..end as usize], source.as_bytes());
    assert!(prefix.starts_with("secondlabel "));
    assert!(tokens <= 512);

    let mut record: serde_json::Value =
        serde_json::from_slice(&fs::read(&labels).unwrap()).unwrap();
    let ingest_record = |row: &serde_json::Value| {
        fs::write(&labels, row.to_string()).unwrap();
        ingest()
    };
    let hashes = || {
        db.query_row(
            "SELECT keyword_input_hash, vector_input_hash FROM chunks",
            [],
            |row| Ok((row.get::<_, Vec<u8>>(0)?, row.get::<_, Vec<u8>>(1)?)),
        )
        .unwrap()
    };
    let labeled = hashes();
    record["questions"] =
        serde_json::json!(["What is quasar?", "How is it used?", "Why choose it?"]);
    assert!(
        ingest_record(&record)
            .status
            .success()
    );
    let with_questions = hashes();
    assert_eq!(labeled.0, with_questions.0);
    assert_ne!(labeled.1, with_questions.1);
    assert_eq!(search("quasar")["results"], serde_json::json!([]));

    record["label"] = "replacementlabel".into();
    assert!(
        ingest_record(&record)
            .status
            .success()
    );
    let relabeled = hashes();
    assert_ne!(relabeled.0, with_questions.0);
    assert_eq!(relabeled.1, with_questions.1);
    record["questions"][0] = "What is a nebula?".into();
    assert!(
        ingest_record(&record)
            .status
            .success()
    );
    assert_ne!(hashes().1, relabeled.1);
    record["questions"][0] = "How is it used?".into();
    assert!(
        !ingest_record(&record)
            .status
            .success()
    );

    write_label(&long_label, "passage.txt");
    assert!(
        ingest()
            .status
            .success()
    );
    assert_eq!(hashes(), labeled);
    assert_eq!(
        db.query_row("SELECT count(*) FROM chunk_questions", [], |row| row
            .get::<_, i64>(0))
            .unwrap(),
        0
    );

    write_label("incorrect", "Wrong heading");
    let failed = ingest();
    assert_eq!(
        failed
            .status
            .code(),
        Some(2)
    );
    assert!(String::from_utf8_lossy(&failed.stderr).contains("missing context label"));
    assert_eq!(fs::read(index).unwrap(), updated_fingerprint);
    drop(db);
    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn all_failed_first_import_exits_three_and_emits_failure_report() {
    let fixture = temp_fixture("cli-all-failed");
    let docs = fixture.join("docs");
    let data = fixture.join("data");
    fs::create_dir_all(&docs).unwrap();
    fs::write(docs.join("bad.md"), [0xff, 0xfe, 0xfd]).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_hrr"))
        .args([
            "--data-dir",
            data.to_str()
                .unwrap(),
            "--json",
            "ingest",
            docs.to_str()
                .unwrap(),
            "--tenant",
            "ws-a",
            "--source",
            "book",
        ])
        .output()
        .unwrap();

    assert_eq!(
        output
            .status
            .code(),
        Some(3),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let payload: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(payload["added"], 0);
    assert_eq!(payload["failed"], 1);
    assert_eq!(payload["failures"][0]["path"], "bad.md");
    assert!(
        !data
            .join("keyword-index")
            .exists()
    );

    fs::remove_dir_all(fixture).unwrap();
}

#[cfg(feature = "embeddings")]
#[test]
fn device_and_batch_size_flags_validate_before_loading_the_runtime() {
    let fixture = temp_fixture("cli-device-args");
    let config = fixture.join("bm25-eval.toml");
    let questions = fixture.join("questions.jsonl");
    fs::write(&questions, "").unwrap();
    fs::write(
        &config,
        format!("questions_path = {questions:?}\nmodes = ['bm25']\n"),
    )
    .unwrap();

    for args in [
        vec![
            "search",
            "Tokio",
            "--tenant",
            "ws",
            "--mode",
            "bm25",
            "--rerank-depth",
            "20",
        ],
        vec![
            "search",
            "Tokio",
            "--tenant",
            "ws",
            "--mode",
            "vector",
            "--rerank-depth",
            "20",
        ],
        vec![
            "search",
            "Tokio",
            "--tenant",
            "ws",
            "--mode",
            "hybrid",
            "--rerank-depth",
            "101",
        ],
        vec![
            "search",
            "Tokio",
            "--tenant",
            "ws",
            "--mode",
            "hybrid",
            "--rerank-depth",
            "0",
        ],
        vec![
            "eval",
            "--config",
            config
                .to_str()
                .unwrap(),
            "--rerank-depth",
            "20",
        ],
        vec!["build-vectors", "--batch-size", "0"],
        vec!["build-vectors", "--batch-size", "65"],
        vec![
            "search", "Tokio", "--tenant", "ws", "--mode", "bm25", "--device", "cuda",
        ],
        vec![
            "eval",
            "--config",
            config
                .to_str()
                .unwrap(),
            "--device",
            "auto",
        ],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_hrr"))
            .args(&args)
            .output()
            .unwrap();
        assert_eq!(
            output
                .status
                .code(),
            Some(2),
            "args={args:?}, stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fs::remove_dir_all(fixture).unwrap();
}

#[cfg(feature = "embeddings")]
#[test]
#[ignore = "requires Qwen3, prepared Nemotron assets and ONNX Runtime CPU library"]
fn vector_cli_builds_searches_evaluates_and_rejects_a_stale_snapshot() {
    let fixture = temp_fixture("cli-vector");
    let data = fixture.join("data");
    let docs = fixture.join("docs");
    fs::create_dir(&docs).unwrap();
    let passage = "# Tokio channels\n\nUse a channel to send messages between tasks.";
    fs::write(docs.join("channels.md"), format!("{passage}\n")).unwrap();

    fs::write(
        docs.join("runtime.txt"),
        "Tokio runs asynchronous Rust programs.",
    )
    .unwrap();

    let command = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_hrr"));
        command
            .arg("--data-dir")
            .arg(&data);
        command
    };
    let run = |args: &[&str]| {
        command()
            .arg("--json")
            .args(args)
            .output()
            .unwrap()
    };
    let checked = |args: &[&str]| {
        let output = run(args);
        assert!(
            output
                .status
                .success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()
    };
    let ingest = [
        "ingest",
        docs.to_str()
            .unwrap(),
        "--tenant",
        "rust",
        "--source",
        "tokio",
    ];
    checked(&ingest);
    let copies = fixture.join("copies");
    fs::create_dir(&copies).unwrap();
    fs::write(copies.join("copy.md"), format!("{passage}\n")).unwrap();
    checked(&[
        "ingest",
        copies
            .to_str()
            .unwrap(),
        "--tenant",
        "rust",
        "--source",
        "copies",
    ]);
    let build = checked(&["build-vectors"]);
    assert_eq!(
        build["snapshot"]
            .as_str()
            .unwrap(),
        data.join("vectors")
            .to_str()
            .unwrap()
    );

    let search = |tenant, source| {
        [
            "search",
            "How do I send messages between tasks?",
            "--tenant",
            tenant,
            "--source",
            source,
            "--mode",
            "vector",
            "--limit",
            "1",
            "--explain",
        ]
    };
    let result = checked(&search("rust", "tokio"));
    assert_eq!(result["results"][0]["source"], "tokio");
    assert_eq!(result["results"][0]["path"], "channels.md");
    assert_eq!(result["results"][0]["text"], passage);
    assert!(result["results"][0]["revision"].is_string());
    assert!(result["embedding_ms"].is_number());
    assert!(result["vector_ms"].is_number());
    let vec_explain = &result["results"][0]["explain"];
    assert_eq!(vec_explain["similarity"], result["results"][0]["score"]);
    assert_eq!(vec_explain["gap_from_top"], 0.0);
    assert_eq!(vec_explain["heading_path_json"], "[\"Tokio channels\"]");
    assert_eq!(vec_explain["context_prefix"], "Tokio channels");
    assert!(
        vec_explain["token_count"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert_eq!(vec_explain["byte_len"], passage.len());

    let plain_vec = checked(&[
        "search",
        "How do I send messages between tasks?",
        "--tenant",
        "rust",
        "--source",
        "tokio",
        "--mode",
        "vector",
        "--limit",
        "1",
    ]);
    assert!(
        plain_vec
            .get("embedding_ms")
            .is_none()
    );
    assert!(
        plain_vec
            .get("vector_ms")
            .is_none()
    );
    assert!(
        plain_vec["results"][0]
            .get("explain")
            .is_none()
    );
    for (tenant, source) in [("other", "tokio"), ("rust", "other")] {
        assert_eq!(
            checked(&search(tenant, source))["results"],
            serde_json::json!([])
        );
    }

    for mode in ["bm25", "vector"] {
        for tenant in ["rust", "other"] {
            let output = command()
                .args([
                    "search",
                    "Tokio",
                    "--tenant",
                    tenant,
                    "--source",
                    "tokio",
                    "--mode",
                    mode,
                    "--explain",
                ])
                .output()
                .unwrap();
            assert!(
                output
                    .status
                    .success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let text = String::from_utf8(output.stdout).unwrap();
            if tenant == "rust" {
                assert!(text.contains("tokio / channels.md [0..63]"));
                assert!(text.contains(&format!("\n\n{passage}\n\n")));
                assert!(text.contains("\n\n[2]"));
                assert!(text.contains("\n\nTimings\n"));
            } else {
                assert!(text.starts_with("No matches.\n\nTimings\n"));
            }
            if mode == "vector" {
                assert!(text.contains("\n  embedding_ms:") && text.contains("\n  vector_ms:"));
            } else {
                assert!(text.contains("\n  keyword_ms:"));
            }
        }
    }

    let hybrid = [
        "search",
        "How do I send messages between tasks?",
        "--tenant",
        "rust",
        "--source",
        "tokio",
        "--mode",
        "hybrid",
        "--explain",
    ];
    let default_hybrid = checked(&hybrid);
    let first = &default_hybrid["results"][0];
    assert_eq!(first["path"], "channels.md");
    assert_eq!(first["text"], passage);
    assert_eq!(first["bm25_rank"], 1);
    assert_eq!(first["vector_rank"], 1);
    assert_eq!(default_hybrid["fusion"], "rrf");
    assert_eq!(default_hybrid["bm25_weight"], 1.0);
    assert_eq!(default_hybrid["vector_weight"], 1.0);
    assert_eq!(first["fusion_score"], 2.0 / 61.0);
    assert_eq!(first["score"], first["rerank_score"]);
    assert_eq!(default_hybrid["reranker"]["depth"], 20);
    assert!(
        default_hybrid["reranker"]["count"]
            .as_u64()
            .unwrap()
            > 0
    );

    let mut minmax = hybrid.to_vec();
    minmax.extend(["--alpha", "0.5"]);
    let convex = checked(&minmax);
    assert_eq!(convex["fusion"], "minmax");
    assert_eq!(convex["alpha"], 0.5);
    assert_eq!(convex["results"][0]["fusion_score"], 1.0);

    assert_eq!(
        first["citations"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let mut combined = hybrid.to_vec();
    let budget = first["token_count"].to_string();
    combined.extend(["--source", "copies", "--limit", "1", "--budget", &budget]);
    let packed = checked(&combined);
    assert_eq!(packed["context"], passage);
    assert_eq!(packed["token_count"], first["token_count"]);
    assert_eq!(
        packed["results"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let mut citation_paths: Vec<_> = packed["results"][0]["citations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|citation| {
            citation["path"]
                .as_str()
                .unwrap()
        })
        .collect();
    citation_paths.sort_unstable();
    assert_eq!(citation_paths, ["channels.md", "copy.md"]);

    let mut too_small = hybrid.to_vec();
    too_small.extend(["--budget", "1"]);
    let packed = checked(&too_small);
    assert_eq!(packed["context"], "");
    assert_eq!(packed["token_count"], 0);
    assert_eq!(packed["results"], serde_json::json!([]));
    too_small.pop();
    too_small.push("0");
    assert_eq!(
        run(&too_small)
            .status
            .code(),
        Some(2)
    );

    let mut weighted = hybrid.to_vec();
    weighted.extend(["--bm25-weight", "2", "--vector-weight", "0.5"]);
    let weighted = checked(&weighted);
    assert_eq!(
        weighted["results"][0]["fusion_score"]
            .as_f64()
            .unwrap(),
        2.0 / 61.0 + 0.5 / 61.0
    );

    for (position, value) in [(3, "other-tenant"), (5, "other-source")] {
        let mut wrong_scope = hybrid;
        wrong_scope[position] = value;
        assert_eq!(checked(&wrong_scope)["results"], serde_json::json!([]));
    }

    let mut invalid_weights = hybrid.to_vec();
    invalid_weights.extend(["--bm25-weight", "0", "--vector-weight", "0"]);
    assert_eq!(
        run(&invalid_weights)
            .status
            .code(),
        Some(2)
    );

    let citation = &result["results"][0];
    let question = serde_json::json!({
        "id": "channel",
        "split": "dev",
        "category": "procedure",
        "origin": "manual",
        "tenant": "rust",
        "sources": ["tokio"],
        "question": "How do I send messages between tasks?",
        "answerable": true,
        "evidence": [{
            "source": "tokio",
            "path": "channels.md",
            "revision": citation["revision"],
            "start_byte": citation["start_byte"],
            "end_byte": citation["end_byte"],
            "grade": 3
        }]
    });
    let questions = fixture.join("questions.jsonl");
    let config = fixture.join("eval.toml");
    fs::write(&questions, format!("{question}\n")).unwrap();
    fs::write(&config, format!(
        "questions_path = {:?}\nmodes = ['bm25', 'vector', 'hybrid']\ncandidate_limit = 1\nresult_limit = 1\n",
        questions
    )).unwrap();
    let eval = [
        "eval",
        "--config",
        config
            .to_str()
            .unwrap(),
    ];
    let report = checked(&eval);
    assert_eq!(report["vector"]["device"], "cpu");
    assert_eq!(
        report["vector"]["model"],
        "onnx-community/Qwen3-Embedding-0.6B-ONNX"
    );
    assert_eq!(
        report["vector"]["model_revision"],
        "c25a394dd583836952667c12f008335071b3f43d"
    );
    assert_eq!(report["modes"][0]["mode"], "bm25");
    assert_eq!(report["modes"][1]["mode"], "vector");
    assert_eq!(report["modes"][2]["mode"], "hybrid");
    for mode in [0, 1, 2] {
        let metrics = &report["modes"][mode];
        assert_eq!(metrics["status"], "ok");
        assert_eq!(metrics["mean_hit_at_k"], 1.0);
        assert_eq!(metrics["mean_mrr"], 1.0);
        assert_eq!(
            metrics["per_question"][0]["candidates"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            metrics["per_question"][0]["candidates"][0]["revision"],
            citation["revision"]
        );
    }
    assert_eq!(report["reranker"]["depth"], 20);
    assert_eq!(report["hybrid"]["fusion"], "rrf");
    assert_eq!(report["hybrid"]["packed"]["mean_hit_at_k"], 1.0);
    assert_eq!(report["hybrid"]["lost_spans"], 0);
    assert_eq!(report["hybrid"]["gained_spans"], 0);

    let mut small_eval = eval.to_vec();
    small_eval.extend([
        "--rerank-depth",
        "1",
        "--fusion",
        "rrf",
        "--budget",
        "1",
        "--bm25-weight",
        "0.5",
        "--vector-weight",
        "2",
    ]);
    let packed = checked(&small_eval);
    assert_eq!(packed["reranker"]["depth"], 1);
    assert_eq!(packed["modes"][2]["mean_hit_at_k"], 1.0);
    assert_eq!(packed["hybrid"]["packed"]["mean_hit_at_k"], 0.0);
    assert_eq!(packed["hybrid"]["per_question"][0]["token_count"], 0);
    assert_eq!(packed["hybrid"]["lost_spans"], 1);
    assert_eq!(packed["hybrid"]["bm25_weight"], 0.5);
    assert_eq!(packed["hybrid"]["vector_weight"], 2.0);
    assert_eq!(packed["hybrid"]["budget"], 1);

    let mut with_copy = question.clone();
    with_copy["sources"] = serde_json::json!(["tokio", "copies"]);
    fs::write(&questions, format!("{with_copy}\n")).unwrap();
    let duplicate_config = fixture.join("duplicate-eval.toml");
    fs::write(
        &duplicate_config,
        format!(
            "questions_path = {:?}\nmodes = ['hybrid']\ncandidate_limit = 2\nresult_limit = 2\n",
            questions
        ),
    )
    .unwrap();
    let duplicate_report = checked(&[
        "eval",
        "--config",
        duplicate_config
            .to_str()
            .unwrap(),
    ]);
    let raw = &duplicate_report["modes"][0];
    assert_eq!(raw["per_question"][0]["duplicate_slots"], 1);
    assert_eq!(raw["total_duplicate_slots"], 1);
    assert_eq!(
        duplicate_report["hybrid"]["packed"]["total_duplicate_slots"],
        0
    );

    let mut oversized = question.clone();
    oversized["question"] = "channel "
        .repeat(1024)
        .into();
    fs::write(&questions, format!("{oversized}\n")).unwrap();
    let invalid = run(&eval);
    assert_eq!(
        invalid
            .status
            .code(),
        Some(2)
    );
    assert!(
        invalid
            .stdout
            .is_empty()
    );
    assert!(
        String::from_utf8_lossy(&invalid.stderr).contains("embedding evaluation question channel")
    );
    fs::write(&questions, format!("{question}\n")).unwrap();

    fs::write(
        docs.join("new.txt"),
        "An added passage changes this corpus.",
    )
    .unwrap();
    checked(&ingest);
    let stale = run(&search("rust", "tokio"));
    assert_eq!(
        stale
            .status
            .code(),
        Some(1)
    );
    assert!(
        stale
            .stdout
            .is_empty()
    );
    assert!(
        String::from_utf8_lossy(&stale.stderr)
            .contains("vector snapshot does not match this corpus")
    );

    let stale_hybrid = run(&hybrid);
    assert_eq!(
        stale_hybrid
            .status
            .code(),
        Some(1)
    );
    assert!(
        stale_hybrid
            .stdout
            .is_empty()
    );
    assert!(
        String::from_utf8_lossy(&stale_hybrid.stderr)
            .contains("vector snapshot does not match this corpus")
    );

    let stale_eval = run(&eval);
    assert_eq!(
        stale_eval
            .status
            .code(),
        Some(1)
    );
    assert!(
        stale_eval
            .stdout
            .is_empty()
    );
    assert!(
        String::from_utf8_lossy(&stale_eval.stderr)
            .contains("vector snapshot does not match this corpus")
    );

    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn bm25_explain_reports_real_term_contributions_and_preserves_plain_output() {
    let fixture = temp_fixture("cli-bm25-explain");
    let docs = fixture.join("docs");
    let data = fixture.join("data");
    let body_only_data = fixture.join("body-only");
    let label_data = fixture.join("label-data");
    let labels = fixture.join("labels.jsonl");
    fs::create_dir_all(&docs).unwrap();
    let doc_text = "# CargoGuide\n\nRun a single package test.\n\n```rust\nfn main() {}\n```\n";
    fs::write(docs.join("guide.md"), doc_text).unwrap();

    let run_hrr = |data_dir: &std::path::Path, args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_hrr"))
            .arg("--data-dir")
            .arg(data_dir)
            .args(args)
            .output()
            .unwrap();
        assert!(
            output
                .status
                .success(),
            "args={args:?}, stderr={}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    };

    run_hrr(
        &data,
        &[
            "--json",
            "ingest",
            docs.to_str()
                .unwrap(),
            "--tenant",
            "ws",
            "--source",
            "book",
        ],
    );

    // Non-explain JSON omits explain keys and timings.
    let plain_json: serde_json::Value = serde_json::from_str(&run_hrr(
        &data,
        &[
            "--json",
            "search",
            "CargoGuide single rust missingword",
            "--tenant",
            "ws",
            "--source",
            "book",
        ],
    ))
    .unwrap();
    assert!(
        plain_json
            .get("keyword_ms")
            .is_none()
    );
    assert!(
        plain_json
            .get("query_terms")
            .is_none()
    );
    assert!(
        plain_json["results"][0]
            .get("explain")
            .is_none()
    );

    // Explain JSON preserves existing keys and distinguishes heading/body/code_lang.
    let explain_json: serde_json::Value = serde_json::from_str(&run_hrr(
        &data,
        &[
            "--json",
            "search",
            "CargoGuide single rust missingword",
            "--tenant",
            "ws",
            "--source",
            "book",
            "--explain",
        ],
    ))
    .unwrap();
    assert_eq!(
        explain_json["query_terms"],
        serde_json::json!(["cargoguide", "missingword", "rust", "single"])
    );
    assert!(explain_json["keyword_ms"].is_number());
    assert_eq!(explain_json["search_label_weight"], 0.25);

    let results = explain_json["results"]
        .as_array()
        .unwrap();
    assert_eq!(results.len(), 1);
    let hit = &results[0];
    assert_eq!(hit["score"], plain_json["results"][0]["score"]);
    let explain = &hit["explain"];
    assert_eq!(explain["keyword_context_indexed"], true);
    assert_eq!(explain["has_search_label"], false);
    assert_eq!(explain["absent_terms"], serde_json::json!(["missingword"]));

    let score = hit["score"]
        .as_f64()
        .unwrap();
    let term_sum = explain["term_score_sum"]
        .as_f64()
        .unwrap();
    assert!((score - term_sum).abs() < 1e-5);

    let matched = explain["matched_terms"]
        .as_array()
        .unwrap();
    let find = |name| {
        matched
            .iter()
            .find(|item| item["term"] == name)
            .unwrap()
    };
    // Chunk 1 includes the literal `# CargoGuide` heading in its body range AND keeps
    // the full `heading_path` in `heading_context` so chunk 1 is not starved in BM25 v3.
    assert_eq!(find("cargoguide")["in_heading_context"], true);
    assert_eq!(find("cargoguide")["in_body"], true);
    assert_eq!(find("single")["in_body"], true);
    assert_eq!(find("single")["in_heading_context"], false);
    // Intact fenced code blocks keep the language tag inside the body itself.
    assert_eq!(find("rust")["in_body"], true);
    assert_eq!(find("rust")["in_code_language"], false);

    // Text output shows matched sources, absent terms, analyzed terms, and timings.
    let explain_text = run_hrr(
        &data,
        &[
            "search",
            "CargoGuide single missingword",
            "--tenant",
            "ws",
            "--source",
            "book",
            "--explain",
        ],
    );
    assert!(explain_text.contains("matched:"));
    assert!(explain_text.contains("context"));
    assert!(explain_text.contains("body"));
    assert!(explain_text.contains("absent: missingword"));
    assert!(explain_text.contains("Analyzed query terms: cargoguide, missingword, single"));
    assert!(explain_text.contains("Timings\n  keyword_ms:"));

    // --no-keyword-context reports keyword_context_indexed: false and omits heading match.
    run_hrr(
        &body_only_data,
        &[
            "--json",
            "ingest",
            docs.to_str()
                .unwrap(),
            "--tenant",
            "ws",
            "--source",
            "book",
            "--no-keyword-context",
        ],
    );
    let body_only_json: serde_json::Value = serde_json::from_str(&run_hrr(
        &body_only_data,
        &[
            "--json",
            "search",
            "CargoGuide single",
            "--tenant",
            "ws",
            "--source",
            "book",
            "--explain",
        ],
    ))
    .unwrap();
    assert_eq!(
        body_only_json["results"][0]["explain"]["keyword_context_indexed"],
        false
    );
    // `# CargoGuide` is literally inside chunk 1's body range, so it remains matched
    // in `body` even with `--no-keyword-context`.
    assert_eq!(
        body_only_json["results"][0]["explain"]["absent_terms"],
        serde_json::json!([])
    );

    // --context-labels shows boosted search_label_score alongside index_text_score.
    let single_doc = fixture.join("labeled-docs");
    fs::create_dir_all(&single_doc).unwrap();
    let passage = "Original passage.";
    fs::write(single_doc.join("passage.txt"), passage).unwrap();
    fs::write(
        &labels,
        serde_json::json!({
            "source_id": "book",
            "relative_path": "passage.txt",
            "start_byte": 0,
            "end_byte": passage.len(),
            "content_hash": blake3::hash(passage.as_bytes()).to_hex().to_string(),
            "heading": "passage.txt",
            "label": "labelonlytoken Original",
        })
        .to_string(),
    )
    .unwrap();
    run_hrr(
        &label_data,
        &[
            "--json",
            "ingest",
            single_doc
                .to_str()
                .unwrap(),
            "--tenant",
            "ws",
            "--source",
            "book",
            "--context-labels",
            labels
                .to_str()
                .unwrap(),
        ],
    );
    let labeled_json: serde_json::Value = serde_json::from_str(&run_hrr(
        &label_data,
        &[
            "--json",
            "search",
            "Original labelonlytoken",
            "--tenant",
            "ws",
            "--source",
            "book",
            "--explain",
        ],
    ))
    .unwrap();
    let labeled_explain = &labeled_json["results"][0]["explain"];
    assert_eq!(labeled_explain["has_search_label"], true);
    let labeled_terms = labeled_explain["matched_terms"]
        .as_array()
        .unwrap();
    let label_term = labeled_terms
        .iter()
        .find(|item| item["term"] == "labelonlytoken")
        .unwrap();
    assert_eq!(label_term["index_text_score"], 0.0);
    assert!(
        label_term["search_label_score"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    let combined_term = labeled_terms
        .iter()
        .find(|item| item["term"] == "original")
        .unwrap();
    let body_score = combined_term["index_text_score"]
        .as_f64()
        .unwrap();
    let label_score = combined_term["search_label_score"]
        .as_f64()
        .unwrap();
    let combined_score = combined_term["contribution"]
        .as_f64()
        .unwrap();
    assert!(body_score > 0.0);
    assert!(label_score > 0.0);
    assert!((combined_score - (body_score + label_score)).abs() < 1e-6);
    let labeled_score = labeled_json["results"][0]["score"]
        .as_f64()
        .unwrap();
    let labeled_sum = labeled_explain["term_score_sum"]
        .as_f64()
        .unwrap();
    assert!((labeled_score - labeled_sum).abs() < 1e-5);

    let labeled_text = run_hrr(
        &label_data,
        &[
            "search",
            "Original labelonlytoken",
            "--tenant",
            "ws",
            "--source",
            "book",
            "--explain",
        ],
    );
    assert!(labeled_text.contains("label only"));

    // Scoped no-match still reports analyzed terms after Timings.
    let no_match_text = run_hrr(
        &data,
        &[
            "search",
            "CargoGuide",
            "--tenant",
            "other-tenant",
            "--explain",
        ],
    );
    assert!(no_match_text.starts_with("No matches.\n\nTimings\n"));
    assert!(no_match_text.contains("Analyzed query terms: cargoguide"));

    fs::remove_dir_all(fixture).unwrap();
}
