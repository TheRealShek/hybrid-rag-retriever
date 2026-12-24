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
#[ignore = "requires the pinned BGE model and ONNX Runtime CPU library"]
fn vector_cli_builds_searches_evaluates_and_rejects_a_stale_snapshot() {
    let fixture = temp_fixture("cli-vector");
    let data = fixture.join("data");
    let docs = fixture.join("docs");
    fs::create_dir(&docs).unwrap();
    let passage = "Use a channel to send messages between tasks.";
    fs::write(
        docs.join("channels.md"),
        format!("# Tokio channels\n\n{passage}\n"),
    )
    .unwrap();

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
                assert!(text.contains("tokio / channels.md [18..63]"));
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
    assert_eq!(report["modes"][0]["mode"], "bm25");
    assert_eq!(report["modes"][1]["mode"], "vector");
    for mode in [0, 1] {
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
    assert_eq!(report["modes"][2]["status"], "unavailable");

    let mut oversized = question.clone();
    oversized["question"] = "channel "
        .repeat(512)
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
