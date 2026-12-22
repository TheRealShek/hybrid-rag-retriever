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
