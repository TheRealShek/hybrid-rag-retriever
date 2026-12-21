use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use hrr::{
    Chunker, DEFAULT_MAX_TOKENS, DEFAULT_TOKENIZER_BLAKE3, DEFAULT_TOKENIZER_PATH, DocumentFormat,
    ingest, ingest_with_chunker, parse_document,
};
use rusqlite::Connection;

fn default_chunker(max_tokens: usize) -> Chunker {
    Chunker::from_pinned_file(
        Path::new(DEFAULT_TOKENIZER_PATH),
        DEFAULT_TOKENIZER_BLAKE3,
        max_tokens,
    )
    .unwrap()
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
fn labeled_markdown_fixture_preserves_ranges_and_pairs_code_with_intro() {
    let source = "# Ownership\n\n\
## Moves\n\n\
Values in Rust have a single owner at any point in time.\n\n\
Passing a value transfers ownership to the callee unless the type implements Copy.\n\n\
Here is a small move example:\n\n\
```rust\n\
let value = String::from(\"hello\");\n\
let moved = value;\n\
println!(\"{moved}\");\n\
```\n";
    let parsed = parse_document(source, "ownership.md", DocumentFormat::Markdown);
    let chunker = default_chunker(64);
    let chunks = chunker
        .chunk_document(source, &parsed)
        .unwrap();

    assert!(
        chunks.len() >= 2,
        "expected intro + code to move into a fresh chunk"
    );
    for chunk in &chunks {
        assert!(chunk.token_count <= 64);
        assert_eq!(
            chunker
                .count_tokens(&chunk.index_text(source), true)
                .unwrap(),
            chunk.token_count
        );
        assert!(
            !chunk
                .context_prefix
                .starts_with("Ownership > Ownership")
        );
        let original = &source[chunk
            .range
            .clone()];
        assert_eq!(
            chunk.content_hash,
            *blake3::hash(original.as_bytes()).as_bytes()
        );
    }

    let code_chunk = chunks
        .last()
        .unwrap();
    let code_text = &source[code_chunk
        .range
        .clone()];
    assert!(code_text.contains("Here is a small move example:"));
    assert!(code_text.contains("let moved = value;"));
    let heading_labels: Vec<&str> = code_chunk
        .heading_path
        .iter()
        .map(AsRef::as_ref)
        .collect();
    assert_eq!(heading_labels, ["Ownership", "Moves"]);
}

#[test]
fn title_is_deduplicated_while_preserving_the_nearest_heading() {
    let source = "# Rust\n\n## Ownership\n\n### Rust\n\nSame topic.\n";
    let parsed = parse_document(source, "rust.md", DocumentFormat::Markdown);
    let chunker = default_chunker(DEFAULT_MAX_TOKENS);
    let chunks = chunker
        .chunk_document(source, &parsed)
        .unwrap();

    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].context_prefix, "Ownership > Rust");
    let citation_path: Vec<&str> = chunks[0]
        .heading_path
        .iter()
        .map(AsRef::as_ref)
        .collect();
    assert_eq!(citation_path, ["Rust", "Ownership", "Rust"]);

    let long_middle = "middle ".repeat(80);
    let tight = format!("# Rust\n\n## {long_middle}\n\n### Rust\n\nShort text.\n");
    let tight_chunks = chunker
        .chunk_document(
            &tight,
            &parse_document(&tight, "rust.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert_eq!(tight_chunks.len(), 1);
    assert_eq!(tight_chunks[0].context_prefix, "Rust");
}

#[test]
fn oversized_opening_fence_line_reserves_labels_on_continuations() {
    let info = "metadata ".repeat(30);
    let source = format!("# Code\n\n```rust {info}\nlet ok = true;\n```\n");
    let parsed = parse_document(&source, "fence.md", DocumentFormat::Markdown);
    let chunker = default_chunker(32);
    let chunks = chunker
        .chunk_document(&source, &parsed)
        .unwrap();

    assert!(chunks.len() > 2);
    for (index, chunk) in chunks
        .iter()
        .enumerate()
    {
        assert!(chunk.token_count <= 32);
        assert_eq!(
            chunker
                .count_tokens(&chunk.index_text(&source), true)
                .unwrap(),
            chunk.token_count
        );
        if index == 0 {
            assert!(
                chunk
                    .code_language
                    .is_none()
            );
        } else {
            assert_eq!(
                chunk
                    .code_language
                    .as_deref(),
                Some("rust")
            );
        }
    }
}

#[test]
fn oversized_list_pairs_nested_code_with_its_intro_paragraph() {
    let filler = "Filler sentence describing an earlier item in the list. ".repeat(12);
    let source =
        format!("# List\n\n- {filler}\n\n- Intro for example:\n\n  ```rust\n  let x = 1;\n  ```\n");
    let parsed = parse_document(&source, "list.md", DocumentFormat::Markdown);
    let chunker = default_chunker(64);
    let chunks = chunker
        .chunk_document(&source, &parsed)
        .unwrap();

    let paired = chunks
        .iter()
        .find(|chunk| {
            let text = &source[chunk
                .range
                .clone()];
            text.contains("Intro for example:") && text.contains("let x = 1;")
        });
    assert!(
        paired.is_some(),
        "expected nested code block to stay paired with its intro paragraph"
    );
}

#[test]
fn long_nearest_heading_is_trimmed_within_25_percent_on_valid_utf8() {
    let long_outer = "Outer ".repeat(80);
    let long_inner = "café ".repeat(100);
    let source = format!("# {long_outer}\n\n## {long_inner}\n\nShort passage.\n");
    let parsed = parse_document(&source, "long.md", DocumentFormat::Markdown);
    let chunker = default_chunker(DEFAULT_MAX_TOKENS);
    let chunks = chunker
        .chunk_document(&source, &parsed)
        .unwrap();

    assert_eq!(chunks.len(), 1);
    let chunk = &chunks[0];
    let context_tokens = chunker
        .count_tokens(&chunk.context_prefix, false)
        .unwrap();
    assert!(
        context_tokens <= DEFAULT_MAX_TOKENS / 4,
        "context tokens {context_tokens} exceeded 25% cap"
    );
    assert!(
        chunk
            .context_prefix
            .len()
            < long_inner
                .trim()
                .len(),
        "expected nearest heading itself to be trimmed"
    );
    assert!(
        chunk
            .context_prefix
            .starts_with("café")
    );
    assert_eq!(
        chunk
            .heading_path
            .len(),
        2
    );
    assert_eq!(
        &source[chunk
            .range
            .clone()],
        "Short passage."
    );
}

#[test]
fn oversized_prose_code_tilde_fence_and_nested_code_preserve_labels() {
    let long_sentence = "ownership borrowing lifetime café ".repeat(40);
    let mut rust_code = String::from("~~~rust\n");
    for index in 0..30 {
        rust_code.push_str(&format!("let item_{index} = \"value_{index}_café\";\n"));
    }
    rust_code.push_str("~~~\n");
    let long_single_line = format!(
        "```python\nx = \"{}\"\n```\n",
        "café ownership borrowing ".repeat(30)
    );
    let nested_list = format!(
        "- intro item\n\n  ```rust\n{}  ```\n\n- trailing item\n",
        (0..20)
            .map(|index| format!("  let nested_{index} = {index};\n"))
            .collect::<String>()
    );

    let source = format!(
        "# Guide\n\n## Prose\n\n{long_sentence}\n\n## Code\n\n{rust_code}\n{long_single_line}\n## List\n\n{nested_list}"
    );
    let parsed = parse_document(&source, "guide.md", DocumentFormat::Markdown);
    let chunker = default_chunker(64);
    let chunks = chunker
        .chunk_document(&source, &parsed)
        .unwrap();

    assert!(chunks.len() > 6);
    let mut saw_tilde_opening = false;
    let mut saw_rust_continuation = false;
    let mut saw_python_continuation = false;
    let mut saw_nested_continuation = false;

    for chunk in &chunks {
        assert!(chunk.token_count <= 64);
        let original = &source[chunk
            .range
            .clone()];
        assert!(!original.is_empty());
        assert_eq!(
            chunker
                .count_tokens(&chunk.index_text(&source), true)
                .unwrap(),
            chunk.token_count
        );
        if original.starts_with("~~~rust") {
            saw_tilde_opening = true;
            assert!(
                chunk
                    .code_language
                    .is_none(),
                "opening tilde fence must not get a duplicate backtick label"
            );
        }
        if let Some(language) = chunk
            .code_language
            .as_deref()
        {
            assert!(
                chunk
                    .index_text(&source)
                    .contains(&format!("```{language}\n"))
            );
            if language == "rust" {
                saw_rust_continuation = true;
                if original.contains("let nested_") {
                    saw_nested_continuation = true;
                }
            }
            if language == "python" {
                saw_python_continuation = true;
            }
        }
    }

    assert!(saw_tilde_opening);
    assert!(saw_rust_continuation);
    assert!(saw_python_continuation);
    assert!(saw_nested_continuation);
}

#[test]
fn changing_heading_refreshes_input_hashes_while_keeping_content_hash() {
    let chunker = default_chunker(DEFAULT_MAX_TOKENS);
    let first = "# Ownership\n\n## Old Heading\n\nSame passage text.\n";
    let second = "# Ownership\n\n## New Heading\n\nSame passage text.\n";

    let first_chunks = chunker
        .chunk_document(
            first,
            &parse_document(first, "a.md", DocumentFormat::Markdown),
        )
        .unwrap();
    let second_chunks = chunker
        .chunk_document(
            second,
            &parse_document(second, "a.md", DocumentFormat::Markdown),
        )
        .unwrap();

    assert_eq!(first_chunks.len(), 1);
    assert_eq!(second_chunks.len(), 1);
    assert_eq!(first_chunks[0].content_hash, second_chunks[0].content_hash);
    assert_ne!(
        first_chunks[0].keyword_input_hash,
        second_chunks[0].keyword_input_hash
    );
    assert_ne!(
        first_chunks[0].vector_input_hash,
        second_chunks[0].vector_input_hash
    );
}

#[test]
fn repeated_ingest_is_idempotent_shrinking_drops_old_and_config_change_rechunks() {
    let fixture = temp_fixture("chunk-ingest");
    let root = fixture.join("book");
    let data_dir = fixture.join("data");
    fs::create_dir_all(&root).unwrap();

    let file = root.join("chapter.md");
    let long_body = (0..12)
        .map(|i| {
            format!("## Section {i}\n\nParagraph number {i} explains a concrete ownership rule.\n")
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&file, format!("# Book\n\n{long_body}")).unwrap();

    let first = ingest(&root, "rust", "book", &data_dir).unwrap();
    assert_eq!(first.added, 1);
    assert_eq!(first.chunks_written, 12);

    let second = ingest(&root, "rust", "book", &data_dir).unwrap();
    assert_eq!(second.added, 0);
    assert_eq!(second.updated, 0);
    assert_eq!(second.unchanged, 1);
    assert_eq!(second.chunks_written, 0);

    // Same file bytes, different chunking configuration -> rechunk and refresh config_hash.
    let small_chunker = default_chunker(64);
    let rechunked = ingest_with_chunker(&root, "rust", "book", &data_dir, &small_chunker).unwrap();
    assert_eq!(rechunked.added, 0);
    assert_eq!(rechunked.updated, 1);
    assert_eq!(rechunked.unchanged, 0);
    assert_eq!(rechunked.chunks_written, 12);

    let connection = Connection::open(data_dir.join("corpus.sqlite3")).unwrap();
    let stored_config: Vec<u8> = connection
        .query_row(
            "SELECT config_hash FROM document_chunk_state WHERE relative_path = 'chapter.md'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        stored_config.as_slice(),
        small_chunker
            .config_hash()
            .as_slice()
    );

    // Shrink from 12 chunks down to 2.
    fs::write(
        &file,
        "# Book\n\n## Section 0\n\nOnly one.\n\n## Section 1\n\nOnly two.\n",
    )
    .unwrap();
    let shrunk = ingest(&root, "rust", "book", &data_dir).unwrap();
    assert_eq!(shrunk.updated, 1);
    assert_eq!(shrunk.chunks_written, 2);

    let count_after: i64 = connection
        .query_row("SELECT count(*) FROM chunks", [], |row| row.get(0))
        .unwrap();
    assert_eq!(count_after, 2);

    drop(connection);
    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn pinned_tokenizer_rejects_wrong_digest() {
    let error = Chunker::from_pinned_file(
        Path::new(DEFAULT_TOKENIZER_PATH),
        "0000000000000000000000000000000000000000000000000000000000000000",
        DEFAULT_MAX_TOKENS,
    );
    assert!(matches!(error, Err(hrr::ChunkError::DigestMismatch { .. })));
}
