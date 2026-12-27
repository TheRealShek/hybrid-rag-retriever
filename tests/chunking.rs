use std::fmt::Write as _;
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
    // Chunk 1 includes the literal `### Rust` heading in its body range and keeps the
    // full `heading_path` in `context_prefix` (with title deduplicated) so BM25 v3's
    // boosted `heading_context` field does not starve chunk 1 behind chunks 2+.
    assert!(
        source[chunks[0]
            .range
            .clone()]
        .starts_with("### Rust")
    );
    assert_eq!(chunks[0].context_prefix, "Ownership > Rust");
    let citation_path: Vec<&str> = chunks[0]
        .heading_path
        .iter()
        .map(AsRef::as_ref)
        .collect();
    assert_eq!(citation_path, ["Rust", "Ownership", "Rust"]);

    let long_middle = "middle ".repeat(80);
    let tight = format!("# Rust\n\n## {long_middle}\n\n### Rust\n\nShort text.\n");
    let tight_chunks = default_chunker(256)
        .chunk_document(
            &tight,
            &parse_document(&tight, "rust.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert_eq!(tight_chunks.len(), 1);
    assert!(
        tight[tight_chunks[0]
            .range
            .clone()]
        .starts_with("### Rust")
    );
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
    let chunker = default_chunker(256);
    let chunks = chunker
        .chunk_document(&source, &parsed)
        .unwrap();

    assert_eq!(chunks.len(), 1);
    let chunk = &chunks[0];
    let context_tokens = chunker
        .count_tokens(&chunk.context_prefix, false)
        .unwrap();
    assert!(
        context_tokens <= 256 / 4,
        "context tokens {context_tokens} exceeded 25% cap"
    );
    assert!(
        chunk
            .context_prefix
            .len()
            < long_inner
                .trim()
                .len(),
        "expected context prefix itself to be trimmed"
    );
    assert!(
        source[chunk
            .range
            .clone()]
        .contains("café")
    );
    assert_eq!(
        chunk
            .heading_path
            .len(),
        2
    );
    assert!(
        source[chunk
            .range
            .clone()]
        .ends_with("Short passage.")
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
        if original.contains("~~~rust") {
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
    // Changing an ancestor heading keeps chunk 1's body range (which includes the local
    // heading) byte-identical while refreshing both keyword and vector input hashes.
    let first = "# Old Book\n\n## Section\n\nSame passage text.\n";
    let second = "# New Book\n\n## Section\n\nSame passage text.\n";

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

#[test]
fn oversized_blockquote_skips_structural_gaps_and_keeps_code_pairs() {
    let source = "# Derive\n\n\
> [!EXAMPLE]\n\
> First example intro:\n\
>\n\
> ```rust\n\
> struct First;\n\
> ```\n\
>\n\
> ----\n\
>\n\
> Second example intro:\n\
>\n\
> ```rust\n\
> struct Second;\n\
> ```\n";
    let parsed = parse_document(source, "derive.md", DocumentFormat::Markdown);
    let chunker = default_chunker(48);
    let chunks = chunker
        .chunk_document(source, &parsed)
        .unwrap();

    assert!(chunks.len() >= 2);
    let mut prev_end = 0;
    for chunk in &chunks {
        assert!(chunk.token_count <= 48);
        assert!(
            chunk
                .range
                .start
                >= prev_end,
            "chunks must stay ordered and non-overlapping"
        );
        prev_end = chunk
            .range
            .end;
        let text = &source[chunk
            .range
            .clone()];
        assert!(
            text.chars()
                .any(char::is_alphanumeric),
            "unexpected structural-only chunk: {text:?}"
        );
    }

    assert!(
        chunks
            .iter()
            .any(|chunk| {
                let text = &source[chunk
                    .range
                    .clone()];
                text.contains("First example intro:") && text.contains("struct First;")
            })
    );
    assert!(
        chunks
            .iter()
            .any(|chunk| {
                let text = &source[chunk
                    .range
                    .clone()];
                text.contains("Second example intro:") && text.contains("struct Second;")
            })
    );

    // Non-breaking spaces make `-\u{00A0}-\u{00A0}-` ordinary paragraph text, not a rule.
    // Keep the nested code oversized so `push_container_block` evaluates the gap directly.
    let mut nbsp_code = String::new();
    for index in 0..18 {
        let _ = writeln!(nbsp_code, "> let keep_{index} = {index};");
    }
    let nbsp_source = format!("# Quote\n\n> -\u{00A0}-\u{00A0}-\n>\n> ```rust\n{nbsp_code}> ```\n");
    let nbsp_chunks = chunker
        .chunk_document(
            &nbsp_source,
            &parse_document(&nbsp_source, "nbsp.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert!(
        nbsp_chunks
            .iter()
            .any(|chunk| {
                nbsp_source[chunk
                    .range
                    .clone()]
                .contains("-\u{00A0}-\u{00A0}-")
            })
    );
}

#[test]
fn oversized_list_keeps_bullet_and_ordered_markers_with_item_text() {
    let filler = "Earlier list item sentence explaining context. ".repeat(10);
    let source = format!(
        "# Commands\n\n\
- {filler}\n\n\
* Loose star item intro:\n\n\
  ```sh\n\
  cargo check\n\
  ```\n\n\
1. Display the tree:\n\n\
   ```sh\n\
   cargo tree\n\
   ```\n"
    );
    let parsed = parse_document(&source, "commands.md", DocumentFormat::Markdown);
    let chunker = default_chunker(48);
    let chunks = chunker
        .chunk_document(&source, &parsed)
        .unwrap();

    let mut prev_end = 0;
    for chunk in &chunks {
        assert!(chunk.token_count <= 48);
        assert!(
            chunk
                .range
                .start
                >= prev_end
        );
        prev_end = chunk
            .range
            .end;
        let text = &source[chunk
            .range
            .clone()];
        assert!(
            !matches!(text.trim(), "*" | "-" | "+" | "1."),
            "unexpected standalone list marker chunk: {text:?}"
        );
    }

    assert!(
        chunks
            .iter()
            .any(|chunk| {
                let text = &source[chunk
                    .range
                    .clone()];
                text.contains("* Loose star item intro:") && text.contains("cargo check")
            })
    );
    assert!(
        chunks
            .iter()
            .any(|chunk| {
                let text = &source[chunk
                    .range
                    .clone()];
                text.contains("1. Display the tree:") && text.contains("cargo tree")
            })
    );

    // Nested `- 1. ` whose first sentence exceeds the budget must keep the markers with prose.
    let long_item = format!(
        "- 1. {} First sentence ends here. Second sentence.",
        "ownership borrowing lifetime ".repeat(14)
    );
    let nested_chunks = chunker
        .chunk_document(
            &long_item,
            &parse_document(&long_item, "nested.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert!(nested_chunks.len() >= 2);
    let first = &long_item[nested_chunks[0]
        .range
        .clone()];
    assert!(
        first.starts_with("- 1. ownership"),
        "expected nested list marker to stay with item text, got {first:?}"
    );
}

#[test]
fn oversized_code_blocks_rebalance_closing_fence_tails() {
    let chunker = default_chunker(48);
    let mut body = String::new();
    for line_index in 0..20 {
        let _ = writeln!(body, "let value_{line_index} = {line_index};");
    }
    let plain = format!("# Code\n\n```rust\n{body}}}\n```\n");
    let mut quoted_body = String::new();
    for line in body.lines() {
        let _ = writeln!(quoted_body, "> {line}");
    }
    let quoted = format!("# Code\n\n> ```rust\n{quoted_body}> }}\n> ```\n");

    for (filename, source) in [("plain.md", plain), ("quoted.md", quoted)] {
        let parsed = parse_document(&source, filename, DocumentFormat::Markdown);
        let chunks = chunker
            .chunk_document(&source, &parsed)
            .unwrap();
        assert!(chunks.len() >= 2, "expected {filename} to split");
        for chunk in &chunks {
            assert!(chunk.token_count <= 48);
        }
        let last = &source[chunks
            .last()
            .unwrap()
            .range
            .clone()];
        assert!(
            last.contains("```") && last.contains('}') && last.contains("let value_"),
            "expected closing fence and brace to stay with code in {filename}, got {last:?}"
        );
    }

    // Long single code line split by tokens must merge its trailing slice with the closing fence.
    let single_line = format!(
        "# Long\n\n```rust\nlet s = \"{}\";\n```\n",
        "word ".repeat(48)
    );
    let long_chunks = chunker
        .chunk_document(
            &single_line,
            &parse_document(&single_line, "long.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert!(long_chunks.len() >= 2);
    let long_last = &single_line[long_chunks
        .last()
        .unwrap()
        .range
        .clone()];
    assert!(
        long_last.contains("```") && long_last.contains("word"),
        "expected token-split tail to merge with closing fence, got {long_last:?}"
    );
}

#[test]
fn heading_only_update_clears_chunks_and_stays_idempotent() {
    let fixture = temp_fixture("zero-chunks");
    let root = fixture.join("book");
    let data_dir = fixture.join("data");
    fs::create_dir_all(&root).unwrap();
    let file = root.join("chapter.md");
    fs::write(&file, "# Chapter\n\nSome body text.\n").unwrap();

    let first = ingest(&root, "rust", "book", &data_dir).unwrap();
    assert_eq!(first.added, 1);
    assert_eq!(first.chunks_written, 1);

    fs::write(&file, "# Only a heading\n").unwrap();
    let updated = ingest(&root, "rust", "book", &data_dir).unwrap();
    assert_eq!(updated.updated, 1);
    assert_eq!(updated.chunks_written, 0);

    let repeat = ingest(&root, "rust", "book", &data_dir).unwrap();
    assert_eq!(repeat.unchanged, 1);
    assert_eq!(repeat.updated, 0);
    assert_eq!(repeat.chunks_written, 0);

    let connection = Connection::open(data_dir.join("corpus.sqlite3")).unwrap();
    let docs: i64 = connection
        .query_row("SELECT count(*) FROM documents", [], |row| row.get(0))
        .unwrap();
    let states: i64 = connection
        .query_row("SELECT count(*) FROM document_chunk_state", [], |row| {
            row.get(0)
        })
        .unwrap();
    let chunks: i64 = connection
        .query_row("SELECT count(*) FROM chunks", [], |row| row.get(0))
        .unwrap();
    assert_eq!((docs, states, chunks), (1, 1, 0));

    drop(connection);
    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn standalone_html_scaffolding_is_dropped_while_mixed_and_code_html_stay() {
    let long_comment = format!("<!-- {} -->", "obsolete anchor note ".repeat(30));
    let source = format!(
        "# Guide\n\n\
<!-- Old headings. Do not remove or links may break. -->\n\
<a id=\"local-documentation\"></a>\n\n\
## Split Comment\n\n\
{long_comment}\n\n\
## Wrappers\n\n\
<dl>\n\n\
## Mixed Directive\n\n\
<!-- template:attributes -->\n\
r[attributes.codegen.cold]\n\n\
## Option Docs\n\n\
<dl>\n\
<dt>--git</dt>\n\
<dd>Git repository URL to add.</dd>\n\
</dl>\n\n\
## Closing Wrapper\n\n\
</Listing>\n\n\
## Code Literal\n\n\
```html\n\
<!-- keep literal comment -->\n\
<dl>\n\
<a id=\"keep-in-code\"></a>\n\
</dl>\n\
```\n"
    );
    let parsed = parse_document(&source, "guide.md", DocumentFormat::Markdown);
    let chunker = default_chunker(48);
    let chunks = chunker
        .chunk_document(&source, &parsed)
        .unwrap();

    for chunk in &chunks {
        let text = source[chunk
            .range
            .clone()]
        .trim();
        assert!(!text.contains("Old headings. Do not remove"));
        assert!(!text.contains("obsolete anchor note"));
        assert!(!matches!(text, "<dl>" | "</dl>" | "</Listing>"));
    }

    assert!(
        chunks
            .iter()
            .any(|chunk| {
                source[chunk
                    .range
                    .clone()]
                .contains("r[attributes.codegen.cold]")
            })
    );
    assert!(
        chunks
            .iter()
            .any(|chunk| {
                let text = &source[chunk
                    .range
                    .clone()];
                text.contains("--git") && text.contains("Git repository URL")
            })
    );
    assert!(
        chunks
            .iter()
            .any(|chunk| {
                let text = &source[chunk
                    .range
                    .clone()];
                text.contains("<!-- keep literal comment -->") && text.contains("keep-in-code")
            })
    );
}

#[test]
fn scaffolding_only_document_keeps_bytes_with_zero_chunks() {
    let fixture = temp_fixture("scaffolding-only");
    let root = fixture.join("book");
    let data_dir = fixture.join("data");
    fs::create_dir_all(&root).unwrap();
    let original = "<!-- only comment -->\n<a id=\"anchor\"></a>\n</dl>\n";
    fs::write(root.join("scaffolding.md"), original).unwrap();

    let report = ingest(&root, "rust", "book", &data_dir).unwrap();
    assert_eq!(report.added, 1);
    assert_eq!(report.chunks_written, 0);

    let connection = Connection::open(data_dir.join("corpus.sqlite3")).unwrap();
    let stored: Vec<u8> = connection
        .query_row(
            "SELECT original FROM documents WHERE relative_path = 'scaffolding.md'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    let chunk_count: i64 = connection
        .query_row("SELECT count(*) FROM chunks", [], |row| row.get(0))
        .unwrap();
    assert_eq!(stored, original.as_bytes());
    assert_eq!(chunk_count, 0);

    drop(connection);
    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn short_opening_fence_stays_attached_to_oversized_first_code_line() {
    let error_line = format!(
        "error[E0277]: {}",
        "very_long_trait_bound_segment_".repeat(18)
    );
    let source = format!("# Streams\n\n```text\n{error_line}\n```\n");
    let parsed = parse_document(&source, "streams.md", DocumentFormat::Markdown);
    let chunker = default_chunker(48);
    let chunks = chunker
        .chunk_document(&source, &parsed)
        .unwrap();

    assert!(chunks.len() >= 2);
    let first = &source[chunks[0]
        .range
        .clone()];
    assert!(
        first.starts_with("```text\nerror[E0277]:"),
        "expected opening fence to stay attached to first code line, got {first:?}"
    );
    assert!(
        chunks[0]
            .code_language
            .is_none()
    );
    for chunk in &chunks[1..] {
        assert_eq!(
            chunk
                .code_language
                .as_deref(),
            Some("text")
        );
        assert!(chunk.token_count <= 48);
    }
    let last = &source[chunks
        .last()
        .unwrap()
        .range
        .clone()];
    assert!(
        last.contains("```") && last.contains("segment"),
        "expected closing fence to stay attached to code, got {last:?}"
    );
}

#[test]
fn scaffolding_scanner_handles_malformed_whitespace_and_quoted_html() {
    let source = "# Edge\n\n\
<a id=\"ws\"> </a>\n\n\
## Malformed\n\n\
<a foo\">\"bar></a>\n\n\
## Quoted Attr\n\n\
<span title=\"<dl>\">Keep me</span>\n\n\
## Unterminated\n\n\
<!-- <dl> unterminated note\n\
";
    let parsed = parse_document(source, "edge.md", DocumentFormat::Markdown);
    let chunker = default_chunker(48);
    let chunks = chunker
        .chunk_document(source, &parsed)
        .unwrap();

    for chunk in &chunks {
        let text = source[chunk
            .range
            .clone()]
        .trim();
        assert!(
            !text.contains("id=\"ws\""),
            "expected whitespace-only anchor to be dropped, got {text:?}"
        );
    }
    assert!(
        chunks
            .iter()
            .any(|chunk| {
                source[chunk
                    .range
                    .clone()]
                .contains("Keep me")
            })
    );
    assert!(
        chunks
            .iter()
            .any(|chunk| {
                source[chunk
                    .range
                    .clone()]
                .contains("unterminated note")
            })
    );
}

#[test]
fn nbsp_before_dashes_in_blockquote_and_deep_fence_at_min_budget() {
    let mut code = String::new();
    for index in 0..18 {
        let _ = writeln!(code, "> let keep_{index} = {index};");
    }
    let nbsp_quote = format!("# Quote\n\n> ```rust\n{code}> ```\n>\n> \u{00A0}---\n");
    let chunker = default_chunker(48);
    let chunks = chunker
        .chunk_document(
            &nbsp_quote,
            &parse_document(&nbsp_quote, "nbsp_tail.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert!(
        chunks
            .iter()
            .any(|chunk| {
                nbsp_quote[chunk
                    .range
                    .clone()]
                .contains("\u{00A0}---")
            }),
        "expected NBSP-prefixed paragraph after quoted code to survive"
    );

    let nested = format!(
        "> > > > > > > ```rust\n> > > > > > > {}\n> > > > > > > ```\n",
        "long_identifier_".repeat(12)
    );
    let tight_chunker = default_chunker(16);
    let tight_chunks = tight_chunker
        .chunk_document(
            &nested,
            &parse_document(&nested, "nested.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert!(!tight_chunks.is_empty());
    for chunk in &tight_chunks {
        assert!(chunk.token_count <= 16);
    }
}

#[test]
fn section_heading_deduplication_applies_only_to_first_chunk_and_omits_matching_h1_title() {
    let chunker = default_chunker(96);
    let filler = "Ownership ensures memory safety without garbage collection. ".repeat(10);
    let source = format!("# Guide\n\n## Borrowing\n\n{filler}\n\n{filler}\n");
    let parsed = parse_document(&source, "guide.md", DocumentFormat::Markdown);
    let chunks = chunker
        .chunk_document(&source, &parsed)
        .unwrap();

    assert!(chunks.len() >= 2);
    assert!(
        source[chunks[0]
            .range
            .clone()]
        .starts_with("## Borrowing")
    );
    // Chunk 1 keeps the full `heading_path` in `context_prefix` alongside chunks 2+.
    assert_eq!(chunks[0].context_prefix, "Guide > Borrowing");
    assert_eq!(chunks[1].context_prefix, "Guide > Borrowing");
    let first_path: Vec<&str> = chunks[0]
        .heading_path
        .iter()
        .map(AsRef::as_ref)
        .collect();
    assert_eq!(first_path, ["Guide", "Borrowing"]);

    let h1_only = "# Ownership\n\nSimple intro paragraph.\n";
    let h1_chunks = default_chunker(DEFAULT_MAX_TOKENS)
        .chunk_document(
            h1_only,
            &parse_document(h1_only, "ownership.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert_eq!(h1_chunks.len(), 1);
    assert!(
        h1_only[h1_chunks[0]
            .range
            .clone()]
        .starts_with("# Ownership")
    );
    assert_eq!(h1_chunks[0].context_prefix, "Ownership");
}

#[test]
fn code_bundle_keeps_intro_and_short_outro_without_stealing_next_code_intro() {
    let source = "\
# Examples

Intro for first example:

```rust
let first = 1;
```

Intro for second example:

```rust
let second = 2;
```

Short note explaining the second example.
";
    let chunker = default_chunker(64);
    let chunks = chunker
        .chunk_document(
            source,
            &parse_document(source, "examples.md", DocumentFormat::Markdown),
        )
        .unwrap();

    let first_bundle = chunks
        .iter()
        .find(|chunk| {
            source[chunk
                .range
                .clone()]
            .contains("let first = 1;")
        })
        .expect("missing first code chunk");
    let first_text = &source[first_bundle
        .range
        .clone()];
    assert!(first_text.contains("Intro for first example:"));
    assert!(
        !first_text.contains("Intro for second example:"),
        "first code bundle must not steal the intro of the next code block"
    );

    let second_bundle = chunks
        .iter()
        .find(|chunk| {
            source[chunk
                .range
                .clone()]
            .contains("let second = 2;")
        })
        .expect("missing second code chunk");
    let second_text = &source[second_bundle
        .range
        .clone()];
    assert!(second_text.contains("Intro for second example:"));
    // Tiny trailing remarks (< 36 tokens) merge into the preceding chunk to avoid orphans.
    assert!(second_text.contains("Short note explaining the second example."));
}

#[test]
fn scaffolding_between_intro_and_code_preserves_adjacency_and_stays_out_of_budget() {
    let source = "\
# Anchors

Intro before hidden comment:

<!-- invisible comment that should not break adjacency or waste tokens -->
<a id=\"hidden-anchor\"></a>

```rust
let x = 42;
```
";
    let chunker = default_chunker(64);
    let parsed = parse_document(source, "anchors.md", DocumentFormat::Markdown);
    let chunks = chunker
        .chunk_document(source, &parsed)
        .unwrap();

    assert_eq!(chunks.len(), 1);
    let text = &source[chunks[0]
        .range
        .clone()];
    assert!(text.contains("Intro before hidden comment:"));
    assert!(text.contains("let x = 42;"));
    assert!(chunks[0].token_count <= 64);

    // Ensure building a Tantivy v3 index over this document works cleanly and does not
    // misclassify the heading context as a search label.
    let fixture = temp_fixture("scaff-bm25");
    let root = fixture.join("docs");
    let data_dir = fixture.join("data");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("anchors.md"), source).unwrap();
    hrr::ingest_with_chunker(&root, "t", "s", &data_dir, &chunker).unwrap();
    let index = hrr::KeywordIndex::build_from_sqlite(&data_dir).unwrap();
    let explain = index
        .search_with_explain("Anchors hidden", "t", Some(&["s"]), 5)
        .unwrap();
    assert!(
        !explain
            .hits
            .is_empty()
    );
    let invisible_hits = index
        .search("invisible", "t", Some(&["s"]), 5)
        .unwrap();
    assert!(
        invisible_hits.is_empty(),
        "excluded HTML scaffolding comment must not be indexed in BM25"
    );
    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn balanced_prose_and_code_splits_avoid_tiny_tails_and_prefer_blank_lines() {
    let sentences: String = (0..18)
        .map(|index| {
            format!(
                "Sentence number {index} explains how Rust checks lifetimes across function boundaries. "
            )
        })
        .collect();
    let prose_doc = format!("# Lifetimes\n\n{sentences}\n");
    let prose_chunker = default_chunker(160);
    let prose_chunks = prose_chunker
        .chunk_document(
            &prose_doc,
            &parse_document(&prose_doc, "lifetimes.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert!(prose_chunks.len() >= 2);
    for chunk in &prose_chunks {
        assert!(chunk.token_count <= 160);
    }
    let min_prose = prose_chunks
        .iter()
        .map(|chunk| chunk.token_count)
        .min()
        .unwrap();
    let max_prose = prose_chunks
        .iter()
        .map(|chunk| chunk.token_count)
        .max()
        .unwrap();
    assert!(
        min_prose * 2 >= max_prose,
        "expected balanced prose split, got min={min_prose} max={max_prose}"
    );

    let mut code = String::from("# Code\n\n```rust\n");
    for block in 0..4 {
        for line in 0..5 {
            let _ = writeln!(code, "let value_{block}_{line} = compute({block}, {line});");
        }
        if block < 3 {
            code.push('\n');
        }
    }
    code.push_str("```\n");
    let code_chunker = default_chunker(160);
    let code_chunks = code_chunker
        .chunk_document(
            &code,
            &parse_document(&code, "code.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert_eq!(code_chunks.len(), 2);
    assert!(code_chunks[0].token_count <= 160);
    assert!(code_chunks[1].token_count <= 160);
    assert_eq!(
        code_chunks[1]
            .code_language
            .as_deref(),
        Some("rust")
    );
    assert!(
        code[code_chunks[1]
            .range
            .clone()]
        .starts_with("let value_2_0"),
        "expected code split to prefer blank-line boundary between blocks"
    );
}

#[test]
fn batched_parallel_ingest_is_deterministic_and_isolates_per_file_failures() {
    let fixture = temp_fixture("batched-ingest");
    let root = fixture.join("docs");
    let data_dir_a = fixture.join("data-a");
    let data_dir_b = fixture.join("data-b");
    fs::create_dir_all(&root).unwrap();

    for index in 0..20 {
        let content = format!(
            "# Doc {index}\n\nParagraph {index} explaining retrieval quality and chunking.\n\n```rust\nlet x_{index} = {index};\n```\n"
        );
        fs::write(root.join(format!("doc-{index:02}.md")), content).unwrap();
    }
    fs::write(root.join("bad-utf8.md"), [0xff, 0xfe, 0xfd]).unwrap();

    let chunker = default_chunker(DEFAULT_MAX_TOKENS);
    let report_a = hrr::ingest_with_chunker(&root, "t", "s", &data_dir_a, &chunker).unwrap();
    let report_b = hrr::ingest_with_chunker(&root, "t", "s", &data_dir_b, &chunker).unwrap();

    assert_eq!(report_a.added, 20);
    assert_eq!(
        report_a
            .failures
            .len(),
        1
    );
    assert_eq!(report_a.failures[0].relative_path, "bad-utf8.md");
    assert_eq!(report_a.chunks_written, report_b.chunks_written);

    // Second run skips every unchanged valid file before parse/tokenize work.
    let rerun = hrr::ingest_with_chunker(&root, "t", "s", &data_dir_a, &chunker).unwrap();
    assert_eq!(rerun.added, 0);
    assert_eq!(rerun.updated, 0);
    assert_eq!(rerun.unchanged, 20);
    assert_eq!(
        rerun
            .failures
            .len(),
        1
    );

    let conn_a = rusqlite::Connection::open(data_dir_a.join("corpus.sqlite3")).unwrap();
    let conn_b = rusqlite::Connection::open(data_dir_b.join("corpus.sqlite3")).unwrap();
    let rows = |conn: &rusqlite::Connection| -> Vec<(String, i64, i64, String)> {
        let mut stmt = conn
            .prepare(
                "SELECT relative_path, start_byte, end_byte, context_prefix
                 FROM chunks ORDER BY relative_path, chunk_index",
            )
            .unwrap();
        stmt.query_map([], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
        })
        .unwrap()
        .map(Result::unwrap)
        .collect()
    };
    assert_eq!(rows(&conn_a), rows(&conn_b));
    drop(conn_a);
    drop(conn_b);
    fs::remove_dir_all(fixture).unwrap();
}

#[test]
fn standalone_rule_marker_attaches_to_following_heading_and_tiny_tail_merges() {
    let rule_doc = "r[attributes]\n\n# Attributes\n\nAttributes configure items.\n";
    let chunker = default_chunker(DEFAULT_MAX_TOKENS);
    let rule_chunks = chunker
        .chunk_document(
            rule_doc,
            &parse_document(rule_doc, "attributes.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert_eq!(rule_chunks.len(), 1);
    assert!(
        rule_doc[rule_chunks[0]
            .range
            .clone()]
        .starts_with("r[attributes]")
    );
    assert!(
        rule_doc[rule_chunks[0]
            .range
            .clone()]
        .contains("Attributes configure items.")
    );

    let code_plus_tiny_tail = "\
# Example

Intro sentence:

```rust
let value = 42;
```

Perfect!
";
    let tail_chunks = default_chunker(96)
        .chunk_document(
            code_plus_tiny_tail,
            &parse_document(code_plus_tiny_tail, "ex.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert_eq!(tail_chunks.len(), 1);
    assert!(
        code_plus_tiny_tail[tail_chunks[0]
            .range
            .clone()]
        .contains("Perfect!")
    );
}

#[test]
fn long_html_comment_stays_out_of_canonical_text_and_rule_marker_survives_tight_budget() {
    let long_comment = format!("<!-- {} -->", "hidden scaffolding note ".repeat(80));
    let source =
        format!("# Anchors\n\nIntro line:\n\n{long_comment}\n\n```rust\nlet x = 1;\n```\n");
    let chunker = default_chunker(64);
    let parsed = parse_document(&source, "anchors.md", DocumentFormat::Markdown);
    let chunks = chunker
        .chunk_document(&source, &parsed)
        .unwrap();
    assert_eq!(chunks.len(), 1);
    assert!(chunks[0].token_count <= 64);

    let fixture = temp_fixture("long-comment-canon");
    let root = fixture.join("docs");
    let data_dir = fixture.join("data");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("anchors.md"), &source).unwrap();
    hrr::ingest_with_chunker(&root, "t", "s", &data_dir, &chunker).unwrap();
    let index = hrr::KeywordIndex::build_from_sqlite(&data_dir).unwrap();
    assert!(
        index
            .search("scaffolding", "t", Some(&["s"]), 5)
            .unwrap()
            .is_empty(),
        "long HTML comment must not enter canonical BM25 index text"
    );
    assert_eq!(
        index
            .search("Intro", "t", Some(&["s"]), 5)
            .unwrap()
            .len(),
        1
    );
    fs::remove_dir_all(fixture).unwrap();

    // When heading + rule marker + body exceeds max_tokens, the carried `r[...]` marker
    // must still be emitted instead of being silently dropped.
    let tight_rule = format!(
        "r[attributes.tight]\n\n# {}\n\nBody text that fits alone.\n",
        "Heading ".repeat(20)
    );
    let tight_chunker = default_chunker(32);
    let tight_chunks = tight_chunker
        .chunk_document(
            &tight_rule,
            &parse_document(&tight_rule, "tight.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert!(
        tight_chunks
            .iter()
            .any(|chunk| tight_rule[chunk
                .range
                .clone()]
            .contains("r[attributes.tight]")),
        "carried rule marker must not disappear when heading+body exceeds max_tokens"
    );

    // Even when a carried `r[...]` marker precedes a heading with no body at EOF, it
    // must still be emitted rather than silently dropped.
    let eof_rule = "r[attributes.eof]\n\n# Heading\n";
    let eof_chunks = default_chunker(DEFAULT_MAX_TOKENS)
        .chunk_document(
            eof_rule,
            &parse_document(eof_rule, "eof.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert_eq!(eof_chunks.len(), 1);
    assert_eq!(
        &eof_rule[eof_chunks[0]
            .range
            .clone()],
        "r[attributes.eof]"
    );
}

#[test]
fn deep_audit_regressions_nested_heading_index_text_explain_and_overlap() {
    // 1. Nested heading between a paragraph and code inside an oversized blockquote
    // must never be silently dropped.
    let long_para = "Background explanation inside a blockquote. ".repeat(14);
    let blockquote =
        format!("> {long_para}\n>\n> ## Important\n>\n> ```rust\n> let keep_me = 1;\n> ```\n");
    let bq_chunks = default_chunker(80)
        .chunk_document(
            &blockquote,
            &parse_document(&blockquote, "bq.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert!(
        bq_chunks
            .iter()
            .any(|chunk| blockquote[chunk
                .range
                .clone()]
            .contains("## Important")),
        "nested heading between paragraph and code must be preserved"
    );

    // 2 & 3. Chunk::index_text omits hidden HTML scaffolding (matching token_count), and
    // BM25 load_explain_context reports has_search_label=false with heading_context intact.
    let long_comment = format!("<!-- {} -->", "hidden scaffolding note ".repeat(40));
    let scaff_doc =
        format!("# Anchors\n\nIntro line:\n\n{long_comment}\n\n```rust\nlet x = 1;\n```\n");
    let chunker = default_chunker(64);
    let scaff_chunks = chunker
        .chunk_document(
            &scaff_doc,
            &parse_document(&scaff_doc, "anchors.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert_eq!(scaff_chunks.len(), 1);
    let rendered = scaff_chunks[0].index_text(&scaff_doc);
    assert!(!rendered.contains("hidden scaffolding note"));
    assert_eq!(
        chunker
            .count_tokens(&rendered, true)
            .unwrap(),
        scaff_chunks[0].token_count
    );

    let fixture = temp_fixture("explain-scaff-label");
    let root = fixture.join("docs");
    let data_dir = fixture.join("data");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("anchors.md"), &scaff_doc).unwrap();
    hrr::ingest_with_chunker(&root, "t", "s", &data_dir, &chunker).unwrap();
    let index = hrr::KeywordIndex::build_snapshot(&data_dir).unwrap();
    let hits = index
        .search("Intro", "t", Some(&["s"]), 5)
        .unwrap();
    assert_eq!(hits.len(), 1);
    let hit_refs: Vec<_> = hits
        .iter()
        .collect();
    let (_kw_enabled, contexts) = index
        .load_explain_context(&data_dir, &hit_refs)
        .unwrap();
    assert_eq!(contexts.len(), 1);
    assert!(!contexts[0].has_search_label);
    assert_eq!(contexts[0].heading_context, "Anchors");
    fs::remove_dir_all(fixture).unwrap();

    // 4. Prose overlap must not cross fenced code blocks even when code_language is None.
    let ov_doc = format!(
        "# Steps\n\nIntro:\n\n```rust\nlet first = 1;\n```\n\n{}",
        "Follow-up prose sentence about running cargo build cleanly. ".repeat(6)
    );
    let ov_chunker = default_chunker(64)
        .with_overlap_tokens(32)
        .unwrap();
    let ov_chunks = ov_chunker
        .chunk_document(
            &ov_doc,
            &parse_document(&ov_doc, "steps.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert!(ov_chunks.len() >= 2);
    for pair in ov_chunks.windows(2) {
        let prev = &ov_doc[pair[0]
            .range
            .clone()];
        let curr = &ov_doc[pair[1]
            .range
            .clone()];
        if pair[1]
            .range
            .start
            < pair[0]
                .range
                .end
        {
            assert!(
                !prev.contains("```") && !curr.contains("```"),
                "prose overlap must not cross fenced code blocks"
            );
        }
    }

    // 5. Plain-text document with literal HTML comment preserves it in Chunk::index_text().
    let plain_source = "Plain note with <!-- literal --> preserved.";
    let plain_chunks = chunker
        .chunk_document(
            plain_source,
            &parse_document(plain_source, "note.txt", DocumentFormat::PlainText),
        )
        .unwrap();
    assert_eq!(plain_chunks.len(), 1);
    assert!(
        plain_chunks[0]
            .index_text(plain_source)
            .contains("<!-- literal -->")
    );

    // 6. Unlabeled oversized fenced code block must not overlap between interior fragments.
    let mut unlabeled_code = String::from("# RawCode\n\n```\n");
    for i in 0..30 {
        let _ = writeln!(unlabeled_code, "let line_{i} = compute_value({i});");
    }
    unlabeled_code.push_str("```\n");
    let unlabeled_chunks = ov_chunker
        .chunk_document(
            &unlabeled_code,
            &parse_document(&unlabeled_code, "raw.md", DocumentFormat::Markdown),
        )
        .unwrap();
    assert!(unlabeled_chunks.len() >= 3);
    for pair in unlabeled_chunks.windows(2) {
        assert!(
            pair[1]
                .range
                .start
                >= pair[0]
                    .range
                    .end,
            "interior fragments of unlabeled code block must not overlap"
        );
    }
}
