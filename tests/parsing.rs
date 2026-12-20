use std::sync::Arc;

use hrr::{BlockKind, DocumentBlock, DocumentFormat, parse_document};

fn assert_heading_path(block: &DocumentBlock, expected: &[&str]) {
    let actual: Vec<&str> = block
        .heading_path
        .iter()
        .map(AsRef::as_ref)
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn markdown_preserves_source_bytes_and_heading_context() {
    let source = "# **Ownership**\n\n### Moves\n\nUse `clone()` for café.\n\n```rust\nlet copy = café.clone();\n```\n\n## Borrowing\n\n- one\n- two\n\n# Appendix\n\nEnd.\n";
    let parsed = parse_document(source, "chapter.md", DocumentFormat::Markdown);
    assert_eq!(parsed.title, "Ownership");
    let expected = [
        "# **Ownership**\n",
        "### Moves\n",
        "Use `clone()` for café.\n",
        "```rust\nlet copy = café.clone();\n```",
        "## Borrowing\n",
        "- one\n- two\n\n",
        "# Appendix\n",
        "End.\n",
    ];
    assert_eq!(
        parsed
            .blocks
            .len(),
        expected.len()
    );
    for (block, original) in parsed
        .blocks
        .iter()
        .zip(expected)
    {
        let start = source
            .find(original)
            .unwrap();
        assert_eq!(block.range, start..start + original.len());
        assert_eq!(
            source.get(
                block
                    .range
                    .clone()
            ),
            Some(original)
        );
    }

    let introduction = &parsed.blocks[2];
    let example = &parsed.blocks[3];
    assert_eq!(introduction.kind, BlockKind::Paragraph);
    assert_heading_path(introduction, &["Ownership", "Moves"]);
    assert_eq!(
        example.kind,
        BlockKind::Code {
            language: Some("rust".into())
        }
    );
    assert_eq!(example.heading_path, introduction.heading_path);
    assert!(Arc::ptr_eq(
        &example.heading_path[1],
        &introduction.heading_path[1]
    ));
    assert_eq!(parsed.blocks[5].kind, BlockKind::List);
    assert_heading_path(&parsed.blocks[5], &["Ownership", "Borrowing"]);
    assert_heading_path(
        parsed
            .blocks
            .last()
            .unwrap(),
        &["Appendix"],
    );
}

#[test]
fn markdown_keeps_nested_code_ranges_without_using_quoted_titles() {
    let source = "> # Quoted\n>\n> ```sh\n> echo ok\n> ```\n\n- command\n\n  ```sh\n  ls\n  ```\n";
    let parsed = parse_document(source, "commands.md", DocumentFormat::Markdown);
    assert_eq!(parsed.title, "commands.md");

    let codes: Vec<_> = parsed
        .blocks
        .iter()
        .filter(|block| matches!(block.kind, BlockKind::Code { .. }))
        .collect();
    assert_eq!(codes.len(), 2);
    assert_eq!(codes[0].depth, 1);
    assert_eq!(codes[1].depth, 1);
    assert_eq!(
        &source[codes[0]
            .range
            .clone()],
        "```sh\n> echo ok\n> ```"
    );
    assert_eq!(
        &source[codes[1]
            .range
            .clone()],
        "```sh\n  ls\n  ```"
    );
}

#[test]
fn plain_text_uses_blank_lines_and_keeps_original_line_endings() {
    let source = "\r\n  Café.\r\nSecond line.\r\n \t\r\n最后一行";
    let parsed = parse_document(source, "notes.txt", DocumentFormat::PlainText);
    assert_eq!(parsed.title, "notes.txt");
    assert_eq!(
        parsed
            .blocks
            .len(),
        2
    );
    assert_eq!(parsed.blocks[0].range, 2..24);
    assert_eq!(
        &source[parsed.blocks[0]
            .range
            .clone()],
        "  Café.\r\nSecond line."
    );
    assert_eq!(
        &source[parsed.blocks[1]
            .range
            .clone()],
        "最后一行"
    );
    assert!(
        parsed
            .blocks
            .iter()
            .all(|block| block.kind == BlockKind::Paragraph
                && block
                    .heading_path
                    .is_empty())
    );
    assert!(
        parse_document(" \r\n", "empty.txt", DocumentFormat::PlainText)
            .blocks
            .is_empty()
    );
}
