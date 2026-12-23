mod scaffolding;

use std::ops::Range;
use std::sync::Arc;

use pulldown_cmark::{CodeBlockKind, Event, Parser, Tag, TagEnd};

use scaffolding::{html_scaffolding_spans, leading_frontmatter_end};

/// Syntax used to identify the document's structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocumentFormat {
    Markdown,
    PlainText,
}

/// Document metadata and structural blocks in source order.
#[derive(Debug, PartialEq, Eq)]
pub struct ParsedDocument {
    /// First document-level H1, or the supplied filename.
    pub title: String,
    /// Containers precede their children. Parent and child ranges can overlap.
    pub blocks: Vec<DocumentBlock>,
    /// Sorted, merged byte ranges of parser-confirmed HTML scaffolding (empty for plain text).
    pub(crate) html_scaffolding_spans: Vec<Range<usize>>,
}

/// A structural element with a half-open byte range into the original text.
#[derive(Debug, PartialEq, Eq)]
pub struct DocumentBlock {
    pub kind: BlockKind,
    pub range: Range<usize>,
    /// Outer document headings. A heading block's path contains its ancestors.
    pub heading_path: Vec<Arc<str>>,
    /// Number of enclosing list or quote containers.
    pub depth: usize,
}

/// Structural information used when building chunks.
#[derive(Debug, PartialEq, Eq)]
pub enum BlockKind {
    Heading { level: u8, text: Arc<str> },
    Paragraph,
    List,
    Quote,
    Code { language: Option<String> },
    Html,
    Rule,
}

/// Parse structure while keeping ranges in the original UTF-8 text.
pub fn parse_document(source: &str, filename: &str, format: DocumentFormat) -> ParsedDocument {
    match format {
        DocumentFormat::Markdown => parse_markdown(source, filename),
        DocumentFormat::PlainText => ParsedDocument {
            title: filename.to_owned(),
            blocks: plain_text_blocks(source),
            html_scaffolding_spans: Vec::new(),
        },
    }
}

/// Walk pulldown-cmark events, tracking active document-level headings and skipping
/// valid leading YAML frontmatter while keeping all byte ranges in `source` coordinates.
fn parse_markdown(source: &str, filename: &str) -> ParsedDocument {
    let body_offset = leading_frontmatter_end(source).unwrap_or(0);
    let mut events = Parser::new(&source[body_offset..]).into_offset_iter();
    let mut blocks = Vec::new();
    let mut raw_html_ranges = Vec::new();
    let mut title = None;
    let mut headings: Vec<(u8, Arc<str>)> = Vec::new();
    let mut depth = 0;

    while let Some((event, range)) = events.next() {
        let range = range.start + body_offset..range.end + body_offset;
        if matches!(event, Event::Html(_) | Event::InlineHtml(_)) {
            raw_html_ranges.push(range);
            continue;
        }
        if matches!(event, Event::End(TagEnd::List(_) | TagEnd::BlockQuote(_))) {
            depth -= 1;
            continue;
        }
        let Some(kind) = markdown_block_kind(event, &mut events, body_offset, &mut raw_html_ranges)
        else {
            continue;
        };

        let document_heading = match &kind {
            BlockKind::Heading { level, text } if depth == 0 => {
                headings.retain(|(ancestor, _)| ancestor < level);
                if *level == 1 && title.is_none() {
                    title = Some(text.to_string());
                }
                Some((*level, Arc::clone(text)))
            }
            _ => None,
        };
        let heading_path = headings
            .iter()
            .map(|(_, heading)| Arc::clone(heading))
            .collect();
        if let Some(heading) = document_heading {
            headings.push(heading);
        }

        let enters_container = matches!(kind, BlockKind::List | BlockKind::Quote);
        blocks.push(DocumentBlock {
            kind,
            range,
            heading_path,
            depth,
        });
        if enters_container {
            depth += 1;
        }
    }

    let title = title
        .filter(|text| !text.is_empty())
        .unwrap_or_else(|| filename.to_owned());
    let html_scaffolding_spans = html_scaffolding_spans(source, &raw_html_ranges);
    ParsedDocument {
        title,
        blocks,
        html_scaffolding_spans,
    }
}

/// Map a block-start pulldown-cmark event to `BlockKind`, consuming heading events
/// through their matching closing tag while recording any inline HTML ranges inside them.
fn markdown_block_kind<'input>(
    event: Event<'input>,
    events: &mut impl Iterator<Item = (Event<'input>, Range<usize>)>,
    body_offset: usize,
    raw_html_ranges: &mut Vec<Range<usize>>,
) -> Option<BlockKind> {
    let kind = match event {
        Event::Start(Tag::Heading { level, .. }) => BlockKind::Heading {
            level: level as u8,
            text: heading_text(events, body_offset, raw_html_ranges),
        },
        Event::Start(Tag::Paragraph) => BlockKind::Paragraph,
        Event::Start(Tag::List(_)) => BlockKind::List,
        Event::Start(Tag::BlockQuote(_)) => BlockKind::Quote,
        Event::Start(Tag::CodeBlock(kind)) => BlockKind::Code {
            language: match kind {
                CodeBlockKind::Fenced(info) => info
                    .split_whitespace()
                    .next()
                    .map(str::to_owned),
                CodeBlockKind::Indented => None,
            },
        },
        Event::Start(Tag::HtmlBlock) => BlockKind::Html,
        Event::Rule => BlockKind::Rule,
        _ => return None,
    };

    Some(kind)
}

/// Drain events up to `TagEnd::Heading`, recording inline HTML ranges and returning
/// the trimmed plain heading text.
fn heading_text<'input>(
    events: &mut impl Iterator<Item = (Event<'input>, Range<usize>)>,
    body_offset: usize,
    raw_html_ranges: &mut Vec<Range<usize>>,
) -> Arc<str> {
    let mut text = String::new();
    for (event, range) in events {
        match event {
            Event::Text(value) | Event::Code(value) => text.push_str(&value),
            Event::SoftBreak | Event::HardBreak => text.push(' '),
            Event::Html(_) | Event::InlineHtml(_) => {
                raw_html_ranges.push(range.start + body_offset..range.end + body_offset);
            }
            Event::End(TagEnd::Heading(_)) => break,
            _ => {}
        }
    }

    Arc::from(text.trim())
}

/// Split plain text into paragraph blocks separated by blank lines while keeping
/// original line endings inside each block's byte range.
fn plain_text_blocks(source: &str) -> Vec<DocumentBlock> {
    let mut blocks = Vec::new();
    let mut paragraph: Option<Range<usize>> = None;
    let mut offset = 0;

    for line in source.split_inclusive('\n') {
        let content = line.trim_end_matches(['\r', '\n']);
        if content
            .trim()
            .is_empty()
        {
            if let Some(range) = paragraph.take() {
                blocks.push(plain_text_block(range));
            }
        } else {
            let end = offset + content.len();
            paragraph
                .get_or_insert(offset..end)
                .end = end;
        }
        offset += line.len();
    }

    if let Some(range) = paragraph {
        blocks.push(plain_text_block(range));
    }

    blocks
}

fn plain_text_block(range: Range<usize>) -> DocumentBlock {
    DocumentBlock {
        kind: BlockKind::Paragraph,
        range,
        heading_path: Vec::new(),
        depth: 0,
    }
}
