use std::ops::Range;

/// Return the byte offset immediately after a valid leading YAML frontmatter block.
/// Requires an opening `---` line, a closing `---` line, at least one `key:` entry,
/// and no plain prose lines so ordinary thematic breaks and Setext headings stay intact.
pub(super) fn leading_frontmatter_end(source: &str) -> Option<usize> {
    let mut lines = source.split_inclusive('\n');
    let first_line = lines.next()?;
    let first_content = first_line.trim_end_matches(['\r', '\n']);
    if first_content != "---" {
        return None;
    }

    let mut offset = first_line.len();
    let mut saw_key_value = false;

    for line in lines {
        offset += line.len();
        let content = line.trim_end_matches(['\r', '\n']);
        if content == "---" {
            return saw_key_value.then_some(offset);
        }

        let trimmed = content.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if is_yaml_key_line(content) {
            saw_key_value = true;
            continue;
        }
        if content.starts_with([' ', '\t']) {
            continue;
        }

        return None;
    }

    None
}

/// Match a YAML mapping line (`key:` followed by whitespace or end-of-line) so URLs
/// like `https://example.com` are never mistaken for frontmatter entries.
fn is_yaml_key_line(line: &str) -> bool {
    let Some((key, rest)) = line.split_once(':') else {
        return false;
    };
    if !rest.is_empty() && !rest.starts_with([' ', '\t']) {
        return false;
    }
    let key = key.trim();
    if key.is_empty() {
        return false;
    }

    let mut chars = key.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-'))
}

/// Collect sorted, merged byte ranges of parser-confirmed HTML scaffolding from HTML
/// event ranges emitted during Markdown parsing: complete comments, empty `id` anchor
/// tags (including whitespace-only interiors), and bare `<dl>`, `</dl>`, and `</Listing>`
/// wrappers. Adjacent or whitespace-separated HTML ranges are merged before scanning so
/// paired anchor tags match across events emitted by pulldown-cmark.
pub(super) fn html_scaffolding_spans(
    source: &str,
    raw_html_ranges: &[Range<usize>],
) -> Vec<Range<usize>> {
    let merged_raw = merge_ranges_across_whitespace(source, raw_html_ranges);
    let mut spans = Vec::new();
    for range in merged_raw {
        scan_html_scaffolding(source, range, &mut spans);
    }

    merge_ranges(&spans)
}

fn merge_ranges_across_whitespace(source: &str, ranges: &[Range<usize>]) -> Vec<Range<usize>> {
    if ranges.is_empty() {
        return Vec::new();
    }

    let mut sorted = ranges.to_vec();
    sorted.sort_unstable_by_key(|range| (range.start, range.end));
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(sorted.len());
    for span in sorted {
        if let Some(last) = merged.last_mut()
            && (span.start <= last.end
                || source[last.end..span.start]
                    .chars()
                    .all(char::is_whitespace))
        {
            last.end = last
                .end
                .max(span.end);
        } else {
            merged.push(span);
        }
    }

    merged
}

fn merge_ranges(ranges: &[Range<usize>]) -> Vec<Range<usize>> {
    if ranges.is_empty() {
        return Vec::new();
    }

    let mut sorted = ranges.to_vec();
    sorted.sort_unstable_by_key(|range| (range.start, range.end));
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(sorted.len());
    for span in sorted {
        if let Some(last) = merged.last_mut()
            && span.start <= last.end
        {
            last.end = last
                .end
                .max(span.end);
        } else {
            merged.push(span);
        }
    }

    merged
}

/// Scan one merged HTML event range and push narrow spans for complete HTML comments,
/// empty `id` anchors (recording only the open and close tags), and bare `<dl>`, `</dl>`,
/// or `</Listing>` tags. Unterminated comments and non-scaffolding tags are skipped so
/// tag-like text inside them is never misclassified.
fn scan_html_scaffolding(source: &str, range: Range<usize>, spans: &mut Vec<Range<usize>>) {
    let slice = &source[range.clone()];
    let bytes = slice.as_bytes();
    let mut index = 0;

    while index < bytes.len() {
        if bytes[index] != b'<' {
            index += 1;
            continue;
        }

        let rest = &slice[index..];
        if rest.starts_with("<!--") {
            let Some(comment_len) = html_comment_len(rest) else {
                // Stop at an unterminated comment so tag-like text inside it is ignored.
                break;
            };
            let start = range.start + index;
            spans.push(start..start + comment_len);
            index += comment_len;
            continue;
        }

        if let Some((open_len, close_range)) = empty_id_anchor_spans(rest) {
            let open_start = range.start + index;
            spans.push(open_start..open_start + open_len);
            spans.push(open_start + close_range.start..open_start + close_range.end);
            index += close_range.end;
            continue;
        }

        if let Some(wrapper_len) = bare_wrapper_tag_len(rest) {
            let start = range.start + index;
            spans.push(start..start + wrapper_len);
            index += wrapper_len;
            continue;
        }

        // Skip over non-scaffolding tags (respecting quoted attributes) so values like
        // `<span title="<dl>">` never record a false scaffolding span.
        let next_byte = rest
            .as_bytes()
            .get(1)
            .copied();
        if next_byte.is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'/') {
            let Some(tag_end) = find_tag_close(rest) else {
                break;
            };
            index += tag_end + 1;
            continue;
        }

        index += 1;
    }
}

/// Match a complete HTML comment (`<!-- ... -->`). Unterminated openers return `None`.
fn html_comment_len(text: &str) -> Option<usize> {
    let inner = text.strip_prefix("<!--")?;
    let end = inner.find("-->")?;
    Some(4 + end + 3)
}

/// Match an empty HTML anchor element with an `id` attribute (e.g. `<a id="foo"> </a>`).
/// Returns the opening tag length and the closing tag's relative range so only HTML tag
/// bytes (not interior whitespace) enter `html_scaffolding_spans`.
fn empty_id_anchor_spans(text: &str) -> Option<(usize, Range<usize>)> {
    let bytes = text.as_bytes();
    if bytes.len() < 7
        || bytes[0] != b'<'
        || !bytes[1].eq_ignore_ascii_case(&b'a')
        || !bytes[2].is_ascii_whitespace()
    {
        return None;
    }

    let open_end = find_tag_close(text)?;
    let attrs = &text[2..open_end];
    if !has_id_attribute(attrs) {
        return None;
    }

    let after_open = &text[open_end + 1..];
    let after_ws = after_open.trim_start();
    let close_len = closing_anchor_len(after_ws)?;
    let close_start = open_end + 1 + (after_open.len() - after_ws.len());
    Some((open_end + 1, close_start..close_start + close_len))
}

/// Return the byte offset of the closing `>` of a tag, respecting single/double quotes.
fn find_tag_close(text: &str) -> Option<usize> {
    let mut quote = None;
    for (index, byte) in text
        .bytes()
        .enumerate()
    {
        match quote {
            Some(expected) if byte == expected => quote = None,
            Some(_) => {}
            None if matches!(byte, b'"' | b'\'') => quote = Some(byte),
            None if byte == b'>' => return Some(index),
            None => {}
        }
    }

    None
}

/// True when `attrs` contains a standalone `id=...` attribute (not `data-id=...`).
/// Returns `false` on malformed syntax so every loop iteration strictly advances `rest`.
fn has_id_attribute(attrs: &str) -> bool {
    let mut rest = attrs;
    while !rest.is_empty() {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }

        let name_end = rest
            .find(|ch: char| ch.is_ascii_whitespace() || matches!(ch, '=' | '>' | '/' | '"' | '\''))
            .unwrap_or(rest.len());
        if name_end == 0 {
            return false;
        }
        let name = &rest[..name_end];
        let after_name = rest[name_end..].trim_start();

        if let Some(after_eq) = after_name.strip_prefix('=') {
            let value_start = after_eq.trim_start();
            let Some(value_len) = attribute_value_len(value_start) else {
                return false;
            };
            if value_len == 0 {
                return false;
            }
            if name.eq_ignore_ascii_case("id") {
                return true;
            }
            rest = &value_start[value_len..];
        } else {
            rest = after_name;
        }
    }

    false
}

fn attribute_value_len(value: &str) -> Option<usize> {
    let bytes = value.as_bytes();
    let &first = bytes.first()?;
    if matches!(first, b'"' | b'\'') {
        let close = value[1..].find(first as char)?;
        Some(close + 2)
    } else {
        let end = value
            .find(|ch: char| ch.is_ascii_whitespace() || ch == '>')
            .unwrap_or(value.len());
        Some(end)
    }
}

fn closing_anchor_len(text: &str) -> Option<usize> {
    let rest = text.strip_prefix("</")?;
    let bytes = rest.as_bytes();
    if bytes.is_empty() || !bytes[0].eq_ignore_ascii_case(&b'a') {
        return None;
    }
    let after_name = &rest[1..];
    let after_ws = after_name.trim_start_matches(|ch: char| ch.is_ascii_whitespace());
    if !after_ws.starts_with('>') {
        return None;
    }

    Some(2 + 1 + (after_name.len() - after_ws.len()) + 1)
}

/// Match only the bare HTML wrappers observed in the reference corpora (`<dl>`, `</dl>`,
/// and `</Listing>`), allowing optional ASCII whitespace before `>`.
fn bare_wrapper_tag_len(text: &str) -> Option<usize> {
    for tag in ["<dl", "</dl", "</Listing"] {
        let Some(after_tag) = text.strip_prefix(tag) else {
            continue;
        };
        let after_ws = after_tag.trim_start_matches(|ch: char| ch.is_ascii_whitespace());
        if after_ws.starts_with('>') {
            return Some(tag.len() + (after_tag.len() - after_ws.len()) + 1);
        }
    }

    None
}
