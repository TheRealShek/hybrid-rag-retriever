use std::collections::{BTreeMap, HashMap, HashSet, btree_map::Entry};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::ops::Range;
use std::path::Path;

use serde::Deserialize;

use super::chunking::hash_length_delimited;
use super::{
    Chunk, Chunker, DEFAULT_MAX_TOKENS, IngestError, assemble_index_text,
    strip_html_scaffolding_for_range,
};

pub(super) const LABEL_HEADROOM: usize = 48;

type LabelKey = (usize, usize, [u8; 32], String);
type LabelRows = BTreeMap<LabelKey, SearchContext>;

#[derive(PartialEq, Eq)]
struct SearchContext {
    label: String,
    questions: Option<[String; 3]>,
}

/// Apply the same question constraints at ingestion and snapshot load.
pub(crate) fn valid_questions(questions: &[String; 3]) -> bool {
    let mut seen = HashSet::new();
    questions
        .iter()
        .all(|question| {
            let words: Vec<_> = question
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|word| !word.is_empty())
                .map(str::to_lowercase)
                .collect();
            question.trim() == question
                && !question.contains(['\r', '\n'])
                && question.ends_with('?')
                && !words.is_empty()
                && seen.insert(words)
        })
}

#[derive(Deserialize)]
struct LabelRecord {
    source_id: String,
    relative_path: String,
    start_byte: usize,
    end_byte: usize,
    content_hash: String,
    heading: String,
    label: String,
    questions: Option<[String; 3]>,
}

#[derive(Default)]
pub(super) struct Labels(HashMap<String, HashMap<String, LabelRows>>);

impl Labels {
    pub(super) fn load(path: &Path) -> Result<Self, IngestError> {
        let mut labels = Self::default();
        for (index, line) in BufReader::new(File::open(path)?)
            .lines()
            .enumerate()
        {
            let line = line?;
            if line
                .trim()
                .is_empty()
            {
                continue;
            }
            let invalid = |detail: &str| {
                IngestError::InvalidInput(format!("{path:?}, line {}: {detail}", index + 1))
            };
            let record: LabelRecord =
                serde_json::from_str(&line).map_err(|error| invalid(&error.to_string()))?;
            let hash = blake3::Hash::from_hex(&record.content_hash)
                .map_err(|_| invalid("invalid content_hash"))?;
            let label = record
                .label
                .trim();
            if record.start_byte >= record.end_byte
                || label.is_empty()
                || label.contains(['\r', '\n'])
            {
                return Err(invalid(
                    "expected a nonempty byte range and a single-line label",
                ));
            }

            if record
                .questions
                .as_ref()
                .is_some_and(|questions| !valid_questions(questions))
            {
                return Err(invalid("expected three distinct single-line questions"));
            }

            let context = SearchContext {
                label: label.to_owned(),
                questions: record.questions,
            };
            let key = (
                record.start_byte,
                record.end_byte,
                *hash.as_bytes(),
                record.heading,
            );
            let rows = labels
                .0
                .entry(record.source_id)
                .or_default()
                .entry(record.relative_path)
                .or_default();
            match rows.entry(key) {
                Entry::Vacant(entry) => {
                    entry.insert(context);
                }
                Entry::Occupied(entry) if entry.get() != &context => {
                    return Err(invalid(
                        "conflicting labels or questions for the same chunk",
                    ));
                }
                _ => {}
            }
        }
        Ok(labels)
    }

    pub(super) fn for_document(&self, source: &str, path: &str) -> DocumentLabels<'_> {
        DocumentLabels(
            self.0
                .get(source)
                .and_then(|paths| paths.get(path)),
        )
    }
}

pub(super) struct DocumentLabels<'a>(Option<&'a LabelRows>);

impl DocumentLabels<'_> {
    /// Include only this document's cache rows so unrelated label updates leave it fresh.
    pub(super) fn config_hash(&self, chunking_hash: &[u8; 32]) -> [u8; 32] {
        let mut hash = hash_length_delimited(&[b"search-labels-v1", chunking_hash]);
        for ((start, end, body, heading), context) in self
            .0
            .into_iter()
            .flatten()
        {
            hash = hash_length_delimited(&[
                &hash,
                &(*start as u64).to_le_bytes(),
                &(*end as u64).to_le_bytes(),
                body,
                heading.as_bytes(),
                context
                    .label
                    .as_bytes(),
            ]);
            if let Some(questions) = &context.questions {
                hash = hash_questions(&hash, questions);
            }
        }
        hash
    }

    pub(super) fn apply(
        &self,
        chunker: &Chunker,
        text: &str,
        scaffolding_spans: &[Range<usize>],
        path: &str,
        chunks: &mut [Chunk],
    ) -> Result<(), IngestError> {
        for chunk in chunks {
            let heading = if chunk
                .heading_path
                .is_empty()
            {
                chunk
                    .context_prefix
                    .clone()
            } else {
                chunk
                    .heading_path
                    .join(" > ")
            };
            let key = (
                chunk
                    .range
                    .start,
                chunk
                    .range
                    .end,
                chunk.content_hash,
                heading,
            );
            let context = self
                .0
                .and_then(|rows| rows.get(&key))
                .ok_or_else(|| {
                    IngestError::InvalidInput(format!(
                        "missing context label for {path:?} at {:?}",
                        chunk.range
                    ))
                })?;

            let passage = strip_html_scaffolding_for_range(text, &chunk.range, scaffolding_spans);
            let fitted = fit_label(chunker, chunk, &passage, &context.label)?;
            chunk.keyword_input_hash = hash_length_delimited(&[
                b"keyword",
                chunker.config_hash(),
                fitted
                    .rendered
                    .as_bytes(),
            ]);
            // A question triple replaces only the label on the vector side.
            chunk.vector_input_hash = if let Some(questions) = &context.questions {
                chunk.questions = Some(questions.clone());
                hash_questions(&chunk.vector_input_hash, questions)
            } else {
                hash_length_delimited(&[
                    b"vector",
                    chunker.config_hash(),
                    fitted
                        .rendered
                        .as_bytes(),
                ])
            };
            chunk.context_prefix = fitted.prefix;
            chunk.token_count = fitted.token_count;
        }
        Ok(())
    }
}

fn hash_questions(base: &[u8; 32], questions: &[String; 3]) -> [u8; 32] {
    hash_length_delimited(&[
        b"question-vectors-v1",
        base,
        questions[0].as_bytes(),
        questions[1].as_bytes(),
        questions[2].as_bytes(),
    ])
}

struct FittedLabel {
    prefix: String,
    rendered: String,
    token_count: usize,
}

/// Shorten only the label, recounting the WordPiece budget with framing and special tokens.
fn fit_label(
    chunker: &Chunker,
    chunk: &Chunk,
    passage: &str,
    label: &str,
) -> Result<FittedLabel, IngestError> {
    let heading = &chunk.context_prefix;
    let render = |label: &str| -> Result<_, IngestError> {
        let prefix = if heading.is_empty() {
            label.to_owned()
        } else {
            format!("{label}\n{heading}")
        };
        let rendered = assemble_index_text(
            &prefix,
            chunk
                .code_language
                .as_deref(),
            passage,
        );
        let token_count = chunker.count_tokens(&rendered, true)?;
        Ok(FittedLabel {
            prefix,
            rendered,
            token_count,
        })
    };
    let full = render(label)?;
    if full.token_count <= DEFAULT_MAX_TOKENS {
        return Ok(full);
    }

    // The pinned BGE tokenizer splits on whitespace before WordPiece tokenization.
    let boundaries: Vec<_> = label
        .match_indices(char::is_whitespace)
        .map(|(end, _)| end)
        .collect();
    let mut low = 0;
    let mut high = boundaries.len();
    let mut best = None;
    while low < high {
        let middle = low + (high - low) / 2;
        let candidate = render(label[..boundaries[middle]].trim_end())?;
        if candidate.token_count <= DEFAULT_MAX_TOKENS {
            best = Some(candidate);
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    best.ok_or_else(|| {
        IngestError::InvalidInput(format!(
            "context label cannot fit within {DEFAULT_MAX_TOKENS} tokens at {:?}",
            chunk.range
        ))
    })
}
