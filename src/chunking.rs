use std::fmt;
use std::fs;
use std::io;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use tokenizers::Tokenizer;

use crate::parsing::{BlockKind, DocumentBlock, ParsedDocument};

/// Default maximum token count per chunk, including context and special tokens.
pub const DEFAULT_MAX_TOKENS: usize = 256;

/// Default local path for the pinned BGE-small-en-v1.5 tokenizer file.
pub const DEFAULT_TOKENIZER_PATH: &str = "models/bge-small-en-v1.5/tokenizer.json";

/// Pinned Hugging Face model identifier for the tokenizer.
pub const TOKENIZER_ID: &str = "BAAI/bge-small-en-v1.5";

/// Pinned Hugging Face revision commit for `models/bge-small-en-v1.5/tokenizer.json`.
pub const TOKENIZER_REVISION: &str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a";

/// Pinned BLAKE3 digest of `models/bge-small-en-v1.5/tokenizer.json`.
pub const DEFAULT_TOKENIZER_BLAKE3: &str =
    "6e933bf59db40b8b2a0de480fe5006662770757e1e1671eb7e48ff6a5f00b0b4";

const PARSER_VERSION: u32 = 1;
const CHUNKER_VERSION: u32 = 1;
const CONTEXT_POLICY_VERSION: u32 = 1;

/// A passage derived from a parsed document, with its original byte range kept separate
/// from generated context prefixes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Half-open UTF-8 byte range into the original document text.
    pub range: Range<usize>,
    /// Full document heading path preserved for citations.
    pub heading_path: Vec<Arc<str>>,
    /// Trimmed title and heading context prepended to index inputs.
    pub context_prefix: String,
    /// Optional code fence language label prepended to continuation code fragments.
    pub code_language: Option<String>,
    /// Final token count of the assembled index text, including special tokens.
    pub token_count: usize,
    /// BLAKE3 hash of the original passage bytes `&source[range]`.
    pub content_hash: [u8; 32],
    /// Length-delimited BLAKE3 hash of the versioned keyword indexing input.
    pub keyword_input_hash: [u8; 32],
    /// Length-delimited BLAKE3 hash of the versioned vector indexing input.
    pub vector_input_hash: [u8; 32],
}

impl Chunk {
    /// Assemble the index text corresponding to this chunk for the same original document
    /// passed to [`Chunker::chunk_document`].
    ///
    /// # Panics
    ///
    /// Panics if `self.range` is out of bounds or not on UTF-8 character boundaries in `source`.
    pub fn index_text(&self, source: &str) -> String {
        assemble_index_text(
            &self.context_prefix,
            self.code_language
                .as_deref(),
            &source[self
                .range
                .clone()],
        )
    }
}

/// Errors produced when loading a tokenizer or chunking a document.
#[derive(Debug)]
pub enum ChunkError {
    Io(io::Error),
    Tokenizer(String),
    DigestMismatch {
        path: String,
        expected: String,
        actual: String,
    },
    InvalidLimit(usize),
    TokenLimitExceeded {
        max_tokens: usize,
        actual_tokens: usize,
    },
}

impl fmt::Display for ChunkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "tokenizer I/O: {error}"),
            Self::Tokenizer(message) => write!(formatter, "tokenizer: {message}"),
            Self::DigestMismatch {
                path,
                expected,
                actual,
            } => write!(
                formatter,
                "tokenizer digest mismatch for {path}: expected {expected}, got {actual}"
            ),
            Self::InvalidLimit(limit) => {
                write!(
                    formatter,
                    "chunk token limit must be at least 16, got {limit}"
                )
            }
            Self::TokenLimitExceeded {
                max_tokens,
                actual_tokens,
            } => write!(
                formatter,
                "chunk requires {actual_tokens} tokens, exceeding limit of {max_tokens}"
            ),
        }
    }
}

impl std::error::Error for ChunkError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Tokenizer(_)
            | Self::DigestMismatch { .. }
            | Self::InvalidLimit(_)
            | Self::TokenLimitExceeded { .. } => None,
        }
    }
}

/// Structure-aware document chunker backed by a pinned Hugging Face tokenizer.
pub struct Chunker {
    tokenizer: Tokenizer,
    max_tokens: usize,
    context_budget: usize,
    config_hash: [u8; 32],
}

impl Chunker {
    /// Load a tokenizer file without digest verification and disable automatic truncation.
    ///
    /// # Errors
    ///
    /// Returns an error if `max_tokens` is below 16 or the tokenizer cannot be read/parsed.
    pub fn from_file(path: &Path, max_tokens: usize) -> Result<Self, ChunkError> {
        let bytes = fs::read(path).map_err(ChunkError::Io)?;
        let digest = blake3::hash(&bytes)
            .to_hex()
            .to_string();
        Self::from_bytes(&bytes, &digest, max_tokens)
    }

    /// Load a tokenizer file after verifying its BLAKE3 hex digest, disabling automatic truncation.
    ///
    /// # Errors
    ///
    /// Returns an error if `max_tokens` is below 16, the file cannot be read, the digest
    /// does not match `expected_blake3_hex`, or the tokenizer cannot be parsed.
    pub fn from_pinned_file(
        path: &Path,
        expected_blake3_hex: &str,
        max_tokens: usize,
    ) -> Result<Self, ChunkError> {
        let bytes = fs::read(path).map_err(ChunkError::Io)?;
        let actual = blake3::hash(&bytes)
            .to_hex()
            .to_string();
        if actual != expected_blake3_hex {
            return Err(ChunkError::DigestMismatch {
                path: path
                    .display()
                    .to_string(),
                expected: expected_blake3_hex.to_owned(),
                actual,
            });
        }

        Self::from_bytes(&bytes, &actual, max_tokens)
    }

    /// Build a `Chunker` from already-read tokenizer bytes so the parsed model matches the
    /// hashed bytes without rereading disk. Enforces `max_tokens >= 16`, disables automatic
    /// truncation, reserves 25% for context prefixes, and hashes all versioned settings.
    fn from_bytes(
        bytes: &[u8],
        tokenizer_digest: &str,
        max_tokens: usize,
    ) -> Result<Self, ChunkError> {
        if max_tokens < 16 {
            return Err(ChunkError::InvalidLimit(max_tokens));
        }

        let mut tokenizer = Tokenizer::from_bytes(bytes)
            .map_err(|error| ChunkError::Tokenizer(error.to_string()))?;
        tokenizer
            .with_truncation(None)
            .map_err(|error| ChunkError::Tokenizer(error.to_string()))?;

        let context_budget = max_tokens / 4;
        let config_hash = hash_length_delimited(&[
            &PARSER_VERSION.to_le_bytes(),
            &CHUNKER_VERSION.to_le_bytes(),
            &CONTEXT_POLICY_VERSION.to_le_bytes(),
            TOKENIZER_ID.as_bytes(),
            TOKENIZER_REVISION.as_bytes(),
            tokenizer_digest.as_bytes(),
            &(max_tokens as u64).to_le_bytes(),
            &(context_budget as u64).to_le_bytes(),
        ]);

        Ok(Self {
            tokenizer,
            max_tokens,
            context_budget,
            config_hash,
        })
    }

    /// Return the configured maximum tokens per chunk (including context and special tokens).
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Return the versioned BLAKE3 hash identifying this chunking configuration.
    pub fn config_hash(&self) -> &[u8; 32] {
        &self.config_hash
    }

    /// Count tokens in `text`, optionally including model special tokens.
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer fails to encode `text`.
    pub fn count_tokens(&self, text: &str, add_special_tokens: bool) -> Result<usize, ChunkError> {
        let encoding = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|error| ChunkError::Tokenizer(error.to_string()))?;
        Ok(encoding.len())
    }

    /// Split a parsed document into structure-aware chunks within `self.max_tokens()`.
    ///
    /// # Errors
    ///
    /// Returns an error if tokenization fails or a single minimal unit exceeds the limit.
    ///
    /// # Panics
    ///
    /// Panics if any block range in `document` is out of bounds or not on UTF-8 character
    /// boundaries in `source`.
    pub fn chunk_document(
        &self,
        source: &str,
        document: &ParsedDocument,
    ) -> Result<Vec<Chunk>, ChunkError> {
        let mut chunks = Vec::new();
        let mut pending: Option<PendingChunk> = None;

        // Walk only top-level blocks (`depth == 0`) because container blocks such as lists
        // and blockquotes overlap their children and tight lists have no paragraph children.
        for (block_index, block) in document
            .blocks
            .iter()
            .enumerate()
        {
            if block.depth != 0 {
                continue;
            }
            if matches!(block.kind, BlockKind::Heading { .. } | BlockKind::Rule) {
                self.flush_pending(&mut chunks, source, &mut pending)?;
                continue;
            }

            let trimmed = trim_range(
                source,
                block
                    .range
                    .clone(),
            );
            if trimmed.is_empty() {
                continue;
            }

            let context_prefix = self.build_context_prefix(&document.title, &block.heading_path)?;
            if let BlockKind::Code { language } = &block.kind {
                self.handle_code_block(
                    &mut chunks,
                    &mut pending,
                    source,
                    trimmed,
                    block,
                    context_prefix,
                    language.as_deref(),
                )?;
                continue;
            }

            self.handle_non_code_block(
                &mut chunks,
                &mut pending,
                source,
                trimmed,
                block_index,
                block,
                &document.blocks,
                context_prefix,
            )?;
        }

        self.flush_pending(&mut chunks, source, &mut pending)?;
        Ok(chunks)
    }

    fn flush_pending(
        &self,
        chunks: &mut Vec<Chunk>,
        source: &str,
        pending: &mut Option<PendingChunk>,
    ) -> Result<(), ChunkError> {
        let Some(active) = pending.take() else {
            return Ok(());
        };
        self.push_range(
            chunks,
            source,
            active.range,
            active.heading_path,
            active.context_prefix,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_code_block(
        &self,
        chunks: &mut Vec<Chunk>,
        pending: &mut Option<PendingChunk>,
        source: &str,
        trimmed: Range<usize>,
        block: &DocumentBlock,
        context_prefix: String,
        code_language: Option<&str>,
    ) -> Result<(), ChunkError> {
        if let Some(active) = pending.take() {
            let combined = trim_range(
                source,
                active
                    .range
                    .start..trimmed.end,
            );
            if active.heading_path == block.heading_path
                && self.fits(&active.context_prefix, None, &source[combined.clone()])?
            {
                return self.push_range(
                    chunks,
                    source,
                    combined,
                    active.heading_path,
                    active.context_prefix,
                    None,
                );
            }

            // Keep the code example with its introduction paragraph when the pair fits
            // in a fresh chunk.
            if active.heading_path == block.heading_path
                && let Some((prev_end, intro)) = active.split_intro()
            {
                let pair = trim_range(source, intro.start..trimmed.end);
                if self.fits(&context_prefix, None, &source[pair.clone()])? {
                    if let Some(prefix_end) = prev_end {
                        let before = trim_range(
                            source,
                            active
                                .range
                                .start..prefix_end,
                        );
                        if !before.is_empty() {
                            self.push_range(
                                chunks,
                                source,
                                before,
                                active.heading_path,
                                active.context_prefix,
                                None,
                            )?;
                        }
                    }
                    return self.push_range(
                        chunks,
                        source,
                        pair,
                        block
                            .heading_path
                            .clone(),
                        context_prefix,
                        None,
                    );
                }
            }

            self.push_range(
                chunks,
                source,
                active.range,
                active.heading_path,
                active.context_prefix,
                None,
            )?;
        }

        self.push_code_block(
            chunks,
            source,
            trimmed,
            &block.heading_path,
            &context_prefix,
            code_language,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_non_code_block(
        &self,
        chunks: &mut Vec<Chunk>,
        pending: &mut Option<PendingChunk>,
        source: &str,
        trimmed: Range<usize>,
        block_index: usize,
        block: &DocumentBlock,
        all_blocks: &[DocumentBlock],
        context_prefix: String,
    ) -> Result<(), ChunkError> {
        let is_paragraph = matches!(block.kind, BlockKind::Paragraph);
        if let Some(mut active) = pending.take() {
            if active.heading_path == block.heading_path {
                let combined = trim_range(
                    source,
                    active
                        .range
                        .start..trimmed.end,
                );
                if self.fits(&active.context_prefix, None, &source[combined.clone()])? {
                    active.prev_end = Some(
                        active
                            .range
                            .end,
                    );
                    active.range = combined;
                    active.last_paragraph = is_paragraph.then_some(trimmed);
                    *pending = Some(active);
                    return Ok(());
                }
            }

            self.push_range(
                chunks,
                source,
                active.range,
                active.heading_path,
                active.context_prefix,
                None,
            )?;
        }

        if self.fits(&context_prefix, None, &source[trimmed.clone()])? {
            *pending = Some(PendingChunk {
                range: trimmed.clone(),
                heading_path: block
                    .heading_path
                    .clone(),
                context_prefix,
                prev_end: None,
                last_paragraph: is_paragraph.then_some(trimmed),
            });
            return Ok(());
        }

        if matches!(block.kind, BlockKind::List | BlockKind::Quote) {
            self.push_container_block(
                chunks,
                source,
                trimmed,
                block_index,
                block,
                all_blocks,
                &context_prefix,
            )
        } else {
            self.push_prose_block(
                chunks,
                source,
                trimmed,
                &block.heading_path,
                &context_prefix,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_container_block(
        &self,
        chunks: &mut Vec<Chunk>,
        source: &str,
        container_range: Range<usize>,
        block_index: usize,
        container_block: &DocumentBlock,
        all_blocks: &[DocumentBlock],
        context_prefix: &str,
    ) -> Result<(), ChunkError> {
        let nested_codes = collect_nested_codes(
            &all_blocks[block_index + 1..],
            container_block
                .range
                .end,
        );
        if nested_codes.is_empty() {
            return self.push_prose_block(
                chunks,
                source,
                container_range,
                &container_block.heading_path,
                context_prefix,
            );
        }

        let mut cursor = container_range.start;
        for (code_range, code_language) in nested_codes {
            let code_trimmed = trim_range(source, code_range);
            if code_trimmed.is_empty() || code_trimmed.start < cursor {
                continue;
            }

            if code_trimmed.start > cursor {
                // Keep a nested code example with its introduction paragraph when both fit
                // in a fresh chunk.
                if let Some(intro) = find_preceding_paragraph(
                    &all_blocks[block_index + 1..],
                    cursor,
                    code_trimmed.start,
                    source,
                ) {
                    let pair = trim_range(source, intro.start..code_trimmed.end);
                    if self.fits(context_prefix, None, &source[pair.clone()])? {
                        let before = trim_range(source, cursor..intro.start);
                        if !before.is_empty() {
                            self.push_prose_block(
                                chunks,
                                source,
                                before,
                                &container_block.heading_path,
                                context_prefix,
                            )?;
                        }
                        self.push_range(
                            chunks,
                            source,
                            pair,
                            container_block
                                .heading_path
                                .clone(),
                            context_prefix.to_owned(),
                            None,
                        )?;
                        cursor = code_trimmed.end;
                        continue;
                    }
                }

                let prose_before = trim_range(source, cursor..code_trimmed.start);
                if !prose_before.is_empty() {
                    self.push_prose_block(
                        chunks,
                        source,
                        prose_before,
                        &container_block.heading_path,
                        context_prefix,
                    )?;
                }
            }

            self.push_code_block(
                chunks,
                source,
                code_trimmed.clone(),
                &container_block.heading_path,
                context_prefix,
                code_language,
            )?;
            cursor = code_trimmed.end;
        }

        if cursor < container_range.end {
            let tail = trim_range(source, cursor..container_range.end);
            if !tail.is_empty() {
                self.push_prose_block(
                    chunks,
                    source,
                    tail,
                    &container_block.heading_path,
                    context_prefix,
                )?;
            }
        }

        Ok(())
    }

    fn build_context_prefix(
        &self,
        title: &str,
        heading_path: &[Arc<str>],
    ) -> Result<String, ChunkError> {
        let mut parts: Vec<&str> = Vec::with_capacity(heading_path.len() + 1);
        let trimmed_title = title.trim();
        if !trimmed_title.is_empty() {
            parts.push(trimmed_title);
        }

        for heading in heading_path {
            let trimmed_heading = heading.trim();
            if !trimmed_heading.is_empty() {
                parts.push(trimmed_heading);
            }
        }

        // Deduplicate occurrences of the document title while keeping the rightmost
        // (nearest) match so tight budgets never discard the nearest heading.
        if !trimmed_title.is_empty() {
            let mut seen_title = false;
            let mut keep = vec![true; parts.len()];
            for index in (0..parts.len()).rev() {
                if parts[index] == trimmed_title {
                    if seen_title {
                        keep[index] = false;
                    } else {
                        seen_title = true;
                    }
                }
            }
            let mut write = 0;
            for read in 0..parts.len() {
                if keep[read] {
                    parts[write] = parts[read];
                    write += 1;
                }
            }
            parts.truncate(write);
        }

        if parts.is_empty() || self.context_budget == 0 {
            return Ok(String::new());
        }

        // Preserve the nearest heading first by dropping outer parts from the front.
        for start in 0..parts.len() {
            let candidate = parts[start..].join(" > ");
            if self.count_tokens(&candidate, false)? <= self.context_budget {
                return Ok(candidate);
            }
        }

        // Even the nearest heading exceeded the 25% cap; trim it on a UTF-8 token boundary.
        let nearest = parts[parts.len() - 1];
        self.trim_to_token_budget(nearest, self.context_budget)
    }

    fn trim_to_token_budget(&self, text: &str, budget: usize) -> Result<String, ChunkError> {
        if budget == 0 || text.is_empty() {
            return Ok(String::new());
        }

        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|error| ChunkError::Tokenizer(error.to_string()))?;
        let offsets = encoding.get_offsets();
        let mut best_end = 0;

        for &(_, end) in offsets
            .iter()
            .take(budget)
        {
            if end <= text.len() && text.is_char_boundary(end) {
                best_end = end;
            }
        }

        if best_end > 0 {
            let candidate = text[..best_end].trim_end();
            if !candidate.is_empty() && self.count_tokens(candidate, false)? <= budget {
                return Ok(candidate.to_owned());
            }
        }

        // Fallback binary search on valid UTF-8 char boundaries.
        let boundaries: Vec<usize> = text
            .char_indices()
            .skip(1)
            .map(|(index, _)| index)
            .chain(std::iter::once(text.len()))
            .collect();
        let best_index = max_fitting_index(boundaries.len(), |index| {
            let candidate = text[..boundaries[index]].trim_end();
            Ok(self.count_tokens(candidate, false)? <= budget)
        })?;
        let fit = best_index.map_or(0, |index| boundaries[index]);

        Ok(text[..fit]
            .trim_end()
            .to_owned())
    }

    fn fits(
        &self,
        context_prefix: &str,
        code_language: Option<&str>,
        snippet: &str,
    ) -> Result<bool, ChunkError> {
        let assembled = assemble_index_text(context_prefix, code_language, snippet);
        Ok(self.count_tokens(&assembled, true)? <= self.max_tokens)
    }

    fn push_prose_block(
        &self,
        chunks: &mut Vec<Chunk>,
        source: &str,
        range: Range<usize>,
        heading_path: &[Arc<str>],
        context_prefix: &str,
    ) -> Result<(), ChunkError> {
        let sentences = sentence_ranges(source, range);
        let mut current: Option<Range<usize>> = None;

        for sentence in sentences {
            if let Some(active) = current.take() {
                let combined = trim_range(source, active.start..sentence.end);
                if self.fits(context_prefix, None, &source[combined.clone()])? {
                    current = Some(combined);
                    continue;
                }
                self.push_range(
                    chunks,
                    source,
                    active,
                    heading_path.to_vec(),
                    context_prefix.to_owned(),
                    None,
                )?;
            }

            if self.fits(context_prefix, None, &source[sentence.clone()])? {
                current = Some(sentence);
            } else {
                let pieces = self.split_by_tokens(source, sentence, context_prefix, None, None)?;
                for piece in pieces {
                    self.push_range(
                        chunks,
                        source,
                        piece,
                        heading_path.to_vec(),
                        context_prefix.to_owned(),
                        None,
                    )?;
                }
            }
        }

        if let Some(active) = current {
            self.push_range(
                chunks,
                source,
                active,
                heading_path.to_vec(),
                context_prefix.to_owned(),
                None,
            )?;
        }

        Ok(())
    }

    fn push_code_block(
        &self,
        chunks: &mut Vec<Chunk>,
        source: &str,
        range: Range<usize>,
        heading_path: &[Arc<str>],
        context_prefix: &str,
        code_language: Option<&str>,
    ) -> Result<(), ChunkError> {
        if self.fits(context_prefix, None, &source[range.clone()])? {
            return self.push_range(
                chunks,
                source,
                range,
                heading_path.to_vec(),
                context_prefix.to_owned(),
                None,
            );
        }

        let block_start = range.start;
        let lines = line_ranges(source, range);
        let mut current: Option<Range<usize>> = None;

        for line in lines {
            if let Some(active) = current.take() {
                let combined = trim_range(source, active.start..line.end);
                let label = continuation_label(combined.start, block_start, code_language);
                if self.fits(context_prefix, label, &source[combined.clone()])? {
                    current = Some(combined);
                    continue;
                }
                let active_label = continuation_label(active.start, block_start, code_language);
                self.push_range(
                    chunks,
                    source,
                    active,
                    heading_path.to_vec(),
                    context_prefix.to_owned(),
                    active_label.map(str::to_owned),
                )?;
            }

            let line_label = continuation_label(line.start, block_start, code_language);
            if self.fits(context_prefix, line_label, &source[line.clone()])? {
                current = Some(line);
            } else {
                let pieces = self.split_by_tokens(
                    source,
                    line,
                    context_prefix,
                    code_language,
                    Some(block_start),
                )?;
                for piece in pieces {
                    let piece_label = continuation_label(piece.start, block_start, code_language);
                    self.push_range(
                        chunks,
                        source,
                        piece,
                        heading_path.to_vec(),
                        context_prefix.to_owned(),
                        piece_label.map(str::to_owned),
                    )?;
                }
            }
        }

        if let Some(active) = current {
            let active_label = continuation_label(active.start, block_start, code_language);
            self.push_range(
                chunks,
                source,
                active,
                heading_path.to_vec(),
                context_prefix.to_owned(),
                active_label.map(str::to_owned),
            )?;
        }

        Ok(())
    }

    fn split_by_tokens(
        &self,
        source: &str,
        range: Range<usize>,
        context_prefix: &str,
        code_language: Option<&str>,
        block_start: Option<usize>,
    ) -> Result<Vec<Range<usize>>, ChunkError> {
        let candidate_ends = self.collect_split_ends(source, &range)?;
        let mut pieces = Vec::new();
        let mut start = range.start;
        let mut cursor = 0;

        while start < range.end {
            let remaining = trim_range(source, start..range.end);
            if remaining.is_empty() {
                break;
            }
            start = remaining.start;

            while cursor < candidate_ends.len() && candidate_ends[cursor] <= start {
                cursor += 1;
            }

            let piece_label = match block_start {
                Some(origin) => continuation_label(start, origin, code_language),
                None => code_language,
            };

            // Cap each binary-search window to `max_tokens + 1` token ends so long
            // punctuation-free runs stay near-linear instead of re-encoding the suffix.
            let window_end = (cursor + self.max_tokens + 1).min(candidate_ends.len());
            let window = &candidate_ends[cursor..window_end];
            if window.is_empty() {
                return Err(ChunkError::TokenLimitExceeded {
                    max_tokens: self.max_tokens,
                    actual_tokens: self.count_tokens(
                        &assemble_index_text(
                            context_prefix,
                            piece_label,
                            &source[start..remaining.end],
                        ),
                        true,
                    )?,
                });
            }

            let best_index = max_fitting_index(window.len(), |index| {
                let piece_range = trim_range(source, start..window[index]);
                if piece_range.is_empty() {
                    return Ok(true);
                }
                self.fits(context_prefix, piece_label, &source[piece_range])
            })?;
            let Some(used_index) = best_index else {
                let piece_range = trim_range(source, start..window[0]);
                let actual_tokens = self.count_tokens(
                    &assemble_index_text(context_prefix, piece_label, &source[piece_range]),
                    true,
                )?;
                return Err(ChunkError::TokenLimitExceeded {
                    max_tokens: self.max_tokens,
                    actual_tokens,
                });
            };
            let end = window[used_index];

            let piece_range = trim_range(source, start..end);
            if !piece_range.is_empty() {
                pieces.push(piece_range);
            }
            start = end;
            cursor += used_index + 1;
        }

        Ok(pieces)
    }

    fn collect_split_ends(
        &self,
        source: &str,
        range: &Range<usize>,
    ) -> Result<Vec<usize>, ChunkError> {
        let slice = &source[range.clone()];
        let encoding = self
            .tokenizer
            .encode(slice, false)
            .map_err(|error| ChunkError::Tokenizer(error.to_string()))?;
        let mut candidate_ends = Vec::with_capacity(encoding.len());

        for &(_, end) in encoding.get_offsets() {
            let abs_end = range.start + end;
            if abs_end > range.start
                && abs_end <= range.end
                && source.is_char_boundary(abs_end)
                && candidate_ends.last() != Some(&abs_end)
            {
                candidate_ends.push(abs_end);
            }
        }

        if candidate_ends.is_empty() {
            candidate_ends = slice
                .char_indices()
                .skip(1)
                .map(|(offset, _)| range.start + offset)
                .chain(std::iter::once(range.end))
                .collect();
        } else if candidate_ends.last() != Some(&range.end) {
            candidate_ends.push(range.end);
        }

        Ok(candidate_ends)
    }

    fn push_range(
        &self,
        chunks: &mut Vec<Chunk>,
        source: &str,
        range: Range<usize>,
        heading_path: Vec<Arc<str>>,
        context_prefix: String,
        code_language: Option<String>,
    ) -> Result<(), ChunkError> {
        let range = trim_range(source, range);
        if range.is_empty() {
            return Ok(());
        }

        let passage = &source[range.clone()];
        let index_text = assemble_index_text(&context_prefix, code_language.as_deref(), passage);
        let token_count = self.count_tokens(&index_text, true)?;
        if token_count > self.max_tokens {
            return Err(ChunkError::TokenLimitExceeded {
                max_tokens: self.max_tokens,
                actual_tokens: token_count,
            });
        }

        let content_hash = *blake3::hash(passage.as_bytes()).as_bytes();
        let keyword_input_hash =
            hash_length_delimited(&[b"keyword", &self.config_hash, index_text.as_bytes()]);
        let vector_input_hash =
            hash_length_delimited(&[b"vector", &self.config_hash, index_text.as_bytes()]);

        chunks.push(Chunk {
            range,
            heading_path,
            context_prefix,
            code_language,
            token_count,
            content_hash,
            keyword_input_hash,
            vector_input_hash,
        });

        Ok(())
    }
}

struct PendingChunk {
    range: Range<usize>,
    heading_path: Vec<Arc<str>>,
    context_prefix: String,
    prev_end: Option<usize>,
    last_paragraph: Option<Range<usize>>,
}

impl PendingChunk {
    fn split_intro(&self) -> Option<(Option<usize>, Range<usize>)> {
        let intro = self
            .last_paragraph
            .clone()?;
        Some((self.prev_end, intro))
    }
}

/// Collect non-overlapping nested code blocks inside a top-level container block.
fn collect_nested_codes(
    descendants: &[DocumentBlock],
    container_end: usize,
) -> Vec<(Range<usize>, Option<&str>)> {
    let mut codes = Vec::new();
    for block in descendants {
        if block.depth == 0
            || block
                .range
                .start
                >= container_end
        {
            break;
        }
        if let BlockKind::Code { language } = &block.kind {
            codes.push((
                block
                    .range
                    .clone(),
                language.as_deref(),
            ));
        }
    }

    codes
}

/// Find the last paragraph inside `[cursor, code_start)` to pair with a nested code block.
fn find_preceding_paragraph(
    descendants: &[DocumentBlock],
    cursor: usize,
    code_start: usize,
    source: &str,
) -> Option<Range<usize>> {
    let mut candidate = None;
    for block in descendants {
        if block.depth == 0
            || block
                .range
                .start
                >= code_start
        {
            break;
        }
        if matches!(block.kind, BlockKind::Paragraph)
            && block
                .range
                .start
                >= cursor
            && block
                .range
                .end
                <= code_start
        {
            let trimmed = trim_range(
                source,
                block
                    .range
                    .clone(),
            );
            if !trimmed.is_empty() {
                candidate = Some(trimmed);
            }
        }
    }

    candidate
}

/// Add the language label only to continuation fragments that lack the original opening fence.
fn continuation_label(
    fragment_start: usize,
    block_start: usize,
    code_language: Option<&str>,
) -> Option<&str> {
    if fragment_start == block_start {
        None
    } else {
        code_language
    }
}

fn assemble_index_text(context_prefix: &str, code_language: Option<&str>, snippet: &str) -> String {
    let mut text = String::new();
    if !context_prefix.is_empty() {
        text.push_str(context_prefix);
        text.push_str("\n\n");
    }
    if let Some(language) = code_language {
        text.push_str("```");
        text.push_str(language);
        text.push('\n');
    }
    text.push_str(snippet);
    text
}

fn trim_range(source: &str, range: Range<usize>) -> Range<usize> {
    let slice = &source[range.clone()];
    let leading = slice.len()
        - slice
            .trim_start()
            .len();
    let trimmed = slice[leading..].trim_end();
    if trimmed.is_empty() {
        return range.start..range.start;
    }

    let start = range.start + leading;
    start..start + trimmed.len()
}

fn sentence_ranges(source: &str, range: Range<usize>) -> Vec<Range<usize>> {
    let slice = &source[range.clone()];
    let mut ranges = Vec::new();
    let mut start = range.start;
    let mut chars = slice
        .char_indices()
        .peekable();

    while let Some((index, ch)) = chars.next() {
        let abs_index = range.start + index;
        if ch == '\n'
            && let Some(&(_, next_ch)) = chars.peek()
            && next_ch == '\n'
        {
            let candidate = trim_range(source, start..abs_index);
            if !candidate.is_empty() {
                ranges.push(candidate);
            }
            chars.next();
            start = abs_index + 2;
            continue;
        }

        if matches!(ch, '.' | '!' | '?') {
            let end = abs_index + ch.len_utf8();
            let is_boundary = match chars.peek() {
                None => true,
                Some(&(_, next_ch)) => next_ch.is_whitespace(),
            };
            if is_boundary {
                let candidate = trim_range(source, start..end);
                if !candidate.is_empty() {
                    ranges.push(candidate);
                }
                start = end;
            }
        }
    }

    let tail = trim_range(source, start..range.end);
    if !tail.is_empty() {
        ranges.push(tail);
    }

    ranges
}

fn line_ranges(source: &str, range: Range<usize>) -> Vec<Range<usize>> {
    let slice = &source[range.clone()];
    let mut ranges = Vec::new();
    let mut offset = range.start;

    for line in slice.split_inclusive('\n') {
        let candidate = trim_range(source, offset..offset + line.len());
        if !candidate.is_empty() {
            ranges.push(candidate);
        }
        offset += line.len();
    }

    ranges
}

/// Binary-search `0..len` for the largest index where `fits_at` returns `Ok(true)`.
fn max_fitting_index(
    len: usize,
    mut fits_at: impl FnMut(usize) -> Result<bool, ChunkError>,
) -> Result<Option<usize>, ChunkError> {
    let mut low = 0;
    let mut high = len;
    let mut best = None;

    while low < high {
        let mid = (low + high).div_ceil(2);
        if fits_at(mid - 1)? {
            best = Some(mid - 1);
            low = mid;
        } else {
            high = mid - 1;
        }
    }

    Ok(best)
}

fn hash_length_delimited(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for part in parts {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    }

    *hasher
        .finalize()
        .as_bytes()
}
