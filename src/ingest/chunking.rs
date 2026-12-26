use std::fs;
use std::io;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use tokenizers::Tokenizer;

use super::parsing::{BlockKind, DocumentBlock, ParsedDocument};

/// Default maximum token count per chunk, including context and special tokens.
/// Default chunk token limit including context and special tokens (validated in Phase 4).
pub const DEFAULT_MAX_TOKENS: usize = 512;
/// Default BM25 heading-context policy: enabled (include headings in BM25 and vectors).
pub const DEFAULT_KEYWORD_CONTEXT: bool = true;

/// Default local path for the pinned BGE-small-en-v1.5 tokenizer file.
pub const DEFAULT_TOKENIZER_PATH: &str = "models/bge-small-en-v1.5/tokenizer.json";

/// Pinned Hugging Face model identifier for the tokenizer.
pub const TOKENIZER_ID: &str = "BAAI/bge-small-en-v1.5";

/// Pinned Hugging Face revision commit for `models/bge-small-en-v1.5/tokenizer.json`.
pub const TOKENIZER_REVISION: &str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a";

/// Pinned BLAKE3 digest of `models/bge-small-en-v1.5/tokenizer.json`.
pub const DEFAULT_TOKENIZER_BLAKE3: &str =
    "6e933bf59db40b8b2a0de480fe5006662770757e1e1671eb7e48ff6a5f00b0b4";

const PARSER_VERSION: u32 = 2;
const CHUNKER_VERSION: u32 = 3;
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
#[derive(Debug, thiserror::Error)]
pub enum ChunkError {
    #[error("tokenizer I/O: {0}")]
    Io(#[source] io::Error),
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("tokenizer digest mismatch for {path}: expected {expected}, got {actual}")]
    DigestMismatch {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("chunk token limit must be at least 16, got {0}")]
    InvalidLimit(usize),
    #[error("chunk overlap ({overlap_tokens}) must be at most half of max_tokens ({max_tokens})")]
    InvalidOverlap {
        overlap_tokens: usize,
        max_tokens: usize,
    },
    #[error("chunk requires {actual_tokens} tokens, exceeding limit of {max_tokens}")]
    TokenLimitExceeded {
        max_tokens: usize,
        actual_tokens: usize,
    },
}

/// Structure-aware document chunker backed by a pinned Hugging Face tokenizer.
pub struct Chunker {
    tokenizer: Tokenizer,
    max_tokens: usize,
    overlap_tokens: usize,
    keyword_context: bool,
    context_budget: usize,
    base_config_hash: [u8; 32],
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
            overlap_tokens: 0,
            keyword_context: true,
            context_budget,
            base_config_hash: config_hash,
            config_hash,
        })
    }

    /// Recompute `config_hash` deterministically from immutable base settings and opt-in
    /// flags so builder methods are idempotent, reversible, and order-independent.
    fn refresh_config_hash(&mut self) {
        let mut hash = self.base_config_hash;
        if self.overlap_tokens > 0 {
            hash = hash_length_delimited(&[
                &hash,
                b"overlap",
                &(self.overlap_tokens as u64).to_le_bytes(),
            ]);
        }
        if !self.keyword_context {
            hash = hash_length_delimited(&[&hash, b"no-keyword-context"]);
        }
        self.config_hash = hash;
    }

    /// Control whether heading/title `context_prefix` is included in keyword (BM25)
    /// indexing. Disabling it leaves `context_prefix` intact for vector embeddings.
    /// Leaving it enabled preserves the default configuration hash.
    pub fn with_keyword_context(mut self, enabled: bool) -> Self {
        self.keyword_context = enabled;
        self.refresh_config_hash();
        self
    }

    /// Return whether heading/title context is included in keyword indexing.
    pub fn keyword_context(&self) -> bool {
        self.keyword_context
    }

    /// Enable opt-in trailing prose overlap between consecutive chunks in the same section.
    ///
    /// Leaving overlap at zero preserves the default configuration hash.
    ///
    /// # Errors
    ///
    /// Returns [`ChunkError::InvalidOverlap`] if `overlap_tokens > max_tokens / 2`.
    pub fn with_overlap_tokens(mut self, overlap_tokens: usize) -> Result<Self, ChunkError> {
        if overlap_tokens > self.max_tokens / 2 {
            return Err(ChunkError::InvalidOverlap {
                overlap_tokens,
                max_tokens: self.max_tokens,
            });
        }
        self.overlap_tokens = overlap_tokens;
        self.refresh_config_hash();
        Ok(self)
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

        // Drop finished chunks whose non-whitespace bytes are entirely parser-confirmed
        // HTML scaffolding (comments, empty `id` anchors, bare `<dl>`, `</dl>`, `</Listing>`).
        let scaffolding_spans = &document.html_scaffolding_spans;
        if !scaffolding_spans.is_empty() {
            chunks.retain(|chunk| !is_covered_by_spans(source, &chunk.range, scaffolding_spans));
        }
        if self.overlap_tokens > 0 {
            self.apply_overlap(source, &mut chunks)?;
        }

        Ok(chunks)
    }

    /// Extend consecutive prose chunks backward into the previous chunk's tail when both
    /// stay inside the same section and the expanded slice still fits within `max_tokens`.
    fn apply_overlap(&self, source: &str, chunks: &mut [Chunk]) -> Result<(), ChunkError> {
        if chunks.len() < 2 {
            return Ok(());
        }
        let originals: Vec<Range<usize>> = chunks
            .iter()
            .map(|chunk| {
                chunk
                    .range
                    .clone()
            })
            .collect();
        for index in 1..chunks.len() {
            let prev = &originals[index - 1];
            let prev_is_code = chunks[index - 1]
                .code_language
                .is_some();
            let same_heading = chunks[index - 1].heading_path == chunks[index].heading_path;
            let curr = &mut chunks[index];
            if prev_is_code
                || curr
                    .code_language
                    .is_some()
                || !same_heading
            {
                continue;
            }
            if prev.end
                > curr
                    .range
                    .start
                || !source[prev.end
                    ..curr
                        .range
                        .start]
                    .chars()
                    .all(char::is_whitespace)
            {
                continue;
            }

            let Some(tail_start) = self.overlap_start(
                source,
                prev,
                curr.range
                    .end,
                &curr.context_prefix,
            )?
            else {
                continue;
            };
            let range = trim_range(
                source,
                tail_start
                    ..curr
                        .range
                        .end,
            );
            if range.start <= prev.start
                || range.start
                    >= curr
                        .range
                        .start
            {
                continue;
            }
            let passage = &source[range.clone()];
            let index_text = assemble_index_text(&curr.context_prefix, None, passage);
            let token_count = self.count_tokens(&index_text, true)?;
            if token_count > self.max_tokens {
                continue;
            }
            curr.range = range;
            curr.token_count = token_count;
            curr.content_hash = *blake3::hash(passage.as_bytes()).as_bytes();
            let keyword_text = if self.keyword_context {
                index_text.as_str()
            } else {
                passage
            };
            curr.keyword_input_hash =
                hash_length_delimited(&[b"keyword", &self.config_hash, keyword_text.as_bytes()]);
            curr.vector_input_hash =
                hash_length_delimited(&[b"vector", &self.config_hash, index_text.as_bytes()]);
        }

        Ok(())
    }

    /// Find the earliest token start strictly inside `prev` such that the repeated tail
    /// stays within `overlap_tokens` and `tail_start..curr_end` fits within `max_tokens`.
    fn overlap_start(
        &self,
        source: &str,
        prev: &Range<usize>,
        curr_end: usize,
        context_prefix: &str,
    ) -> Result<Option<usize>, ChunkError> {
        let encoding = self
            .tokenizer
            .encode(&source[prev.clone()], false)
            .map_err(|error| ChunkError::Tokenizer(error.to_string()))?;
        let offsets = encoding.get_offsets();
        let len = offsets.len();
        if len <= 1 {
            return Ok(None);
        }
        let first_idx = len.saturating_sub(self.overlap_tokens);
        for &(rel_start, rel_end) in &offsets[first_idx..] {
            if rel_start >= rel_end {
                continue;
            }
            let abs_start = prev.start + rel_start;
            if abs_start <= prev.start || !source.is_char_boundary(abs_start) {
                continue;
            }
            let trimmed = trim_range(source, abs_start..curr_end);
            if trimmed.start <= prev.start || trimmed.start >= prev.end {
                continue;
            }
            if self.fits(context_prefix, None, &source[trimmed.clone()])? {
                return Ok(Some(trimmed.start));
            }
        }
        Ok(None)
    }

    /// Emit the buffered prose chunk (if any) when a heading, rule, or EOF ends the group.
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

    /// Place a top-level code block: append to the pending prose chunk when it fits,
    /// otherwise pair it with only the immediately preceding introduction paragraph in a
    /// fresh chunk before falling back to emitting the code block on its own.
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

    /// Accumulate a prose, list, or quote block into `pending` while it shares the same
    /// heading path and fits within `self.max_tokens`; otherwise flush `pending` and
    /// delegate oversized containers or prose to their dedicated splitters.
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

    /// Split an oversized list or blockquote around its nested code blocks so code stays
    /// intact (and paired with its intro paragraph + bare list marker when possible)
    /// while skipping quote/rule/marker-only gaps left between child blocks.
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
                // Keep a nested code example with its introduction paragraph (and any
                // immediately preceding bare list marker) when they fit in a fresh chunk.
                if let Some(intro) = find_preceding_paragraph(
                    &all_blocks[block_index + 1..],
                    cursor,
                    code_trimmed.start,
                    source,
                ) {
                    let intro_start = include_preceding_list_marker(source, cursor, intro.start);
                    let pair = trim_range(source, intro_start..code_trimmed.end);
                    let pair_range = if self.fits(context_prefix, None, &source[pair.clone()])? {
                        Some((intro_start, pair))
                    } else if intro_start != intro.start {
                        let without_marker = trim_range(source, intro.start..code_trimmed.end);
                        self.fits(context_prefix, None, &source[without_marker.clone()])?
                            .then_some((intro.start, without_marker))
                    } else {
                        None
                    };

                    if let Some((before_end, chosen_pair)) = pair_range {
                        let before = trim_range(source, cursor..before_end);
                        if !before.is_empty() && !is_structural_only_gap(&source[before.clone()]) {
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
                            chosen_pair,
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
                if !prose_before.is_empty()
                    && !is_structural_only_gap(&source[prose_before.clone()])
                {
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
            if !tail.is_empty() && !is_structural_only_gap(&source[tail.clone()]) {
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

    /// Build the `Title > H2 > H3` prefix capped at 25% of `max_tokens`.
    /// Removes duplicate occurrences of the title (keeping the rightmost/nearest match),
    /// drops outer headings first when tight, and trims even the nearest heading on a
    /// valid UTF-8 token boundary if it alone exceeds `context_budget`.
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

    /// Shorten `text` to the longest valid UTF-8 prefix whose token count (without special
    /// tokens) is at most `budget`. Uses tokenizer offsets first and falls back to binary
    /// search across character boundaries if the offset guess still exceeds `budget`.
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

    /// True when the assembled index text (prefix + optional code fence label + snippet),
    /// including model special tokens, fits within `self.max_tokens`.
    fn fits(
        &self,
        context_prefix: &str,
        code_language: Option<&str>,
        snippet: &str,
    ) -> Result<bool, ChunkError> {
        let assembled = assemble_index_text(context_prefix, code_language, snippet);
        Ok(self.count_tokens(&assembled, true)? <= self.max_tokens)
    }

    /// Greedily pack sentences from `range` into chunks, falling back to token-boundary
    /// hard splits only for single sentences that exceed `self.max_tokens` on their own.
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

    /// Emit a code block whole when it fits; otherwise pack lines, rebalance any lonely
    /// closing-fence tail chunk, and finalize each fragment with continuation labels.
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
        // Phase 1: greedily pack lines and split oversized lines (keeping short opening
        // fences paired with oversized first code lines when the budget admits code).
        let mut fragments = self.pack_code_lines(source, range, context_prefix, code_language)?;

        // Phase 2: pull trailing code lines onto a closing-fence-only tail chunk so the
        // fence stays with code context instead of becoming an isolated chunk.
        self.rebalance_closing_fence(
            &mut fragments,
            source,
            block_start,
            context_prefix,
            code_language,
        )?;

        // Phase 3: emit each fragment with its language label on continuations only.
        for fragment in fragments {
            let label = continuation_label(fragment.start, block_start, code_language);
            self.push_range(
                chunks,
                source,
                fragment,
                heading_path.to_vec(),
                context_prefix.to_owned(),
                label.map(str::to_owned),
            )?;
        }

        Ok(())
    }

    /// Pack non-empty code lines into token-bounded fragments, hard-splitting any single
    /// oversized line and keeping a short opening fence attached to an oversized first
    /// code line when the first split fragment actually reaches into the code.
    fn pack_code_lines(
        &self,
        source: &str,
        range: Range<usize>,
        context_prefix: &str,
        code_language: Option<&str>,
    ) -> Result<Vec<Range<usize>>, ChunkError> {
        let block_start = range.start;
        let lines = line_ranges(source, range);
        let mut fragments: Vec<Range<usize>> = Vec::new();
        let mut current: Option<Range<usize>> = None;
        let mut line_index = 0;

        while line_index < lines.len() {
            let line = lines[line_index].clone();
            if let Some(active) = current.take() {
                let combined = trim_range(source, active.start..line.end);
                let label = continuation_label(combined.start, block_start, code_language);
                if self.fits(context_prefix, label, &source[combined.clone()])? {
                    current = Some(combined);
                    line_index += 1;
                    continue;
                }
                fragments.push(active);
            }

            let line_label = continuation_label(line.start, block_start, code_language);
            let line_fits = self.fits(context_prefix, line_label, &source[line.clone()])?;

            if line_index == 0
                && line_index + 1 < lines.len()
                && line_fits
                && is_opening_fence_line(&source[line.clone()])
            {
                let next_line = &lines[line_index + 1];
                let next_label = continuation_label(next_line.start, block_start, code_language);
                if !self.fits(context_prefix, next_label, &source[next_line.clone()])? {
                    let combined = trim_range(source, line.start..next_line.end);
                    let pieces = self.split_by_tokens(
                        source,
                        combined,
                        context_prefix,
                        code_language,
                        Some(block_start),
                    )?;
                    // Only commit the combined split when the first fragment actually
                    // reaches past the opening fence line into the code body.
                    if pieces
                        .first()
                        .is_some_and(|first| first.end > line.end)
                    {
                        fragments.extend(pieces);
                        line_index += 2;
                        continue;
                    }
                }
            }

            if line_fits {
                current = Some(line);
            } else {
                let pieces = self.split_by_tokens(
                    source,
                    line,
                    context_prefix,
                    code_language,
                    Some(block_start),
                )?;
                fragments.extend(pieces);
            }
            line_index += 1;
        }

        if let Some(active) = current {
            fragments.push(active);
        }

        Ok(fragments)
    }

    /// Pull lines (or the whole preceding single-line fragment, e.g. a token-split tail)
    /// onto a closing-fence-only tail chunk so closing fences stay attached to real code.
    fn rebalance_closing_fence(
        &self,
        fragments: &mut Vec<Range<usize>>,
        source: &str,
        block_start: usize,
        context_prefix: &str,
        code_language: Option<&str>,
    ) -> Result<(), ChunkError> {
        if fragments.len() < 2 {
            return Ok(());
        }

        while fragments.len() >= 2 {
            let last_index = fragments.len() - 1;
            let prev_index = last_index - 1;
            if !is_closing_fence_tail(&source[fragments[last_index].clone()]) {
                break;
            }

            let prev_lines = line_ranges(source, fragments[prev_index].clone());
            if prev_lines.len() < 2 {
                // Previous fragment is one line (often the tail of a token-split line);
                // merge it whole with the closing fence if the combined chunk fits.
                let merged = trim_range(
                    source,
                    fragments[prev_index].start..fragments[last_index].end,
                );
                let label = continuation_label(merged.start, block_start, code_language);
                if !self.fits(context_prefix, label, &source[merged.clone()])? {
                    break;
                }
                fragments[prev_index] = merged;
                fragments.pop();
                continue;
            }

            let moved = &prev_lines[prev_lines.len() - 1];
            let candidate_last = trim_range(source, moved.start..fragments[last_index].end);
            let label = continuation_label(candidate_last.start, block_start, code_language);
            if !self.fits(context_prefix, label, &source[candidate_last.clone()])? {
                break;
            }

            let candidate_prev = trim_range(
                source,
                fragments[prev_index].start..prev_lines[prev_lines.len() - 2].end,
            );
            if candidate_prev.is_empty() {
                break;
            }

            fragments[prev_index] = candidate_prev;
            fragments[last_index] = candidate_last;
        }

        Ok(())
    }

    /// Hard-split an oversized prose sentence or code line along valid UTF-8 tokenizer
    /// end offsets, using a sliding window of at most `max_tokens + 1` candidate ends so
    /// very long runs stay near-linear.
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

    /// Collect sorted, deduplicated absolute byte offsets where tokens end inside `range`,
    /// falling back to Unicode character boundaries if the tokenizer yields no offsets.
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

    /// Finalize one chunk: trim outer whitespace, recount tokens on the assembled index
    /// text (failing if over `max_tokens`), and compute content, keyword, and vector hashes.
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

        let keyword_owned;
        let keyword_text = if self.keyword_context {
            index_text.as_str()
        } else {
            keyword_owned = assemble_index_text("", code_language.as_deref(), passage);
            keyword_owned.as_str()
        };
        let keyword_input_hash =
            hash_length_delimited(&[b"keyword", &self.config_hash, keyword_text.as_bytes()]);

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

pub(crate) fn assemble_index_text(
    context_prefix: &str,
    code_language: Option<&str>,
    snippet: &str,
) -> String {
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

/// Return the earlier start offset when a bare list marker immediately precedes `intro_start`
/// within `[cursor, intro_start)`.
fn include_preceding_list_marker(source: &str, cursor: usize, intro_start: usize) -> usize {
    if intro_start <= cursor {
        return intro_start;
    }

    let prefix = &source[cursor..intro_start];
    let line_offset = prefix
        .rfind('\n')
        .map_or(0, |index| index + 1);
    let candidate = &prefix[line_offset..];
    let trimmed = strip_quote_prefix(candidate).trim();
    if is_bare_list_marker(trimmed) {
        let leading = candidate.len()
            - candidate
                .trim_start()
                .len();
        cursor + line_offset + leading
    } else {
        intro_start
    }
}

/// True when every non-empty line holds only blockquote markers, thematic breaks,
/// or bare list markers left behind by splitting a container around child blocks.
/// Uses ASCII space/tab trimming so Unicode whitespace (like NBSP before `---`) preserves
/// real CommonMark paragraphs.
fn is_structural_only_gap(text: &str) -> bool {
    for line in text.lines() {
        let content = strip_quote_prefix(line).trim_matches([' ', '\t']);
        if content.is_empty() || is_thematic_break(content) || is_bare_list_marker(content) {
            continue;
        }
        return false;
    }

    true
}

/// Strip leading ASCII spaces/tabs and repeated `>` blockquote markers from a line,
/// leaving Unicode whitespace (such as NBSP) intact to match CommonMark rules.
fn strip_quote_prefix(mut line: &str) -> &str {
    loop {
        let trimmed = line.trim_start_matches([' ', '\t']);
        if let Some(rest) = trimmed.strip_prefix('>') {
            line = rest;
        } else {
            return trimmed;
        }
    }
}

/// Match a CommonMark thematic break (3+ identical `-`, `*`, or `_` chars separated only
/// by ASCII spaces or tabs, never Unicode whitespace like NBSP).
fn is_thematic_break(text: &str) -> bool {
    let mut marker = None;
    let mut count = 0usize;
    for ch in text.chars() {
        if matches!(ch, ' ' | '\t') {
            continue;
        }
        if !matches!(ch, '-' | '*' | '_') {
            return false;
        }
        match marker {
            None => marker = Some(ch),
            Some(expected) if expected != ch => return false,
            Some(_) => {}
        }
        count += 1;
    }

    count >= 3
}

/// Match a standalone Markdown bullet (`*`, `-`, `+`) or ordered marker (`1.`, `2)`).
fn is_bare_list_marker(text: &str) -> bool {
    if matches!(text, "*" | "-" | "+") {
        return true;
    }

    let Some(digits) = text
        .strip_suffix('.')
        .or_else(|| text.strip_suffix(')'))
    else {
        return false;
    };
    !digits.is_empty()
        && digits.len() <= 9
        && digits
            .bytes()
            .all(|byte| byte.is_ascii_digit())
}

/// True when a code chunk contains only a closing fence line and optional closing braces
/// or semicolons (`}`, `);`, `};`), so it should borrow real code context when possible.
fn is_closing_fence_tail(text: &str) -> bool {
    let mut saw_fence = false;
    for line in text.lines() {
        let content = strip_quote_prefix(line).trim();
        if content.is_empty() {
            continue;
        }
        if is_closing_fence_line(content) {
            saw_fence = true;
            continue;
        }
        if matches!(content, "}" | ");" | "};") {
            continue;
        }
        return false;
    }

    saw_fence
}

/// True when `line` starts a fenced code block opener (3+ backticks or tildes,
/// optionally inside a blockquote, and optionally followed by an info string).
fn is_opening_fence_line(line: &str) -> bool {
    let content = strip_quote_prefix(line).trim_end();
    let Some(first) = content
        .chars()
        .next()
    else {
        return false;
    };
    if !matches!(first, '`' | '~') {
        return false;
    }
    let fence_len = content
        .bytes()
        .take_while(|&byte| byte == first as u8)
        .count();
    fence_len >= 3
}

/// True when every non-whitespace byte in `range` lies inside the sorted, merged `spans`.
fn is_covered_by_spans(source: &str, range: &Range<usize>, spans: &[Range<usize>]) -> bool {
    let slice = &source[range.clone()];
    let mut span_index = spans.partition_point(|span| span.end <= range.start);

    for (rel_offset, ch) in slice.char_indices() {
        if ch.is_whitespace() {
            continue;
        }
        let abs_offset = range.start + rel_offset;
        while span_index < spans.len() && spans[span_index].end <= abs_offset {
            span_index += 1;
        }
        let Some(span) = spans.get(span_index) else {
            return false;
        };
        if abs_offset < span.start {
            return false;
        }
    }

    true
}

/// Match a line consisting solely of three or more backticks or tildes.
fn is_closing_fence_line(text: &str) -> bool {
    let Some(first) = text
        .chars()
        .next()
    else {
        return false;
    };
    matches!(first, '`' | '~')
        && text.len() >= 3
        && text
            .chars()
            .all(|ch| ch == first)
}

/// True when the period at `punctuation_index` closes an ordered list marker (`1.`,
/// including inside blockquotes or nested bullets like `- 1. `), not a prose sentence.
fn is_ordered_list_prefix(source: &str, range_start: usize, punctuation_index: usize) -> bool {
    let slice = &source[range_start..punctuation_index];
    let line_start = slice
        .rfind('\n')
        .map_or(0, |index| index + 1);
    let mut prefix = &slice[line_start..];
    loop {
        prefix = strip_quote_prefix(prefix);
        if let Some(rest) = prefix
            .strip_prefix("- ")
            .or_else(|| prefix.strip_prefix("* "))
            .or_else(|| prefix.strip_prefix("+ "))
        {
            prefix = rest;
        } else {
            break;
        }
    }
    !prefix.is_empty()
        && prefix.len() <= 9
        && prefix
            .bytes()
            .all(|byte| byte.is_ascii_digit())
}

/// Split prose into sentence/paragraph byte ranges on blank lines and sentence-ending
/// punctuation followed by whitespace (or EOF), ignoring ordered list markers like `1. `.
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
            if is_boundary && !(ch == '.' && is_ordered_list_prefix(source, range.start, abs_index))
            {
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

/// Split a code block into trimmed non-empty line ranges; blank lines between retained
/// lines stay intact because emitted chunks slice `first_line.start..last_line.end`.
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

/// Hash `parts` with an 8-byte little-endian length prefix before each slice so
/// moving bytes between fields always changes the BLAKE3 digest.
pub(super) fn hash_length_delimited(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for part in parts {
        hasher.update(&(part.len() as u64).to_le_bytes());
        hasher.update(part);
    }

    *hasher
        .finalize()
        .as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DEFAULT_TOKENIZER_PATH, DocumentFormat, parse_document};

    #[test]
    fn overlap_extends_prose_chunks_within_budget_and_preserves_zero_hash() {
        let base = Chunker::from_file(Path::new(DEFAULT_TOKENIZER_PATH), 64).unwrap();
        let zero = Chunker::from_file(Path::new(DEFAULT_TOKENIZER_PATH), 64)
            .unwrap()
            .with_overlap_tokens(0)
            .unwrap();
        assert_eq!(base.config_hash(), zero.config_hash());
        let kw_false_once = Chunker::from_file(Path::new(DEFAULT_TOKENIZER_PATH), 64)
            .unwrap()
            .with_keyword_context(false);
        let kw_false_twice = Chunker::from_file(Path::new(DEFAULT_TOKENIZER_PATH), 64)
            .unwrap()
            .with_keyword_context(false)
            .with_keyword_context(false);
        let kw_toggled_back = Chunker::from_file(Path::new(DEFAULT_TOKENIZER_PATH), 64)
            .unwrap()
            .with_keyword_context(false)
            .with_keyword_context(true);
        assert_eq!(kw_false_once.config_hash(), kw_false_twice.config_hash());
        assert_eq!(base.config_hash(), kw_toggled_back.config_hash());
        let order_a = Chunker::from_file(Path::new(DEFAULT_TOKENIZER_PATH), 64)
            .unwrap()
            .with_overlap_tokens(12)
            .unwrap()
            .with_keyword_context(false);
        let order_b = Chunker::from_file(Path::new(DEFAULT_TOKENIZER_PATH), 64)
            .unwrap()
            .with_keyword_context(false)
            .with_overlap_tokens(12)
            .unwrap();
        assert_eq!(order_a.config_hash(), order_b.config_hash());
        assert!(matches!(
            Chunker::from_file(Path::new(DEFAULT_TOKENIZER_PATH), 64)
                .unwrap()
                .with_overlap_tokens(33),
            Err(ChunkError::InvalidOverlap { .. })
        ));

        let overlapped = Chunker::from_file(Path::new(DEFAULT_TOKENIZER_PATH), 64)
            .unwrap()
            .with_overlap_tokens(12)
            .unwrap();
        assert_ne!(base.config_hash(), overlapped.config_hash());

        let paragraph = "Rust ownership keeps memory safe without a garbage collector. ".repeat(4);
        let source = format!("# Ownership\n\n{paragraph}\n\n{paragraph}\n");
        let parsed = parse_document(&source, "ownership.md", DocumentFormat::Markdown);
        let plain = base
            .chunk_document(&source, &parsed)
            .unwrap();
        let with_overlap = overlapped
            .chunk_document(&source, &parsed)
            .unwrap();

        assert!(plain.len() >= 2);
        assert_eq!(plain.len(), with_overlap.len());
        assert!(
            with_overlap[1]
                .range
                .start
                < plain[0]
                    .range
                    .end
        );
        assert!(
            with_overlap[1]
                .range
                .start
                > plain[0]
                    .range
                    .start
        );
        assert!(
            with_overlap[1]
                .range
                .end
                == plain[1]
                    .range
                    .end
        );
        assert!(
            with_overlap
                .iter()
                .all(|chunk| chunk.token_count <= 64)
        );
    }
}
