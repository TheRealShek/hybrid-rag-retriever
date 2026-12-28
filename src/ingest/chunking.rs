use std::borrow::Cow;
use std::collections::HashMap;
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
const CHUNKER_VERSION: u32 = 5;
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
    /// True when `range` overlaps parser-confirmed HTML scaffolding that was excluded
    /// from `token_count` and input hashes (always `false` for plain text).
    pub(crate) has_scaffolding: bool,
    pub(crate) questions: Option<[String; 3]>,
}

impl Chunk {
    /// Assemble the canonical index text corresponding to this chunk for the same
    /// original document passed to [`Chunker::chunk_document`], omitting parser-confirmed
    /// HTML scaffolding spans only when this chunk contained them so the result matches
    /// `token_count` and input hashes while keeping plain-text literals intact.
    ///
    /// # Panics
    ///
    /// Panics if `self.range` is out of bounds or not on UTF-8 character boundaries in `source`.
    pub fn index_text(&self, source: &str) -> String {
        let raw = &source[self
            .range
            .clone()];
        let body = if self.has_scaffolding {
            let parsed = super::parsing::parse_document(
                source,
                "",
                super::parsing::DocumentFormat::Markdown,
            );
            strip_scaffolding(source, &self.range, &parsed.html_scaffolding_spans)
        } else {
            Cow::Borrowed(raw)
        };
        assemble_index_text(
            &self.context_prefix,
            self.code_language
                .as_deref(),
            &body,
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
        let scaffolding_spans = &document.html_scaffolding_spans;
        let sections = collect_sections(source, document, scaffolding_spans);
        let mut prefix_cache: HashMap<Vec<Arc<str>>, String> = HashMap::new();
        let mut drafts: Vec<ChunkDraft> = Vec::new();

        // Keep full `heading_context` on chunk 1 (even when local heading bytes are
        // included in the body) so chunk 1 is never starved behind chunks 2+ in BM25 v3's
        // boosted `heading_context` field.
        for section in sections {
            let full_prefix = cached_context_prefix(
                self,
                &mut prefix_cache,
                &document.title,
                &section.heading_path,
            )?;
            let dedup_prefix = section
                .local_heading
                .as_ref()
                .map(|_| full_prefix.clone());
            self.plan_section(
                source,
                &section,
                &document.blocks,
                scaffolding_spans,
                &full_prefix,
                dedup_prefix.as_deref(),
                &mut drafts,
            )?;
        }

        // Drop finished drafts whose non-whitespace bytes are entirely parser-confirmed
        // HTML scaffolding.
        if !scaffolding_spans.is_empty() {
            drafts.retain(|draft| !is_covered_by_spans(source, &draft.range, scaffolding_spans));
        }

        // Always verify final assembled inputs in one encode_batch pass and repair any
        // non-additive boundary-merge overflow over max_tokens.
        let mut chunks = self.finalize_drafts_batch(source, drafts, scaffolding_spans)?;

        if self.overlap_tokens > 0 {
            let code_ranges: Vec<Range<usize>> = document
                .blocks
                .iter()
                .filter(|block| matches!(block.kind, BlockKind::Code { .. }))
                .map(|block| {
                    block
                        .range
                        .clone()
                })
                .collect();
            self.apply_overlap(source, &mut chunks, &code_ranges, scaffolding_spans)?;
        }

        Ok(chunks)
    }

    /// Extend consecutive prose chunks backward into the previous chunk's tail when both
    /// stay inside the same section and the expanded slice still fits within `max_tokens`.
    fn apply_overlap(
        &self,
        source: &str,
        chunks: &mut [Chunk],
        code_ranges: &[Range<usize>],
        scaffolding_spans: &[Range<usize>],
    ) -> Result<(), ChunkError> {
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
        let overlaps_code = |range: &Range<usize>| {
            code_ranges
                .iter()
                .any(|code| code.start < range.end && range.start < code.end)
        };
        for index in 1..chunks.len() {
            let prev = &originals[index - 1];
            let prev_is_code = chunks[index - 1]
                .code_language
                .is_some()
                || overlaps_code(prev)
                || contains_code_fence(&source[prev.clone()]);
            let same_heading = chunks[index - 1].heading_path == chunks[index].heading_path;
            let curr = &mut chunks[index];
            let curr_is_code = curr
                .code_language
                .is_some()
                || overlaps_code(&curr.range)
                || contains_code_fence(
                    &source[curr
                        .range
                        .clone()],
                );
            if prev_is_code || curr_is_code || !same_heading {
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
                scaffolding_spans,
            )?
            else {
                continue;
            };
            let range = trim_scaffolding_edges(
                source,
                tail_start
                    ..curr
                        .range
                        .end,
                scaffolding_spans,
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
            let stripped = strip_scaffolding(source, &range, scaffolding_spans);
            let index_text = assemble_index_text(&curr.context_prefix, None, &stripped);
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
                stripped.as_ref()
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
        scaffolding_spans: &[Range<usize>],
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
            let trimmed = trim_scaffolding_edges(source, abs_start..curr_end, scaffolding_spans);
            if trimmed.start <= prev.start || trimmed.start >= prev.end {
                continue;
            }
            let stripped = strip_scaffolding(source, &trimmed, scaffolding_spans);
            if self.fits(context_prefix, None, &stripped)? {
                return Ok(Some(trimmed.start));
            }
        }
        Ok(None)
    }

    /// Plan one section's chunks: tokenize units once, bundle fitting code blocks with
    /// their intro paragraph (and optional short outro), pack surrounding prose around
    /// those bundles, and include the literal local heading bytes inside chunk 1 when
    /// possible (with deduplicated `context_prefix`).
    #[allow(clippy::too_many_arguments)]
    fn plan_section(
        &self,
        source: &str,
        section: &SectionPlan,
        all_blocks: &[DocumentBlock],
        scaffolding_spans: &[Range<usize>],
        full_prefix: &str,
        dedup_prefix: Option<&str>,
        drafts: &mut Vec<ChunkDraft>,
    ) -> Result<(), ChunkError> {
        if section
            .items
            .is_empty()
        {
            return Ok(());
        }

        // Flatten oversized containers that contain nested code blocks so code+intro+outro
        // bundling works identically inside lists and blockquotes.
        let mut units = Vec::with_capacity(
            section
                .items
                .len(),
        );
        let overhead_tokens = self.prefix_overhead_tokens(full_prefix, None)?;
        let usable_budget = self
            .max_tokens
            .saturating_sub(overhead_tokens);

        for item in &section.items {
            let item_stripped = strip_scaffolding(source, &item.range, scaffolding_spans);
            let item_tokens = self.count_tokens(&item_stripped, false)?;
            if let SectionItemKind::Container { block_index } = item.kind
                && item_tokens > usable_budget
            {
                let container_block = &all_blocks[block_index];
                let nested_codes = collect_nested_codes(
                    &all_blocks[block_index + 1..],
                    container_block
                        .range
                        .end,
                );
                if !nested_codes.is_empty() {
                    let expanded = expand_container_units(
                        source,
                        item.range
                            .clone(),
                        &all_blocks[block_index + 1..],
                        &nested_codes,
                        scaffolding_spans,
                    );
                    units.extend(expanded);
                    continue;
                }
            }
            units.push(PlannedUnit {
                range: item
                    .range
                    .clone(),
                kind: match &item.kind {
                    SectionItemKind::Paragraph => UnitKind::Paragraph,
                    SectionItemKind::Code { language } => UnitKind::Code {
                        language: language.clone(),
                    },
                    SectionItemKind::Container { .. } => UnitKind::Prose,
                },
                est_tokens: item_tokens,
            });
        }

        // Tokenize any units expanded from oversized containers in a single batch.
        let missing_indices: Vec<usize> = units
            .iter()
            .enumerate()
            .filter_map(|(index, unit)| (unit.est_tokens == usize::MAX).then_some(index))
            .collect();
        if !missing_indices.is_empty() {
            let batch_inputs: Vec<String> = missing_indices
                .iter()
                .map(|&index| {
                    strip_scaffolding(source, &units[index].range, scaffolding_spans).into_owned()
                })
                .collect();
            let encodings = encode_batch_serial(&self.tokenizer, &batch_inputs, false)?;
            for (unit_index, encoding) in missing_indices
                .into_iter()
                .zip(encodings)
            {
                units[unit_index].est_tokens = encoding.len();
            }
        }

        // Mark reserved bundles around fitting code blocks:
        //   (intro paragraph if present) + code block + (short outro if not next code's intro).
        let section_start_draft = drafts.len();
        let bundles = plan_code_bundles(source, &units, usable_budget, scaffolding_spans);
        let mut cursor = 0usize;
        let mut pending: Option<Range<usize>> = None;

        while cursor < units.len() {
            if let Some(bundle) = bundles
                .iter()
                .find(|bundle| bundle.start == cursor)
            {
                let bundle_range = trim_scaffolding_edges(
                    source,
                    units[bundle.start]
                        .range
                        .start
                        ..units[bundle.end - 1]
                            .range
                            .end,
                    scaffolding_spans,
                );
                let bundle_tokens =
                    self.range_body_tokens(source, &bundle_range, scaffolding_spans)?;
                let is_first = drafts.len() == section_start_draft && pending.is_none();

                if let Some(active) = pending.take() {
                    let combined = trim_scaffolding_edges(
                        source,
                        active.start..bundle_range.end,
                        scaffolding_spans,
                    );
                    let active_is_first = drafts.len() == section_start_draft;
                    if active_is_first
                        && let Some(draft) = self.try_attach_heading_draft(
                            source,
                            section,
                            &combined,
                            &section.heading_path,
                            dedup_prefix,
                            scaffolding_spans,
                        )?
                    {
                        drafts.push(draft);
                        cursor = bundle.end;
                        continue;
                    }
                    if self.range_fits(source, full_prefix, None, &combined, scaffolding_spans)? {
                        drafts.push(ChunkDraft {
                            range: combined,
                            heading_path: section
                                .heading_path
                                .clone(),
                            context_prefix: full_prefix.to_owned(),
                            code_language: None,
                            local_heading_range: None,
                            dedup_prefix: None,
                            full_prefix: full_prefix.to_owned(),
                        });
                        cursor = bundle.end;
                        continue;
                    }
                    self.emit_prose_or_heading_draft(
                        source,
                        section,
                        active,
                        full_prefix,
                        dedup_prefix,
                        active_is_first,
                        scaffolding_spans,
                        drafts,
                    )?;
                }

                let now_first = drafts.len() == section_start_draft;
                if bundle_tokens <= usable_budget {
                    if now_first
                        && let Some(draft) = self.try_attach_heading_draft(
                            source,
                            section,
                            &bundle_range,
                            &section.heading_path,
                            dedup_prefix,
                            scaffolding_spans,
                        )?
                    {
                        drafts.push(draft);
                        cursor = bundle.end;
                        continue;
                    }
                    if self.range_fits(
                        source,
                        full_prefix,
                        None,
                        &bundle_range,
                        scaffolding_spans,
                    )? {
                        drafts.push(ChunkDraft {
                            range: bundle_range,
                            heading_path: section
                                .heading_path
                                .clone(),
                            context_prefix: full_prefix.to_owned(),
                            code_language: None,
                            local_heading_range: None,
                            dedup_prefix: None,
                            full_prefix: full_prefix.to_owned(),
                        });
                        cursor = bundle.end;
                        continue;
                    }
                }

                // Fallback: emit units inside the bundle individually so oversized code or
                // non-additive boundary merges still split cleanly.
                let _ = is_first;
                for unit in &units[bundle.start..bundle.end] {
                    self.emit_single_unit(
                        source,
                        section,
                        unit,
                        full_prefix,
                        dedup_prefix,
                        drafts.len() == section_start_draft,
                        scaffolding_spans,
                        drafts,
                    )?;
                }
                cursor = bundle.end;
                continue;
            }

            let unit = &units[cursor];
            if let UnitKind::Code { language } = &unit.kind {
                if let Some(active) = pending.take() {
                    let active_is_first = drafts.len() == section_start_draft;
                    self.emit_prose_or_heading_draft(
                        source,
                        section,
                        active,
                        full_prefix,
                        dedup_prefix,
                        active_is_first,
                        scaffolding_spans,
                        drafts,
                    )?;
                }
                let is_first = drafts.len() == section_start_draft;
                self.push_code_drafts(
                    source,
                    unit.range
                        .clone(),
                    &section.heading_path,
                    full_prefix,
                    dedup_prefix.filter(|_| is_first),
                    section
                        .local_heading
                        .as_ref()
                        .filter(|_| is_first)
                        .map(|heading| {
                            heading
                                .range
                                .clone()
                        }),
                    language.as_deref(),
                    scaffolding_spans,
                    drafts,
                )?;
                cursor += 1;
                continue;
            }

            // Prose unit: accumulate into pending if it shares the section and fits.
            if let Some(active) = pending.take() {
                let combined = trim_scaffolding_edges(
                    source,
                    active.start
                        ..unit
                            .range
                            .end,
                    scaffolding_spans,
                );
                let active_is_first = drafts.len() == section_start_draft;
                let fits_with_heading = active_is_first
                    && dedup_prefix.is_some()
                    && section
                        .local_heading
                        .as_ref()
                        .is_some_and(|heading| {
                            let with_heading = trim_scaffolding_edges(
                                source,
                                heading
                                    .range
                                    .start..combined.end,
                                scaffolding_spans,
                            );
                            self.range_fits(
                                source,
                                dedup_prefix.unwrap_or(full_prefix),
                                None,
                                &with_heading,
                                scaffolding_spans,
                            )
                            .unwrap_or(false)
                        });
                let fits_plain =
                    self.range_fits(source, full_prefix, None, &combined, scaffolding_spans)?;
                if fits_with_heading || fits_plain {
                    pending = Some(combined);
                    cursor += 1;
                    continue;
                }
                self.emit_prose_or_heading_draft(
                    source,
                    section,
                    active,
                    full_prefix,
                    dedup_prefix,
                    active_is_first,
                    scaffolding_spans,
                    drafts,
                )?;
            }

            let is_first = drafts.len() == section_start_draft;
            let fits_alone =
                self.range_fits(source, full_prefix, None, &unit.range, scaffolding_spans)?;
            if fits_alone {
                pending = Some(
                    unit.range
                        .clone(),
                );
            } else {
                let first_heading = section
                    .local_heading
                    .as_ref()
                    .filter(|_| is_first)
                    .map(|heading| {
                        heading
                            .range
                            .clone()
                    });
                self.push_balanced_prose_drafts(
                    source,
                    unit.range
                        .clone(),
                    &section.heading_path,
                    full_prefix,
                    dedup_prefix.filter(|_| is_first),
                    first_heading,
                    scaffolding_spans,
                    drafts,
                )?;
            }
            cursor += 1;
        }

        if let Some(active) = pending.take() {
            let active_is_first = drafts.len() == section_start_draft;
            self.emit_prose_or_heading_draft(
                source,
                section,
                active,
                full_prefix,
                dedup_prefix,
                active_is_first,
                scaffolding_spans,
                drafts,
            )?;
        }

        // Safety net: if a pre-heading `r[...]` rule marker was carried into this section
        // and chunk 1 did not fit with the heading+marker prefix, emit the marker as its
        // own draft so no rule ID is ever silently dropped.
        if let Some(rule_range) = &section.carried_rule_range
            && drafts
                .get(section_start_draft)
                .is_none_or(|first| {
                    first
                        .range
                        .start
                        > rule_range.start
                })
        {
            drafts.insert(
                section_start_draft,
                ChunkDraft {
                    range: rule_range.clone(),
                    heading_path: section
                        .heading_path
                        .clone(),
                    context_prefix: full_prefix.to_owned(),
                    code_language: None,
                    local_heading_range: None,
                    dedup_prefix: None,
                    full_prefix: full_prefix.to_owned(),
                },
            );
        }

        // Merge tiny trailing/orphan prose drafts (< 36 body tokens, e.g. "Perfect!" or a
        // 1-line remark right after a code block) into the preceding draft of the same
        // section when the combined slice still fits within `max_tokens`. Never swallow
        // a separate code block or intro+code bundle.
        const TINY_ORPHAN_TOKENS: usize = 36;
        let mut index = section_start_draft + 1;
        while index < drafts.len() {
            let is_code_draft = drafts[index]
                .code_language
                .is_some()
                || source[drafts[index]
                    .range
                    .clone()]
                .contains("```")
                || source[drafts[index]
                    .range
                    .clone()]
                .contains("~~~");
            if !is_code_draft {
                let tail_tokens =
                    self.range_body_tokens(source, &drafts[index].range, scaffolding_spans)?;
                if tail_tokens < TINY_ORPHAN_TOKENS {
                    let prev_end = drafts[index - 1]
                        .range
                        .end;
                    let curr_start = drafts[index]
                        .range
                        .start;
                    let combined = trim_scaffolding_edges(
                        source,
                        drafts[index - 1]
                            .range
                            .start
                            ..drafts[index]
                                .range
                                .end,
                        scaffolding_spans,
                    );
                    let prev_label = drafts[index - 1]
                        .code_language
                        .as_deref();
                    if prev_end <= curr_start
                        && self.range_fits(
                            source,
                            &drafts[index - 1].context_prefix,
                            prev_label,
                            &combined,
                            scaffolding_spans,
                        )?
                    {
                        drafts[index - 1].range = combined;
                        drafts.remove(index);
                        continue;
                    }
                }
            }
            index += 1;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_attach_heading_draft(
        &self,
        source: &str,
        section: &SectionPlan,
        body_range: &Range<usize>,
        heading_path: &[Arc<str>],
        dedup_prefix: Option<&str>,
        scaffolding_spans: &[Range<usize>],
    ) -> Result<Option<ChunkDraft>, ChunkError> {
        let (Some(heading), Some(dedup)) = (&section.local_heading, dedup_prefix) else {
            return Ok(None);
        };
        let with_heading = trim_scaffolding_edges(
            source,
            heading
                .range
                .start..body_range.end,
            scaffolding_spans,
        );
        if self.range_fits(source, dedup, None, &with_heading, scaffolding_spans)? {
            return Ok(Some(ChunkDraft {
                range: with_heading,
                heading_path: heading_path.to_vec(),
                context_prefix: dedup.to_owned(),
                code_language: None,
                local_heading_range: Some(
                    heading
                        .range
                        .clone(),
                ),
                dedup_prefix: Some(dedup.to_owned()),
                full_prefix: self.build_context_prefix(&section.title, heading_path)?,
            }));
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_prose_or_heading_draft(
        &self,
        source: &str,
        section: &SectionPlan,
        range: Range<usize>,
        full_prefix: &str,
        dedup_prefix: Option<&str>,
        is_first: bool,
        scaffolding_spans: &[Range<usize>],
        drafts: &mut Vec<ChunkDraft>,
    ) -> Result<(), ChunkError> {
        if is_first
            && let Some(draft) = self.try_attach_heading_draft(
                source,
                section,
                &range,
                &section.heading_path,
                dedup_prefix,
                scaffolding_spans,
            )?
        {
            drafts.push(draft);
            return Ok(());
        }
        drafts.push(ChunkDraft {
            range,
            heading_path: section
                .heading_path
                .clone(),
            context_prefix: full_prefix.to_owned(),
            code_language: None,
            local_heading_range: None,
            dedup_prefix: None,
            full_prefix: full_prefix.to_owned(),
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_single_unit(
        &self,
        source: &str,
        section: &SectionPlan,
        unit: &PlannedUnit,
        full_prefix: &str,
        dedup_prefix: Option<&str>,
        is_first: bool,
        scaffolding_spans: &[Range<usize>],
        drafts: &mut Vec<ChunkDraft>,
    ) -> Result<(), ChunkError> {
        match &unit.kind {
            UnitKind::Code { language } => self.push_code_drafts(
                source,
                unit.range
                    .clone(),
                &section.heading_path,
                full_prefix,
                dedup_prefix.filter(|_| is_first),
                section
                    .local_heading
                    .as_ref()
                    .filter(|_| is_first)
                    .map(|heading| {
                        heading
                            .range
                            .clone()
                    }),
                language.as_deref(),
                scaffolding_spans,
                drafts,
            ),
            UnitKind::Paragraph | UnitKind::Prose => {
                if self.range_fits(source, full_prefix, None, &unit.range, scaffolding_spans)? {
                    self.emit_prose_or_heading_draft(
                        source,
                        section,
                        unit.range
                            .clone(),
                        full_prefix,
                        dedup_prefix,
                        is_first,
                        scaffolding_spans,
                        drafts,
                    )
                } else {
                    self.push_balanced_prose_drafts(
                        source,
                        unit.range
                            .clone(),
                        &section.heading_path,
                        full_prefix,
                        dedup_prefix.filter(|_| is_first),
                        section
                            .local_heading
                            .as_ref()
                            .filter(|_| is_first)
                            .map(|heading| {
                                heading
                                    .range
                                    .clone()
                            }),
                        scaffolding_spans,
                        drafts,
                    )
                }
            }
        }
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

    /// Overhead tokens contributed by `context_prefix`, optional `code_language` label,
    /// and model special tokens.
    fn prefix_overhead_tokens(
        &self,
        context_prefix: &str,
        code_language: Option<&str>,
    ) -> Result<usize, ChunkError> {
        let prefix_text = assemble_index_text(context_prefix, code_language, "");
        self.count_tokens(&prefix_text, true)
    }

    fn range_body_tokens(
        &self,
        source: &str,
        range: &Range<usize>,
        scaffolding_spans: &[Range<usize>],
    ) -> Result<usize, ChunkError> {
        let stripped = strip_scaffolding(source, range, scaffolding_spans);
        self.count_tokens(&stripped, false)
    }

    fn range_fits(
        &self,
        source: &str,
        context_prefix: &str,
        code_language: Option<&str>,
        range: &Range<usize>,
        scaffolding_spans: &[Range<usize>],
    ) -> Result<bool, ChunkError> {
        let stripped = strip_scaffolding(source, range, scaffolding_spans);
        self.fits(context_prefix, code_language, &stripped)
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

    /// Split an oversized prose block into balanced sentence-aligned drafts using
    /// `ceil(tokens / usable_budget)` target fragments (e.g. 530 tokens -> ~265 + 265),
    /// falling back to UTF-8-safe token splits only for single oversized sentences.
    #[allow(clippy::too_many_arguments)]
    fn push_balanced_prose_drafts(
        &self,
        source: &str,
        range: Range<usize>,
        heading_path: &[Arc<str>],
        full_prefix: &str,
        dedup_prefix: Option<&str>,
        local_heading: Option<Range<usize>>,
        scaffolding_spans: &[Range<usize>],
        drafts: &mut Vec<ChunkDraft>,
    ) -> Result<(), ChunkError> {
        let sentences = sentence_ranges(source, range);
        if sentences.is_empty() {
            return Ok(());
        }

        // Tokenize all sentences in one batch for balanced target calculation.
        let batch_inputs: Vec<String> = sentences
            .iter()
            .map(|sentence| strip_scaffolding(source, sentence, scaffolding_spans).into_owned())
            .collect();
        let encodings = encode_batch_serial(&self.tokenizer, &batch_inputs, false)?;
        let sentence_tokens: Vec<usize> = encodings
            .iter()
            .map(tokenizers::Encoding::len)
            .collect();

        let overhead = self.prefix_overhead_tokens(full_prefix, None)?;
        let usable_budget = self
            .max_tokens
            .saturating_sub(overhead)
            .max(1);
        let total_tokens: usize = sentence_tokens
            .iter()
            .sum();
        let target_fragments = total_tokens
            .div_ceil(usable_budget)
            .max(1);
        let target_tokens = total_tokens
            .div_ceil(target_fragments)
            .max(1);
        let tolerance = (target_tokens / 5).max(16);

        let mut current: Option<Range<usize>> = None;
        let mut current_tokens = 0usize;
        let mut emitted_first = false;

        for (index, sentence) in sentences
            .into_iter()
            .enumerate()
        {
            let tokens = sentence_tokens[index];
            let active_prefix = if !emitted_first {
                dedup_prefix.unwrap_or(full_prefix)
            } else {
                full_prefix
            };

            if let Some(active) = current.take() {
                let combined =
                    trim_scaffolding_edges(source, active.start..sentence.end, scaffolding_spans);
                let combined_tokens = current_tokens + tokens;
                let fits_hard =
                    self.range_fits(source, full_prefix, None, &combined, scaffolding_spans)?;
                let should_split_for_balance = target_fragments > 1
                    && current_tokens >= target_tokens.saturating_sub(tolerance)
                    && combined_tokens > target_tokens + tolerance
                    && index + 1 < sentence_tokens.len() + 1;

                if fits_hard && !should_split_for_balance {
                    current = Some(combined);
                    current_tokens = combined_tokens;
                    continue;
                }

                // Prefer closing the current fragment closer to the balanced target.
                if fits_hard && target_fragments > 1 {
                    let stop_error = target_tokens.abs_diff(current_tokens);
                    let grow_error = combined_tokens.abs_diff(target_tokens);
                    if current_tokens < target_tokens && grow_error <= stop_error {
                        current = Some(combined);
                        current_tokens = combined_tokens;
                        continue;
                    }
                }

                let is_first = !emitted_first;
                drafts.push(self.make_prose_or_heading_draft(
                    source,
                    active,
                    heading_path,
                    full_prefix,
                    if is_first { dedup_prefix } else { None },
                    if is_first {
                        local_heading.as_ref()
                    } else {
                        None
                    },
                    scaffolding_spans,
                )?);
                emitted_first = true;
            }

            if self.range_fits(source, full_prefix, None, &sentence, scaffolding_spans)? {
                current = Some(sentence);
                current_tokens = tokens;
            } else {
                let pieces = self.split_by_tokens(
                    source,
                    sentence,
                    active_prefix,
                    None,
                    None,
                    scaffolding_spans,
                )?;
                for piece in pieces {
                    let is_first = !emitted_first;
                    drafts.push(self.make_prose_or_heading_draft(
                        source,
                        piece,
                        heading_path,
                        full_prefix,
                        if is_first { dedup_prefix } else { None },
                        if is_first {
                            local_heading.as_ref()
                        } else {
                            None
                        },
                        scaffolding_spans,
                    )?);
                    emitted_first = true;
                }
                current_tokens = 0;
            }
        }

        if let Some(active) = current {
            let is_first = !emitted_first;
            drafts.push(self.make_prose_or_heading_draft(
                source,
                active,
                heading_path,
                full_prefix,
                if is_first { dedup_prefix } else { None },
                if is_first {
                    local_heading.as_ref()
                } else {
                    None
                },
                scaffolding_spans,
            )?);
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn make_prose_or_heading_draft(
        &self,
        source: &str,
        range: Range<usize>,
        heading_path: &[Arc<str>],
        full_prefix: &str,
        dedup_prefix: Option<&str>,
        local_heading: Option<&Range<usize>>,
        scaffolding_spans: &[Range<usize>],
    ) -> Result<ChunkDraft, ChunkError> {
        if let (Some(heading), Some(dedup)) = (local_heading, dedup_prefix) {
            let with_heading =
                trim_scaffolding_edges(source, heading.start..range.end, scaffolding_spans);
            if self.range_fits(source, dedup, None, &with_heading, scaffolding_spans)? {
                return Ok(ChunkDraft {
                    range: with_heading,
                    heading_path: heading_path.to_vec(),
                    context_prefix: dedup.to_owned(),
                    code_language: None,
                    local_heading_range: Some(heading.clone()),
                    dedup_prefix: Some(dedup.to_owned()),
                    full_prefix: full_prefix.to_owned(),
                });
            }
        }
        Ok(ChunkDraft {
            range,
            heading_path: heading_path.to_vec(),
            context_prefix: full_prefix.to_owned(),
            code_language: None,
            local_heading_range: None,
            dedup_prefix: None,
            full_prefix: full_prefix.to_owned(),
        })
    }

    /// Emit a code block whole when it fits; otherwise split with balanced targets
    /// preferring blank-line breaks, then line boundaries, then UTF-8-safe token offsets,
    /// rebalance any lonely closing-fence tail chunk, and label continuations.
    #[allow(clippy::too_many_arguments)]
    fn push_code_drafts(
        &self,
        source: &str,
        range: Range<usize>,
        heading_path: &[Arc<str>],
        full_prefix: &str,
        dedup_prefix: Option<&str>,
        local_heading: Option<Range<usize>>,
        code_language: Option<&str>,
        scaffolding_spans: &[Range<usize>],
        drafts: &mut Vec<ChunkDraft>,
    ) -> Result<(), ChunkError> {
        if let (Some(heading), Some(dedup)) = (&local_heading, dedup_prefix) {
            let with_heading =
                trim_scaffolding_edges(source, heading.start..range.end, scaffolding_spans);
            if self.range_fits(source, dedup, None, &with_heading, scaffolding_spans)? {
                drafts.push(ChunkDraft {
                    range: with_heading,
                    heading_path: heading_path.to_vec(),
                    context_prefix: dedup.to_owned(),
                    code_language: None,
                    local_heading_range: Some(heading.clone()),
                    dedup_prefix: Some(dedup.to_owned()),
                    full_prefix: full_prefix.to_owned(),
                });
                return Ok(());
            }
        }

        if self.range_fits(source, full_prefix, None, &range, scaffolding_spans)? {
            drafts.push(ChunkDraft {
                range,
                heading_path: heading_path.to_vec(),
                context_prefix: full_prefix.to_owned(),
                code_language: None,
                local_heading_range: None,
                dedup_prefix: None,
                full_prefix: full_prefix.to_owned(),
            });
            return Ok(());
        }

        let block_start = range.start;
        // Phase 1: balanced line packing preferring blank-line breaks near target tokens.
        let mut fragments =
            self.pack_code_lines(source, range, full_prefix, code_language, scaffolding_spans)?;

        // Phase 2: pull trailing code lines onto a closing-fence-only tail chunk so the
        // fence stays with code context instead of becoming an isolated chunk.
        self.rebalance_closing_fence(
            &mut fragments,
            source,
            block_start,
            full_prefix,
            code_language,
            scaffolding_spans,
        )?;

        // Phase 3: emit each fragment with its language label on continuations only.
        for (index, fragment) in fragments
            .into_iter()
            .enumerate()
        {
            let label = continuation_label(fragment.start, block_start, code_language);
            if index == 0
                && label.is_none()
                && let (Some(heading), Some(dedup)) = (&local_heading, dedup_prefix)
            {
                let with_heading =
                    trim_scaffolding_edges(source, heading.start..fragment.end, scaffolding_spans);
                if self.range_fits(source, dedup, None, &with_heading, scaffolding_spans)? {
                    drafts.push(ChunkDraft {
                        range: with_heading,
                        heading_path: heading_path.to_vec(),
                        context_prefix: dedup.to_owned(),
                        code_language: None,
                        local_heading_range: Some(heading.clone()),
                        dedup_prefix: Some(dedup.to_owned()),
                        full_prefix: full_prefix.to_owned(),
                    });
                    continue;
                }
            }
            drafts.push(ChunkDraft {
                range: fragment,
                heading_path: heading_path.to_vec(),
                context_prefix: full_prefix.to_owned(),
                code_language: label.map(str::to_owned),
                local_heading_range: None,
                dedup_prefix: None,
                full_prefix: full_prefix.to_owned(),
            });
        }

        Ok(())
    }

    /// Pack non-empty code lines into balanced token-bounded fragments, preferring
    /// blank-line breaks near the balanced target, then line boundaries, and finally
    /// UTF-8-safe token offsets for single oversized lines.
    fn pack_code_lines(
        &self,
        source: &str,
        range: Range<usize>,
        context_prefix: &str,
        code_language: Option<&str>,
        scaffolding_spans: &[Range<usize>],
    ) -> Result<Vec<Range<usize>>, ChunkError> {
        let block_start = range.start;
        let lines = line_ranges(source, range);
        if lines.is_empty() {
            return Ok(Vec::new());
        }

        let batch_inputs: Vec<String> = lines
            .iter()
            .map(|line| strip_scaffolding(source, line, scaffolding_spans).into_owned())
            .collect();
        let encodings = encode_batch_serial(&self.tokenizer, &batch_inputs, false)?;
        let line_tokens: Vec<usize> = encodings
            .iter()
            .map(tokenizers::Encoding::len)
            .collect();

        let overhead = self.prefix_overhead_tokens(context_prefix, code_language)?;
        let usable_budget = self
            .max_tokens
            .saturating_sub(overhead)
            .max(1);
        let total_tokens: usize = line_tokens
            .iter()
            .sum();
        let target_fragments = total_tokens
            .div_ceil(usable_budget)
            .max(1);
        let target_tokens = total_tokens
            .div_ceil(target_fragments)
            .max(1);
        let tolerance = (target_tokens / 4).max(16);

        let mut fragments: Vec<Range<usize>> = Vec::new();
        let mut current: Option<Range<usize>> = None;
        let mut current_tokens = 0usize;
        let mut line_index = 0;

        while line_index < lines.len() {
            let line = lines[line_index].clone();
            let this_line_tokens = line_tokens[line_index];
            let has_blank_line_before = current
                .as_ref()
                .is_some_and(|active| {
                    source[active.end..line.start].contains("\n\n")
                        || source[active.end..line.start]
                            .lines()
                            .skip(1)
                            .any(|gap_line| {
                                gap_line
                                    .trim()
                                    .is_empty()
                            })
                });

            if let Some(active) = current.take() {
                let combined =
                    trim_scaffolding_edges(source, active.start..line.end, scaffolding_spans);
                let label = continuation_label(combined.start, block_start, code_language);
                let fits_hard =
                    self.range_fits(source, context_prefix, label, &combined, scaffolding_spans)?;
                let combined_tokens = current_tokens + this_line_tokens;

                // Prefer splitting at a blank-line break near the balanced target.
                let break_at_blank = target_fragments > 1
                    && has_blank_line_before
                    && current_tokens >= target_tokens.saturating_sub(tolerance)
                    && combined_tokens > target_tokens;
                // Otherwise softly balance at a line boundary when moving past target+tolerance.
                let break_for_balance = target_fragments > 1
                    && current_tokens >= target_tokens
                    && combined_tokens > target_tokens + tolerance;

                if fits_hard && !break_at_blank && !break_for_balance {
                    current = Some(combined);
                    current_tokens = combined_tokens;
                    line_index += 1;
                    continue;
                }
                fragments.push(active);
                current_tokens = 0;
            }

            let line_label = continuation_label(line.start, block_start, code_language);
            let line_fits =
                self.range_fits(source, context_prefix, line_label, &line, scaffolding_spans)?;

            if line_index == 0
                && line_index + 1 < lines.len()
                && line_fits
                && is_opening_fence_line(&source[line.clone()])
            {
                let next_line = &lines[line_index + 1];
                let next_label = continuation_label(next_line.start, block_start, code_language);
                if !self.range_fits(
                    source,
                    context_prefix,
                    next_label,
                    next_line,
                    scaffolding_spans,
                )? {
                    let combined = trim_scaffolding_edges(
                        source,
                        line.start..next_line.end,
                        scaffolding_spans,
                    );
                    let pieces = self.split_by_tokens(
                        source,
                        combined,
                        context_prefix,
                        code_language,
                        Some(block_start),
                        scaffolding_spans,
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
                current_tokens = this_line_tokens;
            } else {
                let pieces = self.split_by_tokens(
                    source,
                    line,
                    context_prefix,
                    code_language,
                    Some(block_start),
                    scaffolding_spans,
                )?;
                fragments.extend(pieces);
                current_tokens = 0;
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
        scaffolding_spans: &[Range<usize>],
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
                let merged = trim_scaffolding_edges(
                    source,
                    fragments[prev_index].start..fragments[last_index].end,
                    scaffolding_spans,
                );
                let label = continuation_label(merged.start, block_start, code_language);
                if !self.range_fits(source, context_prefix, label, &merged, scaffolding_spans)? {
                    break;
                }
                fragments[prev_index] = merged;
                fragments.pop();
                continue;
            }

            let moved = &prev_lines[prev_lines.len() - 1];
            let candidate_last = trim_scaffolding_edges(
                source,
                moved.start..fragments[last_index].end,
                scaffolding_spans,
            );
            let label = continuation_label(candidate_last.start, block_start, code_language);
            if !self.range_fits(
                source,
                context_prefix,
                label,
                &candidate_last,
                scaffolding_spans,
            )? {
                break;
            }

            let candidate_prev = trim_scaffolding_edges(
                source,
                fragments[prev_index].start..prev_lines[prev_lines.len() - 2].end,
                scaffolding_spans,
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
        scaffolding_spans: &[Range<usize>],
    ) -> Result<Vec<Range<usize>>, ChunkError> {
        let candidate_ends = self.collect_split_ends(source, &range)?;
        let mut pieces = Vec::new();
        let mut start = range.start;
        let mut cursor = 0;

        while start < range.end {
            let remaining = trim_scaffolding_edges(source, start..range.end, scaffolding_spans);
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
                let stripped =
                    strip_scaffolding(source, &(start..remaining.end), scaffolding_spans);
                return Err(ChunkError::TokenLimitExceeded {
                    max_tokens: self.max_tokens,
                    actual_tokens: self.count_tokens(
                        &assemble_index_text(context_prefix, piece_label, &stripped),
                        true,
                    )?,
                });
            }

            let best_index = max_fitting_index(window.len(), |index| {
                let piece_range =
                    trim_scaffolding_edges(source, start..window[index], scaffolding_spans);
                if piece_range.is_empty() {
                    return Ok(true);
                }
                self.range_fits(
                    source,
                    context_prefix,
                    piece_label,
                    &piece_range,
                    scaffolding_spans,
                )
            })?;
            let Some(used_index) = best_index else {
                let piece_range =
                    trim_scaffolding_edges(source, start..window[0], scaffolding_spans);
                let stripped = strip_scaffolding(source, &piece_range, scaffolding_spans);
                let actual_tokens = self.count_tokens(
                    &assemble_index_text(context_prefix, piece_label, &stripped),
                    true,
                )?;
                return Err(ChunkError::TokenLimitExceeded {
                    max_tokens: self.max_tokens,
                    actual_tokens,
                });
            };
            let end = window[used_index];

            let piece_range = trim_scaffolding_edges(source, start..end, scaffolding_spans);
            if !piece_range.is_empty() {
                pieces.push(piece_range);
            }
            start = end;
            cursor += used_index + 1;
        }

        Ok(pieces)
    }

    /// Run a single `encode_batch` verification pass over all assembled final inputs,
    /// repairing any draft that overflows `self.max_tokens` (e.g. non-additive boundary
    /// merges), and compute content, keyword, and vector hashes.
    fn finalize_drafts_batch(
        &self,
        source: &str,
        drafts: Vec<ChunkDraft>,
        scaffolding_spans: &[Range<usize>],
    ) -> Result<Vec<Chunk>, ChunkError> {
        if drafts.is_empty() {
            return Ok(Vec::new());
        }

        let assembled: Vec<String> = drafts
            .iter()
            .map(|draft| {
                let stripped = strip_scaffolding(source, &draft.range, scaffolding_spans);
                assemble_index_text(
                    &draft.context_prefix,
                    draft
                        .code_language
                        .as_deref(),
                    &stripped,
                )
            })
            .collect();
        let encodings = encode_batch_serial(&self.tokenizer, &assembled, true)?;

        let mut chunks = Vec::with_capacity(drafts.len());
        for ((draft, index_text), encoding) in drafts
            .into_iter()
            .zip(assembled)
            .zip(encodings)
        {
            let token_count = encoding.len();
            if token_count <= self.max_tokens {
                chunks.push(self.build_chunk_from_draft(
                    source,
                    draft,
                    index_text,
                    token_count,
                    scaffolding_spans,
                ));
            } else {
                self.repair_overflow_draft(source, draft, scaffolding_spans, &mut chunks)?;
            }
        }

        Ok(chunks)
    }

    /// Repair a draft whose assembled index text exceeded `self.max_tokens` due to
    /// non-additive tokenization boundary merges, preserving hard `max_tokens` guarantee.
    fn repair_overflow_draft(
        &self,
        source: &str,
        draft: ChunkDraft,
        scaffolding_spans: &[Range<usize>],
        chunks: &mut Vec<Chunk>,
    ) -> Result<(), ChunkError> {
        let mut repaired = Vec::new();
        if let Some(code_language) = draft
            .code_language
            .as_deref()
        {
            self.push_code_drafts(
                source,
                draft.range,
                &draft.heading_path,
                &draft.full_prefix,
                draft
                    .dedup_prefix
                    .as_deref(),
                draft.local_heading_range,
                Some(code_language),
                scaffolding_spans,
                &mut repaired,
            )?;
        } else {
            let body_range = match &draft.local_heading_range {
                Some(heading)
                    if draft
                        .range
                        .start
                        == heading.start =>
                {
                    trim_scaffolding_edges(
                        source,
                        heading.end
                            ..draft
                                .range
                                .end,
                        scaffolding_spans,
                    )
                }
                _ => draft.range,
            };
            self.push_balanced_prose_drafts(
                source,
                body_range,
                &draft.heading_path,
                &draft.full_prefix,
                draft
                    .dedup_prefix
                    .as_deref(),
                draft.local_heading_range,
                scaffolding_spans,
                &mut repaired,
            )?;
        }

        for piece in repaired {
            let stripped = strip_scaffolding(source, &piece.range, scaffolding_spans);
            let index_text = assemble_index_text(
                &piece.context_prefix,
                piece
                    .code_language
                    .as_deref(),
                &stripped,
            );
            let token_count = self.count_tokens(&index_text, true)?;
            if token_count > self.max_tokens {
                // Ultimate fallback: hard token split on the exact range with its prefix.
                let sub_pieces = self.split_by_tokens(
                    source,
                    piece
                        .range
                        .clone(),
                    &piece.context_prefix,
                    piece
                        .code_language
                        .as_deref(),
                    piece
                        .code_language
                        .as_ref()
                        .map(|_| {
                            piece
                                .range
                                .start
                        }),
                    scaffolding_spans,
                )?;
                for sub_range in sub_pieces {
                    let sub_stripped = strip_scaffolding(source, &sub_range, scaffolding_spans);
                    let sub_text = assemble_index_text(
                        &piece.context_prefix,
                        piece
                            .code_language
                            .as_deref(),
                        &sub_stripped,
                    );
                    let sub_tokens = self.count_tokens(&sub_text, true)?;
                    if sub_tokens > self.max_tokens {
                        return Err(ChunkError::TokenLimitExceeded {
                            max_tokens: self.max_tokens,
                            actual_tokens: sub_tokens,
                        });
                    }
                    chunks.push(
                        self.build_chunk_from_draft(
                            source,
                            ChunkDraft {
                                range: sub_range,
                                heading_path: piece
                                    .heading_path
                                    .clone(),
                                context_prefix: piece
                                    .context_prefix
                                    .clone(),
                                code_language: piece
                                    .code_language
                                    .clone(),
                                local_heading_range: None,
                                dedup_prefix: None,
                                full_prefix: piece
                                    .full_prefix
                                    .clone(),
                            },
                            sub_text,
                            sub_tokens,
                            scaffolding_spans,
                        ),
                    );
                }
            } else {
                chunks.push(self.build_chunk_from_draft(
                    source,
                    piece,
                    index_text,
                    token_count,
                    scaffolding_spans,
                ));
            }
        }

        Ok(())
    }

    fn build_chunk_from_draft(
        &self,
        source: &str,
        draft: ChunkDraft,
        index_text: String,
        token_count: usize,
        scaffolding_spans: &[Range<usize>],
    ) -> Chunk {
        let passage = &source[draft
            .range
            .clone()];
        let content_hash = *blake3::hash(passage.as_bytes()).as_bytes();

        let keyword_owned;
        let keyword_text = if self.keyword_context {
            index_text.as_str()
        } else {
            let stripped = strip_scaffolding(source, &draft.range, scaffolding_spans);
            keyword_owned = assemble_index_text(
                "",
                draft
                    .code_language
                    .as_deref(),
                &stripped,
            );
            keyword_owned.as_str()
        };
        let keyword_input_hash =
            hash_length_delimited(&[b"keyword", &self.config_hash, keyword_text.as_bytes()]);
        let vector_input_hash =
            hash_length_delimited(&[b"vector", &self.config_hash, index_text.as_bytes()]);

        let has_scaffolding = !scaffolding_spans.is_empty()
            && scaffolding_spans
                .iter()
                .any(|span| {
                    span.start
                        < draft
                            .range
                            .end
                        && draft
                            .range
                            .start
                            < span.end
                });

        Chunk {
            range: draft.range,
            heading_path: draft.heading_path,
            context_prefix: draft.context_prefix,
            code_language: draft.code_language,
            token_count,
            content_hash,
            keyword_input_hash,
            vector_input_hash,
            questions: None,
            has_scaffolding,
        }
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
}

struct LocalHeading {
    range: Range<usize>,
}

enum SectionItemKind {
    Paragraph,
    Code { language: Option<String> },
    Container { block_index: usize },
}

struct SectionItem {
    range: Range<usize>,
    kind: SectionItemKind,
}

struct SectionPlan {
    title: String,
    local_heading: Option<LocalHeading>,
    carried_rule_range: Option<Range<usize>>,
    heading_path: Vec<Arc<str>>,
    items: Vec<SectionItem>,
}

enum UnitKind {
    Paragraph,
    Prose,
    Code { language: Option<String> },
}

struct PlannedUnit {
    range: Range<usize>,
    kind: UnitKind,
    /// Estimated token count without special tokens (`usize::MAX` means pending batch encode).
    est_tokens: usize,
}

struct ChunkDraft {
    range: Range<usize>,
    heading_path: Vec<Arc<str>>,
    context_prefix: String,
    code_language: Option<String>,
    local_heading_range: Option<Range<usize>>,
    dedup_prefix: Option<String>,
    full_prefix: String,
}

fn cached_context_prefix(
    chunker: &Chunker,
    cache: &mut HashMap<Vec<Arc<str>>, String>,
    title: &str,
    heading_path: &[Arc<str>],
) -> Result<String, ChunkError> {
    if let Some(existing) = cache.get(heading_path) {
        return Ok(existing.clone());
    }
    let built = chunker.build_context_prefix(title, heading_path)?;
    cache.insert(heading_path.to_vec(), built.clone());
    Ok(built)
}

/// Group top-level blocks into sections bounded by headings and horizontal rules,
/// filtering parser-confirmed HTML scaffolding *before* planning so invisible comments
/// or anchors never break intro+code adjacency or consume token budget.
fn collect_sections(
    source: &str,
    document: &ParsedDocument,
    scaffolding_spans: &[Range<usize>],
) -> Vec<SectionPlan> {
    let mut sections = Vec::new();
    let mut current: Option<SectionPlan> = None;

    for (block_index, block) in document
        .blocks
        .iter()
        .enumerate()
    {
        if block.depth != 0 {
            continue;
        }

        match &block.kind {
            BlockKind::Heading { text, .. } => {
                let mut carried_rule_range: Option<Range<usize>> = None;
                if let Some(mut section) = current.take() {
                    if !section
                        .items
                        .is_empty()
                    {
                        if section
                            .local_heading
                            .is_none()
                            && section
                                .items
                                .len()
                                == 1
                            && is_standalone_rule_marker(
                                &source[section.items[0]
                                    .range
                                    .clone()],
                            )
                        {
                            // Attach standalone rule markers (e.g. Rust Reference `r[attributes]`)
                            // that immediately precede a heading to that heading's section instead
                            // of emitting a 7-token orphan chunk.
                            carried_rule_range = Some(
                                section.items[0]
                                    .range
                                    .clone(),
                            );
                        } else {
                            sections.push(section);
                        }
                    } else if let Some(rule_range) = section
                        .carried_rule_range
                        .take()
                    {
                        section
                            .items
                            .push(SectionItem {
                                range: rule_range,
                                kind: SectionItemKind::Paragraph,
                            });
                        sections.push(section);
                    }
                }
                let raw_heading_start = carried_rule_range
                    .as_ref()
                    .map_or(
                        block
                            .range
                            .start,
                        |range| {
                            range
                                .start
                                .min(
                                    block
                                        .range
                                        .start,
                                )
                        },
                    );
                let heading_range = trim_scaffolding_edges(
                    source,
                    raw_heading_start
                        ..block
                            .range
                            .end,
                    scaffolding_spans,
                );
                let mut heading_path = block
                    .heading_path
                    .clone();
                if !text
                    .trim()
                    .is_empty()
                {
                    heading_path.push(Arc::clone(text));
                }
                current = Some(SectionPlan {
                    title: document
                        .title
                        .clone(),
                    local_heading: (!heading_range.is_empty()).then_some(LocalHeading {
                        range: heading_range,
                    }),
                    carried_rule_range,
                    heading_path,
                    items: Vec::new(),
                });
            }
            BlockKind::Rule => {
                if let Some(mut section) = current.take() {
                    if !section
                        .items
                        .is_empty()
                    {
                        sections.push(section);
                    } else if let Some(rule_range) = section
                        .carried_rule_range
                        .take()
                    {
                        section
                            .items
                            .push(SectionItem {
                                range: rule_range,
                                kind: SectionItemKind::Paragraph,
                            });
                        sections.push(section);
                    }
                }
            }
            BlockKind::Html => {
                // Pre-planning scaffolding filter: drop HTML blocks wholly covered by
                // parser-confirmed scaffolding spans.
                if is_covered_by_spans(source, &block.range, scaffolding_spans) {
                    continue;
                }
                let trimmed = trim_scaffolding_edges(
                    source,
                    block
                        .range
                        .clone(),
                    scaffolding_spans,
                );
                if trimmed.is_empty() {
                    continue;
                }
                let section = current.get_or_insert_with(|| SectionPlan {
                    title: document
                        .title
                        .clone(),
                    local_heading: None,
                    carried_rule_range: None,
                    heading_path: block
                        .heading_path
                        .clone(),
                    items: Vec::new(),
                });
                section
                    .items
                    .push(SectionItem {
                        range: trimmed,
                        kind: SectionItemKind::Paragraph,
                    });
            }
            BlockKind::Paragraph | BlockKind::List | BlockKind::Quote | BlockKind::Code { .. } => {
                if !scaffolding_spans.is_empty()
                    && is_covered_by_spans(source, &block.range, scaffolding_spans)
                {
                    continue;
                }
                let trimmed = trim_scaffolding_edges(
                    source,
                    block
                        .range
                        .clone(),
                    scaffolding_spans,
                );
                if trimmed.is_empty() {
                    continue;
                }
                let kind = match &block.kind {
                    BlockKind::Paragraph => SectionItemKind::Paragraph,
                    BlockKind::Code { language } => SectionItemKind::Code {
                        language: language.clone(),
                    },
                    BlockKind::List | BlockKind::Quote => {
                        SectionItemKind::Container { block_index }
                    }
                    BlockKind::Heading { .. } | BlockKind::Rule | BlockKind::Html => {
                        unreachable!()
                    }
                };
                let section = current.get_or_insert_with(|| SectionPlan {
                    title: document
                        .title
                        .clone(),
                    local_heading: None,
                    carried_rule_range: None,
                    heading_path: block
                        .heading_path
                        .clone(),
                    items: Vec::new(),
                });
                section
                    .items
                    .push(SectionItem {
                        range: trimmed,
                        kind,
                    });
            }
        }
    }

    if let Some(mut section) = current {
        if !section
            .items
            .is_empty()
        {
            sections.push(section);
        } else if let Some(rule_range) = section
            .carried_rule_range
            .take()
        {
            section
                .items
                .push(SectionItem {
                    range: rule_range,
                    kind: SectionItemKind::Paragraph,
                });
            sections.push(section);
        }
    }

    sections
}

/// Expand an oversized list or blockquote around its nested code blocks into a flat
/// sequence of prose and code `PlannedUnit`s so intro+code+outro bundling works inside
/// containers too.
fn expand_container_units(
    source: &str,
    container_range: Range<usize>,
    descendants: &[DocumentBlock],
    nested_codes: &[(Range<usize>, Option<&str>)],
    scaffolding_spans: &[Range<usize>],
) -> Vec<PlannedUnit> {
    let mut units = Vec::new();
    let mut cursor = container_range.start;

    for (code_range, code_language) in nested_codes {
        let code_trimmed = trim_scaffolding_edges(source, code_range.clone(), scaffolding_spans);
        if code_trimmed.is_empty() || code_trimmed.start < cursor {
            continue;
        }

        if code_trimmed.start > cursor {
            if let Some(intro) =
                find_preceding_paragraph(descendants, cursor, code_trimmed.start, source)
            {
                let intro_start = include_preceding_list_marker(source, cursor, intro.start);
                let before = trim_scaffolding_edges(source, cursor..intro_start, scaffolding_spans);
                if !before.is_empty() && !is_structural_only_gap(&source[before.clone()]) {
                    units.push(PlannedUnit {
                        range: before,
                        kind: UnitKind::Prose,
                        est_tokens: usize::MAX,
                    });
                }
                let between = trim_scaffolding_edges(
                    source,
                    intro.end..code_trimmed.start,
                    scaffolding_spans,
                );
                let has_intervening_content =
                    !between.is_empty() && !is_structural_only_gap(&source[between.clone()]);
                let intro_range =
                    trim_scaffolding_edges(source, intro_start..intro.end, scaffolding_spans);
                if !intro_range.is_empty() {
                    units.push(PlannedUnit {
                        range: intro_range,
                        kind: if has_intervening_content {
                            UnitKind::Prose
                        } else {
                            UnitKind::Paragraph
                        },
                        est_tokens: usize::MAX,
                    });
                }
                if has_intervening_content {
                    units.push(PlannedUnit {
                        range: between,
                        kind: UnitKind::Prose,
                        est_tokens: usize::MAX,
                    });
                }
            } else {
                let prose_before =
                    trim_scaffolding_edges(source, cursor..code_trimmed.start, scaffolding_spans);
                if !prose_before.is_empty()
                    && !is_structural_only_gap(&source[prose_before.clone()])
                {
                    units.push(PlannedUnit {
                        range: prose_before,
                        kind: UnitKind::Prose,
                        est_tokens: usize::MAX,
                    });
                }
            }
        }

        units.push(PlannedUnit {
            range: code_trimmed.clone(),
            kind: UnitKind::Code {
                language: code_language.map(str::to_owned),
            },
            est_tokens: usize::MAX,
        });
        cursor = code_trimmed.end;
    }

    if cursor < container_range.end {
        let tail = trim_scaffolding_edges(source, cursor..container_range.end, scaffolding_spans);
        if !tail.is_empty() && !is_structural_only_gap(&source[tail.clone()]) {
            units.push(PlannedUnit {
                range: tail,
                kind: UnitKind::Prose,
                est_tokens: usize::MAX,
            });
        }
    }

    units
}

/// Reserve non-overlapping `[start, end)` unit index bundles around each fitting code
/// block: its immediately preceding paragraph intro (if it fits), the code block itself,
/// and a short following explanation (if space remains and the following unit is not
/// itself the reserved intro for the next fitting code block).
fn plan_code_bundles(
    _source: &str,
    units: &[PlannedUnit],
    usable_budget: usize,
    _scaffolding_spans: &[Range<usize>],
) -> Vec<Range<usize>> {
    let mut bundles: Vec<Range<usize>> = Vec::new();
    let mut claimed_end = 0usize;

    let is_fitting_code = |index: usize| {
        matches!(units[index].kind, UnitKind::Code { .. })
            && units[index].est_tokens <= usable_budget
    };

    for code_index in 0..units.len() {
        if !is_fitting_code(code_index) {
            continue;
        }
        let code_tokens = units[code_index].est_tokens;
        let mut start = code_index;

        // Reserve immediately preceding intro paragraph if unclaimed and fitting.
        if code_index > claimed_end {
            let prev = code_index - 1;
            if matches!(units[prev].kind, UnitKind::Paragraph)
                && code_tokens + units[prev].est_tokens <= usable_budget
            {
                start = prev;
            }
        }

        // Bundle only the immediately preceding intro paragraph with each fitting code
        // block. Attaching a following `outro` paragraph hurt dev Recall@5 (-2.69 pp) and
        // nDCG@5 (-0.47 pp) in ablation by displacing following prose and lengthening chunks.
        let end = code_index + 1;
        bundles.push(start..end);
        claimed_end = end;
    }

    bundles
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

/// Trim whitespace and any leading/trailing parser-confirmed HTML scaffolding spans from
/// a contiguous UTF-8 byte range so scaffolding at chunk edges never enters citations.
fn trim_scaffolding_edges(
    source: &str,
    range: Range<usize>,
    scaffolding_spans: &[Range<usize>],
) -> Range<usize> {
    let mut trimmed = trim_range(source, range);
    if trimmed.is_empty() || scaffolding_spans.is_empty() {
        return trimmed;
    }

    loop {
        let mut changed = false;
        let first_idx = scaffolding_spans.partition_point(|span| span.end <= trimmed.start);
        if let Some(span) = scaffolding_spans.get(first_idx)
            && span.start <= trimmed.start
            && span.end > trimmed.start
        {
            let next_start = span
                .end
                .min(trimmed.end);
            trimmed = trim_range(source, next_start..trimmed.end);
            if trimmed.is_empty() {
                return trimmed;
            }
            changed = true;
        }

        let last_idx = scaffolding_spans.partition_point(|span| span.start < trimmed.end);
        if last_idx > 0 {
            let span = &scaffolding_spans[last_idx - 1];
            if span.start < trimmed.end && span.end >= trimmed.end {
                let next_end = span
                    .start
                    .max(trimmed.start);
                trimmed = trim_range(source, trimmed.start..next_end);
                if trimmed.is_empty() {
                    return trimmed;
                }
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    trimmed
}

/// Return `source[range]` with any overlapping parser-confirmed HTML scaffolding spans
/// omitted, avoiding allocation when there is no overlap.
pub(crate) fn strip_html_scaffolding_for_range<'a>(
    source: &'a str,
    range: &Range<usize>,
    scaffolding_spans: &[Range<usize>],
) -> Cow<'a, str> {
    strip_scaffolding(source, range, scaffolding_spans)
}

/// Per-document cache for lazy Markdown HTML scaffolding stripping shared by Tantivy
/// keyword indexing and vector snapshot building. Avoids refetching `original` bytes
/// from SQLite and ensures both indexes consume the exact same canonical body text
/// produced by chunking.
#[derive(Default)]
pub(crate) struct CachedDocScaffolding {
    key: Option<(String, String, String, [u8; 32])>,
    spans: Vec<Range<usize>>,
}

impl CachedDocScaffolding {
    pub(crate) fn canonical_body<'a>(
        &mut self,
        location: &crate::corpus::ChunkLocation<&str>,
        original: &[u8],
        raw_body: &'a str,
    ) -> Cow<'a, str> {
        if !raw_body.contains('<')
            || !Path::new(location.relative_path)
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
        {
            return Cow::Borrowed(raw_body);
        }

        let cache_hit = self
            .key
            .as_ref()
            .is_some_and(|(t, s, p, r)| {
                t == location.tenant_id
                    && s == location.source_id
                    && p == location.relative_path
                    && *r == location.revision
            });
        if !cache_hit {
            let spans = std::str::from_utf8(original)
                .ok()
                .map(|doc_text| {
                    let filename = Path::new(location.relative_path)
                        .file_name()
                        .and_then(std::ffi::OsStr::to_str)
                        .unwrap_or(location.relative_path);
                    super::parsing::parse_document(
                        doc_text,
                        filename,
                        super::parsing::DocumentFormat::Markdown,
                    )
                    .html_scaffolding_spans
                })
                .unwrap_or_default();
            self.key = Some((
                location
                    .tenant_id
                    .to_owned(),
                location
                    .source_id
                    .to_owned(),
                location
                    .relative_path
                    .to_owned(),
                location.revision,
            ));
            self.spans = spans;
        }

        if self
            .spans
            .is_empty()
        {
            return Cow::Borrowed(raw_body);
        }
        // Slice `raw_body` directly using shifted span coordinates so we never revalidate
        // the entire document as UTF-8 on every chunk cache hit.
        let range = location.start_byte..location.end_byte;
        let first_idx = self
            .spans
            .partition_point(|span| span.end <= range.start);
        let Some(first_span) = self
            .spans
            .get(first_idx)
        else {
            return Cow::Borrowed(raw_body);
        };
        if first_span.start >= range.end {
            return Cow::Borrowed(raw_body);
        }

        let mut output = String::with_capacity(raw_body.len());
        let mut cursor = range.start;
        for span in &self.spans[first_idx..] {
            if span.start >= range.end {
                break;
            }
            if span.start > cursor {
                output.push_str(&raw_body[cursor - range.start..span.start - range.start]);
            }
            cursor = cursor.max(
                span.end
                    .min(range.end),
            );
        }
        if cursor < range.end {
            output.push_str(&raw_body[cursor - range.start..]);
        }
        let trimmed = output.trim();
        if trimmed.len() == output.len() {
            Cow::Owned(output)
        } else {
            Cow::Owned(trimmed.to_owned())
        }
    }
}

/// Tokenize a batch sequentially on the current thread so our bounded ingest worker pool
/// never spawns nested Rayon parallelism inside `tokenizers::Tokenizer::encode_batch`.
fn encode_batch_serial(
    tokenizer: &Tokenizer,
    inputs: &[String],
    add_special_tokens: bool,
) -> Result<Vec<tokenizers::Encoding>, ChunkError> {
    let mut encodings = Vec::with_capacity(inputs.len());
    for input in inputs {
        encodings.push(
            tokenizer
                .encode(input.as_str(), add_special_tokens)
                .map_err(|error| ChunkError::Tokenizer(error.to_string()))?,
        );
    }
    Ok(encodings)
}

fn strip_scaffolding<'a>(
    source: &'a str,
    range: &Range<usize>,
    scaffolding_spans: &[Range<usize>],
) -> Cow<'a, str> {
    if range.is_empty() || scaffolding_spans.is_empty() {
        return Cow::Borrowed(&source[range.clone()]);
    }

    let first_idx = scaffolding_spans.partition_point(|span| span.end <= range.start);
    let Some(first_span) = scaffolding_spans.get(first_idx) else {
        return Cow::Borrowed(&source[range.clone()]);
    };
    if first_span.start >= range.end {
        return Cow::Borrowed(&source[range.clone()]);
    }

    let mut output = String::with_capacity(range.len());
    let mut cursor = range.start;
    for span in &scaffolding_spans[first_idx..] {
        if span.start >= range.end {
            break;
        }
        if span.start > cursor {
            output.push_str(&source[cursor..span.start]);
        }
        cursor = cursor.max(
            span.end
                .min(range.end),
        );
    }
    if cursor < range.end {
        output.push_str(&source[cursor..range.end]);
    }

    let trimmed = output.trim();
    if trimmed.len() == output.len() {
        Cow::Owned(output)
    } else {
        Cow::Owned(trimmed.to_owned())
    }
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

/// True when `text` contains any fenced code block opener/closer line (3+ backticks or
/// tildes after optional blockquote prefixes) so prose overlap never crosses code fences.
fn contains_code_fence(text: &str) -> bool {
    text.lines()
        .any(is_opening_fence_line)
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

/// True when `text` consists solely of a single standalone Rust Reference rule marker
/// such as `r[attributes]` or `r[items.fn.param]`.
fn is_standalone_rule_marker(text: &str) -> bool {
    let trimmed = text.trim();
    let Some(inner) = trimmed
        .strip_prefix("r[")
        .and_then(|rest| rest.strip_suffix(']'))
    else {
        return false;
    };
    !inner.is_empty()
        && inner
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_'))
}

/// True when every non-whitespace byte in `range` lies inside the sorted, merged `spans`.
pub(crate) fn is_covered_by_spans(
    source: &str,
    range: &Range<usize>,
    spans: &[Range<usize>],
) -> bool {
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
pub(crate) fn hash_length_delimited(parts: &[&[u8]]) -> [u8; 32] {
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
