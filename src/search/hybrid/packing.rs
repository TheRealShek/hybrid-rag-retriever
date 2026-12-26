use std::collections::{HashMap, hash_map::Entry};
use std::path::Path;

use super::{HybridPassage, HybridSearch};
use crate::{
    ChunkError, ChunkLocation, Chunker, DEFAULT_MAX_TOKENS, DEFAULT_TOKENIZER_BLAKE3,
    DEFAULT_TOKENIZER_PATH,
};

/// Default number of tokens allowed in joined hybrid context.
pub const DEFAULT_CONTEXT_BUDGET: usize = 1024;
/// Largest supported hybrid context budget.
pub const MAX_CONTEXT_BUDGET: usize = 8192;

/// Errors from assembling context after ranking.
#[derive(Debug, thiserror::Error)]
pub enum PackingError {
    #[error("token budget must be between 1 and {MAX_CONTEXT_BUDGET}")]
    InvalidBudget,
    #[error("counting context tokens: {0}")]
    Tokenizer(#[from] ChunkError),
}

/// One selected passage and every citation for its exact text among the fused candidates.
pub struct PackedPassage<'a> {
    pub passage: &'a HybridPassage,
    pub citations: Vec<&'a ChunkLocation>,
    pub token_count: usize,
}

/// The selected passages and their joined text, counted without special tokens.
pub struct PackedContext<'a> {
    pub passages: Vec<PackedPassage<'a>>,
    pub context: String,
    pub token_count: usize,
}

impl HybridSearch {
    /// Merge exact text duplicates, then fit whole passages into a token budget.
    ///
    /// Keeps the highest-ranked occurrence and cites the remaining occurrences
    /// from the eligible candidate list. Skips a passage if it would put the
    /// joined text over budget and continues to lower-ranked passages.
    ///
    /// # Errors
    ///
    /// Returns an error for a budget outside 1 to 8,192 tokens or if the pinned
    /// tokenizer cannot be loaded or cannot encode the text.
    pub fn pack(&self, limit: usize, budget: usize) -> Result<PackedContext<'_>, PackingError> {
        if !(1..=MAX_CONTEXT_BUDGET).contains(&budget) {
            return Err(PackingError::InvalidBudget);
        }
        let tokenizer = load_context_tokenizer()?;
        self.pack_with_tokenizer(&tokenizer, limit, budget)
    }

    pub(crate) fn pack_with_tokenizer(
        &self,
        tokenizer: &Chunker,
        limit: usize,
        budget: usize,
    ) -> Result<PackedContext<'_>, PackingError> {
        // Collect all candidate citations before the result limit can stop packing.
        let mut group_by_text: HashMap<&str, usize> = HashMap::new();
        let mut unique: Vec<PackedPassage<'_>> = Vec::new();
        for passage in &self.passages {
            let location = &passage
                .hit
                .location;
            match group_by_text.entry(
                passage
                    .text
                    .as_str(),
            ) {
                Entry::Occupied(group) => unique[*group.get()]
                    .citations
                    .push(location),
                Entry::Vacant(group) => {
                    group.insert(unique.len());
                    unique.push(PackedPassage {
                        passage,
                        citations: vec![location],
                        token_count: 0,
                    });
                }
            }
        }

        // Measure the exact joined payload, rolling back just the passage that failed to fit.
        let mut packed = PackedContext {
            passages: Vec::new(),
            context: String::new(),
            token_count: 0,
        };
        for mut candidate in unique {
            if packed
                .passages
                .len()
                == limit
            {
                break;
            }
            let previous_len = packed
                .context
                .len();
            if !packed
                .passages
                .is_empty()
            {
                packed
                    .context
                    .push_str("\n\n");
            }
            packed
                .context
                .push_str(
                    &candidate
                        .passage
                        .text,
                );
            let count = tokenizer.count_tokens(&packed.context, false)?;
            if count > budget {
                packed
                    .context
                    .truncate(previous_len);
                continue;
            }

            candidate.token_count = if packed
                .passages
                .is_empty()
            {
                count
            } else {
                tokenizer.count_tokens(
                    &candidate
                        .passage
                        .text,
                    false,
                )?
            };
            packed.token_count = count;
            packed
                .passages
                .push(candidate);
        }
        Ok(packed)
    }
}

pub(crate) fn load_context_tokenizer() -> Result<Chunker, PackingError> {
    Ok(Chunker::from_pinned_file(
        Path::new(DEFAULT_TOKENIZER_PATH),
        DEFAULT_TOKENIZER_BLAKE3,
        DEFAULT_MAX_TOKENS,
    )?)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::FusedHit;

    fn candidate(path: &str, text: &str) -> HybridPassage {
        HybridPassage {
            rerank_score: None,
            hit: FusedHit {
                location: ChunkLocation {
                    tenant_id: "tenant".into(),
                    source_id: "source".into(),
                    relative_path: path.into(),
                    revision: [0; 32],
                    start_byte: 0,
                    end_byte: text.len(),
                },
                score: 1.0,
                bm25_rank: Some(1),
                vector_rank: None,
            },
            text: text.into(),
        }
    }

    #[test]
    fn packs_exact_text_once_with_all_citations_and_skips_oversized_passages() {
        let ranked = HybridSearch {
            passages: vec![
                candidate("first.md", "Hello world."),
                candidate("too-large.md", "One two three four five six seven eight."),
                candidate("short.md", "Goodbye."),
                candidate("copy.md", "Hello world."),
            ],
            keyword_time: Duration::ZERO,
            vector_time: Duration::ZERO,
            fusion_time: Duration::ZERO,
            rerank_time: Duration::ZERO,
        };
        let packed = ranked
            .pack(2, 5)
            .unwrap();
        assert_eq!(packed.context, "Hello world.\n\nGoodbye.");
        assert_eq!(packed.token_count, 5);
        assert_eq!(packed.passages[0].token_count, 3);
        assert_eq!(packed.passages[1].token_count, 2);
        assert_eq!(
            packed.passages[0]
                .passage
                .hit
                .location
                .relative_path,
            "first.md"
        );
        assert_eq!(packed.passages[0].citations[1].relative_path, "copy.md");

        let empty = ranked
            .pack(2, 1)
            .unwrap();
        assert!(
            empty
                .passages
                .is_empty()
                && empty
                    .context
                    .is_empty()
        );
        assert_eq!(empty.token_count, 0);
        assert!(matches!(
            ranked.pack(2, 0),
            Err(PackingError::InvalidBudget)
        ));
    }
}
