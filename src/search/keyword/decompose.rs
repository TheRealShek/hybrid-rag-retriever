use std::collections::{HashMap, HashSet};

use super::super::compare_ranked_hits;
use super::KeywordHit;
use super::bm25::{is_function_word, tokenize_simple};

/// Maximum number of derived subqueries executed alongside the original anchor query.
pub const MAX_SUBQUERIES: usize = 4;

const MIN_CLAUSE_CONTENT_TERMS: usize = 2;

const COMPARISON_MARKERS: &[&str] = &[
    "vs ",
    "vs.",
    "versus",
    "difference between",
    "differences between",
    "compare ",
    "compared to",
    "compared with",
    "better than",
    "faster than",
    "slower than",
    "tradeoff",
    "trade-off",
    "pros and cons",
];

const TOPIC_PREFIX_STARTERS: &[&str] = &[
    "in ", "for ", "when ", "while ", "during ", "after ", "before ", "given ", "with ", "on ",
    "at ", "under ", "using ",
];

const QUESTION_STARTERS: &[&str] = &[
    "how", "what", "where", "when", "why", "which", "who", "whom",
];

const AUX_VERBS: &[&str] = &[
    "do", "does", "did", "can", "could", "should", "would", "will", "must", "is", "are", "was",
    "were", "has", "have", "to",
];

const SUBJECT_PRONOUNS: &[&str] = &["i", "you", "we", "they", "it"];

const DANGLING_ENDINGS: &[&str] = &[
    "between", "of", "with", "without", "from", "for", "by", "not", "no", "neither", "both",
    "whether", "to", "in", "on", "at", "and", "or",
];

const ORPHAN_DEMONSTRATIVES: &[&str] = &["that", "those", "these", "same", "such"];

const ORPHAN_PRONOUNS: &[&str] = &["it", "its", "them", "they", "their"];

/// Per-hit scoring details produced by xQuAD-inspired multi-intent merging.
#[derive(Clone, Debug, PartialEq)]
pub struct MergedHitScore {
    /// Original-query score normalized by the anchor list's maximum (`0.0` if absent).
    pub anchor_norm: f32,
    /// Per-subquery scores normalized by each subquery list's own maximum (`0.0` if absent).
    pub subquery_norms: Vec<f32>,
    /// Weighted marginal coverage gain across subqueries at the step this hit was selected.
    pub marginal_coverage: f32,
    /// Final blended ranking score: `(1 - lambda) * anchor_norm + lambda * marginal_coverage`.
    pub merged_score: f32,
}

/// Split a clearly separable multi-intent natural-language query into bounded,
/// extractive subqueries. Returns an empty vector whenever the query is single-intent,
/// a comparison, an identifier/flag list, contains orphan cross-clause pronouns, or is
/// ambiguous.
pub fn split_multi_intent_query(query: &str) -> Vec<String> {
    let trimmed = query
        .trim()
        .trim_end_matches(['?', '.'])
        .trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let lowered = trimmed.to_ascii_lowercase();
    if looks_like_comparison(&lowered) {
        return Vec::new();
    }

    // Split only at top-level delimiters outside quotes, backticks, and bracket groups.
    let comma_segments = split_top_level(trimmed, &[',', ';']);
    if comma_segments.len() < 2 {
        return Vec::new();
    }

    let (shared_prefix, mut clause_segments) = extract_shared_prefix(&comma_segments);
    // Further split a trailing segment on top-level " and " when both sides look like
    // independent requests.
    clause_segments = expand_top_level_and(clause_segments);
    if clause_segments.len() < 2 {
        return Vec::new();
    }

    let question_lead = extract_question_lead(&clause_segments[0]);
    let mut subqueries = Vec::with_capacity(
        clause_segments
            .len()
            .min(MAX_SUBQUERIES),
    );
    let mut seen_keys = HashSet::new();
    let original_key = normalize_dedup_key(trimmed);

    for (index, raw_segment) in clause_segments
        .iter()
        .enumerate()
    {
        let cleaned = strip_leading_conjunction(raw_segment.trim());
        if cleaned.is_empty() {
            return Vec::new();
        }

        // Bail out on orphan pronouns referring back to an earlier clause.
        if index > 0 && has_orphan_reference(cleaned) {
            return Vec::new();
        }

        // Reject short noun/flag/identifier continuations that are probably a single list.
        let own_question = starts_with_question(cleaned);
        if index > 0 && !own_question {
            if question_lead.is_none() {
                return Vec::new();
            }
            if looks_like_list_item(cleaned) {
                return Vec::new();
            }
        }

        let clause = if index > 0 && !own_question {
            let lead = question_lead
                .as_deref()
                .unwrap_or("");
            combine_clause(shared_prefix.as_deref(), lead, cleaned)
        } else {
            combine_clause(shared_prefix.as_deref(), "", cleaned)
        };

        if content_term_count(&clause) < MIN_CLAUSE_CONTENT_TERMS {
            return Vec::new();
        }
        // Check content count of the clause body itself so a long shared prefix cannot
        // disguise a one-word continuation like "In Cargo, how do I run foo, bar, and baz?".
        if index > 0 && content_term_count(cleaned) < MIN_CLAUSE_CONTENT_TERMS {
            return Vec::new();
        }

        let dedup_key = normalize_dedup_key(&clause);
        if dedup_key == original_key {
            return Vec::new();
        }
        if seen_keys.insert(dedup_key) {
            subqueries.push(clause);
        }
    }

    if subqueries.len() < 2 || subqueries.len() > MAX_SUBQUERIES {
        return Vec::new();
    }

    subqueries
}

/// Select up to `limit` unique hits using an xQuAD-inspired greedy objective:
/// `(1 - lambda) * anchor_norm(d) + lambda * sum_i (1/m) * sub_norm_i(d) * remaining_i`.
/// Scores are normalized within each list independently so raw BM25 magnitudes are never
/// compared across different queries.
pub(super) fn select_xquad(
    anchor_hits: &[KeywordHit],
    subquery_hits: &[Vec<KeywordHit>],
    limit: usize,
    lambda: f32,
    gamma: f32,
) -> Vec<(KeywordHit, MergedHitScore)> {
    if limit == 0 {
        return Vec::new();
    }
    let intent_count = subquery_hits.len();
    if intent_count == 0 {
        return Vec::new();
    }

    let lambda = lambda.clamp(0.0, 1.0);
    let gamma = gamma.clamp(0.0, 1.0);
    let intent_weight = 1.0 / intent_count as f32;

    type HitKey = (String, String, [u8; 32], usize, usize);
    let key_of = |hit: &KeywordHit| -> HitKey {
        (
            hit.source_id
                .clone(),
            hit.relative_path
                .clone(),
            hit.revision,
            hit.start_byte,
            hit.end_byte,
        )
    };

    struct CandidateEntry {
        hit: KeywordHit,
        anchor_norm: f32,
        subquery_norms: Vec<f32>,
    }

    let mut pool: HashMap<HitKey, CandidateEntry> = HashMap::new();

    let anchor_max = max_score(anchor_hits);
    if anchor_max > 0.0 {
        for hit in anchor_hits {
            let norm = (hit.score / anchor_max).clamp(0.0, 1.0);
            let entry = pool
                .entry(key_of(hit))
                .or_insert_with(|| CandidateEntry {
                    hit: hit.clone(),
                    anchor_norm: 0.0,
                    subquery_norms: vec![0.0; intent_count],
                });
            if norm > entry.anchor_norm {
                entry.anchor_norm = norm;
            }
        }
    }

    for (intent_index, hits) in subquery_hits
        .iter()
        .enumerate()
    {
        let sub_max = max_score(hits);
        if sub_max <= 0.0 {
            continue;
        }
        for hit in hits {
            let norm = (hit.score / sub_max).clamp(0.0, 1.0);
            let entry = pool
                .entry(key_of(hit))
                .or_insert_with(|| CandidateEntry {
                    hit: hit.clone(),
                    anchor_norm: 0.0,
                    subquery_norms: vec![0.0; intent_count],
                });
            if norm > entry.subquery_norms[intent_index] {
                entry.subquery_norms[intent_index] = norm;
            }
        }
    }

    let mut remaining_keys: Vec<HitKey> = pool
        .keys()
        .cloned()
        .collect();
    let mut coverage_remaining = vec![1.0f32; intent_count];
    let mut selected = Vec::with_capacity(limit.min(remaining_keys.len()));

    for _ in 0..limit {
        if remaining_keys.is_empty() {
            break;
        }

        let mut best_pos: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;
        let mut best_marginal = 0.0f32;

        for (pos, key) in remaining_keys
            .iter()
            .enumerate()
        {
            let candidate = &pool[key];
            let mut marginal = 0.0f32;
            for (intent_index, &sub_norm) in candidate
                .subquery_norms
                .iter()
                .enumerate()
            {
                marginal += intent_weight * sub_norm * coverage_remaining[intent_index];
            }
            let total = (1.0 - lambda) * candidate.anchor_norm + lambda * marginal;

            let is_better = match best_pos {
                None => true,
                Some(prev_pos) => {
                    let prev_hit = &pool[&remaining_keys[prev_pos]].hit;
                    compare_ranked_hits(
                        (
                            total,
                            &candidate
                                .hit
                                .source_id,
                            &candidate
                                .hit
                                .relative_path,
                            candidate
                                .hit
                                .start_byte,
                            candidate
                                .hit
                                .end_byte,
                        ),
                        (
                            best_score,
                            &prev_hit.source_id,
                            &prev_hit.relative_path,
                            prev_hit.start_byte,
                            prev_hit.end_byte,
                        ),
                    )
                    .is_lt()
                }
            };

            if is_better {
                best_pos = Some(pos);
                best_score = total;
                best_marginal = marginal;
            }
        }

        let Some(chosen_pos) = best_pos else {
            break;
        };
        let chosen_key = remaining_keys.swap_remove(chosen_pos);
        let Some(chosen) = pool.remove(&chosen_key) else {
            break;
        };

        for (intent_index, &sub_norm) in chosen
            .subquery_norms
            .iter()
            .enumerate()
        {
            coverage_remaining[intent_index] =
                (coverage_remaining[intent_index] * (1.0 - gamma * sub_norm)).clamp(0.0, 1.0);
        }

        let mut hit = chosen.hit;
        hit.score = best_score;
        selected.push((
            hit,
            MergedHitScore {
                anchor_norm: chosen.anchor_norm,
                subquery_norms: chosen.subquery_norms,
                marginal_coverage: best_marginal,
                merged_score: best_score,
            },
        ));
    }

    selected
}

fn max_score(hits: &[KeywordHit]) -> f32 {
    hits.iter()
        .map(|hit| hit.score)
        .fold(0.0f32, f32::max)
}

fn looks_like_comparison(lowered: &str) -> bool {
    COMPARISON_MARKERS
        .iter()
        .any(|marker| lowered.contains(marker))
}

fn split_top_level(input: &str, delimiters: &[char]) -> Vec<String> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut in_backtick = false;
    let mut in_double_quote = false;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut angle_depth = 0usize;

    for (idx, ch) in input.char_indices() {
        match ch {
            '`' if !in_double_quote => in_backtick = !in_backtick,
            '"' if !in_backtick => in_double_quote = !in_double_quote,
            '(' if !in_backtick && !in_double_quote => paren_depth += 1,
            ')' if !in_backtick && !in_double_quote => paren_depth = paren_depth.saturating_sub(1),
            '[' if !in_backtick && !in_double_quote => bracket_depth += 1,
            ']' if !in_backtick && !in_double_quote => {
                bracket_depth = bracket_depth.saturating_sub(1);
            }
            '<' if !in_backtick && !in_double_quote => angle_depth += 1,
            '>' if !in_backtick && !in_double_quote => angle_depth = angle_depth.saturating_sub(1),
            _ if !in_backtick
                && !in_double_quote
                && paren_depth == 0
                && bracket_depth == 0
                && angle_depth == 0
                && delimiters.contains(&ch) =>
            {
                let segment = input[start..idx].trim();
                if !segment.is_empty() {
                    parts.push(segment.to_owned());
                }
                start = idx + ch.len_utf8();
            }
            _ => {}
        }
    }

    let tail = input[start..].trim();
    if !tail.is_empty() {
        parts.push(tail.to_owned());
    }
    parts
}

fn extract_shared_prefix(segments: &[String]) -> (Option<String>, Vec<String>) {
    let first = segments[0].trim();
    let lower_first = first.to_ascii_lowercase();
    let starts_with_framing = TOPIC_PREFIX_STARTERS
        .iter()
        .any(|starter| lower_first.starts_with(starter));

    if starts_with_framing && !has_early_aux_verb(&lower_first) {
        return (Some(first.to_owned()), segments[1..].to_vec());
    }

    (None, segments.to_vec())
}

fn has_early_aux_verb(lowered: &str) -> bool {
    lowered
        .split_whitespace()
        .skip(1)
        .take(3)
        .any(|word| AUX_VERBS.contains(&word))
}

fn expand_top_level_and(segments: Vec<String>) -> Vec<String> {
    let mut expanded = Vec::with_capacity(segments.len());
    for segment in segments {
        let lower = segment.to_ascii_lowercase();
        if let Some(pos) = find_top_level_and(&lower) {
            let left = segment[..pos].trim();
            let right = segment[pos + 5..].trim();
            if !left.is_empty()
                && !right.is_empty()
                && !ends_with_dangling_word(left)
                && (starts_with_question(right)
                    || (content_term_count(left) >= MIN_CLAUSE_CONTENT_TERMS
                        && content_term_count(right) >= MIN_CLAUSE_CONTENT_TERMS))
            {
                expanded.push(left.to_owned());
                expanded.push(right.to_owned());
                continue;
            }
        }
        expanded.push(segment);
    }
    expanded
}

fn find_top_level_and(lowered: &str) -> Option<usize> {
    let bytes = lowered.as_bytes();
    if bytes.len() < 7 {
        return None;
    }

    let mut in_backtick = false;
    let mut in_double_quote = false;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut angle_depth = 0usize;

    for (idx, ch) in lowered.char_indices() {
        match ch {
            '`' if !in_double_quote => in_backtick = !in_backtick,
            '"' if !in_backtick => in_double_quote = !in_double_quote,
            '(' if !in_backtick && !in_double_quote => paren_depth += 1,
            ')' if !in_backtick && !in_double_quote => paren_depth = paren_depth.saturating_sub(1),
            '[' if !in_backtick && !in_double_quote => bracket_depth += 1,
            ']' if !in_backtick && !in_double_quote => {
                bracket_depth = bracket_depth.saturating_sub(1);
            }
            '<' if !in_backtick && !in_double_quote => angle_depth += 1,
            '>' if !in_backtick && !in_double_quote => angle_depth = angle_depth.saturating_sub(1),
            ' ' if !in_backtick
                && !in_double_quote
                && paren_depth == 0
                && bracket_depth == 0
                && angle_depth == 0
                && lowered[idx..].starts_with(" and ") =>
            {
                return Some(idx);
            }
            _ => {}
        }
    }

    None
}

fn ends_with_dangling_word(segment: &str) -> bool {
    segment
        .split_whitespace()
        .last()
        .map(|word| {
            let clean = word
                .trim_matches(|ch: char| !ch.is_alphanumeric())
                .to_ascii_lowercase();
            DANGLING_ENDINGS.contains(&clean.as_str())
        })
        .unwrap_or(false)
}

fn extract_question_lead(first_clause: &str) -> Option<String> {
    let words: Vec<&str> = first_clause
        .split_whitespace()
        .collect();
    if words.len() < 3 {
        return None;
    }

    let first = words[0].to_ascii_lowercase();
    let second = words[1].to_ascii_lowercase();
    if !QUESTION_STARTERS.contains(&first.as_str()) || !AUX_VERBS.contains(&second.as_str()) {
        return None;
    }

    let mut lead_len = 2;
    if words.len() > 3 {
        let third = words[2].to_ascii_lowercase();
        if SUBJECT_PRONOUNS.contains(&third.as_str()) {
            lead_len = 3;
        }
    }

    Some(words[..lead_len].join(" "))
}

fn starts_with_question(segment: &str) -> bool {
    let Some(first) = segment
        .split_whitespace()
        .next()
    else {
        return false;
    };
    let clean = first
        .trim_matches(|ch: char| !ch.is_alphanumeric())
        .to_ascii_lowercase();
    QUESTION_STARTERS.contains(&clean.as_str())
}

fn strip_leading_conjunction(segment: &str) -> &str {
    let lower = segment.to_ascii_lowercase();
    if lower.starts_with("and ") {
        segment[4..].trim()
    } else if lower.starts_with("or ") {
        segment[3..].trim()
    } else {
        segment
    }
}

fn has_orphan_reference(segment: &str) -> bool {
    let words: Vec<String> = segment
        .split_whitespace()
        .map(|word| {
            word.trim_matches(|ch: char| !ch.is_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|word| !word.is_empty())
        .collect();

    for word in &words {
        if ORPHAN_PRONOUNS.contains(&word.as_str()) {
            return true;
        }
    }
    for pair in words.windows(2) {
        if ORPHAN_DEMONSTRATIVES.contains(&pair[0].as_str()) {
            return true;
        }
    }
    false
}

fn looks_like_list_item(segment: &str) -> bool {
    let words: Vec<&str> = segment
        .split_whitespace()
        .collect();
    if words.len() < 3 {
        return true;
    }
    let first = words[0];
    if first.starts_with('-') || first.starts_with('`') || first.starts_with('"') {
        return true;
    }
    false
}

fn combine_clause(prefix: Option<&str>, lead: &str, body: &str) -> String {
    let mut parts = Vec::with_capacity(3);
    if let Some(prefix) = prefix {
        parts.push(prefix);
    }
    if !lead.is_empty() {
        parts.push(lead);
    }
    parts.push(body);
    parts.join(" ")
}

fn content_term_count(text: &str) -> usize {
    tokenize_simple(text)
        .into_iter()
        .filter(|term| !is_function_word(term))
        .collect::<HashSet<_>>()
        .len()
}

fn normalize_dedup_key(text: &str) -> String {
    tokenize_simple(text).join(" ")
}
