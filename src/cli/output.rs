use std::collections::HashSet;
use std::io::{self, Write};
use std::time::Duration;

use hrr::{
    EvalReport, IngestReport, KeywordHit, KeywordPassageContext, KeywordSearchExplanation,
    KeywordTermExplanation, tokenize_simple,
};

pub(super) fn write_eval_report(report: &EvalReport, json: bool) -> io::Result<()> {
    let mut output = io::stdout().lock();
    if json {
        return write_eval_json(&mut output, report);
    }

    write_eval_text(&mut output, report)?;
    output.flush()
}

#[cfg(feature = "embeddings")]
pub(super) fn write_vector_eval_report(
    report: &hrr::VectorEvalReport,
    json: bool,
) -> io::Result<()> {
    let mut output = io::stdout().lock();
    if json {
        return write_eval_json(&mut output, report);
    }

    write_eval_text(&mut output, &report.report)?;
    writeln!(
        output,
        "  Vector model={} device={}",
        report
            .vector
            .model,
        report
            .vector
            .device
    )?;
    output.flush()
}

#[cfg(feature = "embeddings")]
pub(super) fn write_hybrid_eval_report(
    report: &hrr::HybridEvalReport,
    json: bool,
) -> io::Result<()> {
    let mut output = io::stdout().lock();
    if json {
        return write_eval_json(&mut output, report);
    }

    let eval = &report
        .retrieval
        .report;
    let model = &report.reranker;
    writeln!(
        output,
        "Reranker={} depth={} device={} total_ms={:.2}",
        model.model, model.depth, model.device, model.total_ms
    )?;

    let hybrid = &report.hybrid;
    write_eval_text(&mut output, eval)?;
    let vector = &report
        .retrieval
        .vector;
    writeln!(
        output,
        "  Vector model={} device={}",
        vector.model, vector.device
    )?;
    writeln!(
        output,
        "\nHybrid packing budget={} fusion={} bm25_weight={} vector_weight={}",
        hybrid.budget, hybrid.fusion, hybrid.bm25_weight, hybrid.vector_weight,
    )?;
    write_eval_mode(&mut output, &hybrid.packed, eval.result_limit)?;
    writeln!(
        output,
        "  Evidence spans lost={} gained={}",
        hybrid.lost_spans, hybrid.gained_spans
    )?;
    output.flush()
}

fn write_eval_json(output: &mut impl Write, report: &impl serde::Serialize) -> io::Result<()> {
    serde_json::to_writer_pretty(&mut *output, report).map_err(io::Error::other)?;
    writeln!(output)?;
    output.flush()
}

fn write_eval_text(output: &mut impl Write, report: &EvalReport) -> io::Result<()> {
    writeln!(
        output,
        "Eval split={} result_limit={} candidate_limit={}",
        report.split, report.result_limit, report.candidate_limit
    )?;

    for mode in &report.modes {
        write_eval_mode(output, mode, report.result_limit)?;
    }
    Ok(())
}

fn write_eval_mode(
    output: &mut impl Write,
    mode: &hrr::ModeReport,
    result_limit: usize,
) -> io::Result<()> {
    if mode.status != "ok" {
        return writeln!(output, "  mode={}: {}", mode.mode, mode.status);
    }
    writeln!(
        output,
        "  mode={}: questions={} answerable={} ndcg_denom={} (excluded={}) unanswerable={} (returned={})",
        mode.mode,
        mode.question_count,
        mode.answerable_count,
        mode.ndcg_denominator,
        mode.ndcg_excluded_zero_ideal,
        mode.unanswerable_count,
        mode.unanswerable_returned
    )?;
    writeln!(
        output,
        "    Recall@{}={:.4}  Hit@{}={:.4}  MRR={:.4}  nDCG@{}={:.4}  duplicates={}",
        result_limit,
        mode.mean_recall_at_k,
        result_limit,
        mode.mean_hit_at_k,
        mode.mean_mrr,
        result_limit,
        mode.mean_ndcg_at_k,
        mode.total_duplicate_slots
    )?;

    // Categories without answerable questions have no scores.
    for (category, summary) in &mode.by_category {
        if let (Some(recall), Some(hit), Some(mrr)) = (
            summary.mean_recall_at_k,
            summary.mean_hit_at_k,
            summary.mean_mrr,
        ) {
            let ndcg = summary
                .mean_ndcg_at_k
                .map_or_else(|| "n/a".to_owned(), |value| format!("{value:.4}"));
            writeln!(
                output,
                "    [{category}] n={}  R={recall:.4}  H={hit:.4}  MRR={mrr:.4}  nDCG={ndcg}",
                summary.count
            )?;
        } else {
            writeln!(
                output,
                "    [{category}] n={}  (unanswerable)",
                summary.count
            )?;
        }
    }
    Ok(())
}

pub(super) fn write_search_results(
    hits: &[KeywordHit],
    passages: &[String],
    json: bool,
) -> io::Result<()> {
    let mut output = io::stdout().lock();

    // Return after writing the machine-readable report.
    if json {
        let items: Vec<_> = hits
            .iter()
            .zip(passages)
            .map(|(hit, passage)| {
                serde_json::json!({
                    "source": hit.source_id,
                    "path": hit.relative_path,
                    "revision": blake3::Hash::from_bytes(hit.revision).to_hex().to_string(),
                    "start_byte": hit.start_byte,
                    "end_byte": hit.end_byte,
                    "heading_path_json": hit.heading_path_json,
                    "token_count": hit.token_count,
                    "score": hit.score,
                    "text": passage,
                })
            })
            .collect();
        let payload = serde_json::json!({ "results": items });
        serde_json::to_writer_pretty(&mut output, &payload).map_err(io::Error::other)?;
        writeln!(output)?;
        return output.flush();
    }

    if hits.is_empty() {
        writeln!(output, "No matches.")?;
        return output.flush();
    }

    // Pair ranked hits with the original passage text.
    for (index, (hit, passage)) in hits
        .iter()
        .zip(passages)
        .enumerate()
    {
        writeln!(
            output,
            "[{}] {} / {} [{}..{}] (score {:.4})",
            index + 1,
            hit.source_id,
            hit.relative_path,
            hit.start_byte,
            hit.end_byte,
            hit.score
        )?;
        writeln!(output, "{passage}\n")?;
    }

    output.flush()
}

struct TermPresence {
    body: HashSet<String>,
    heading_context: HashSet<String>,
    code_language: HashSet<String>,
}

impl TermPresence {
    fn from_context(context: &KeywordPassageContext) -> Self {
        Self {
            body: tokenize_simple(&context.text)
                .into_iter()
                .collect(),
            heading_context: tokenize_simple(&context.heading_context)
                .into_iter()
                .collect(),
            code_language: context
                .code_language
                .as_deref()
                .map(|language| {
                    tokenize_simple(language)
                        .into_iter()
                        .collect()
                })
                .unwrap_or_default(),
        }
    }
}

pub(super) fn write_explained_search_results(
    explanation: &KeywordSearchExplanation,
    keyword_context_indexed: bool,
    contexts: &[KeywordPassageContext],
    json: bool,
    search_elapsed: Duration,
) -> io::Result<()> {
    let mut output = io::stdout().lock();
    let keyword_ms = search_elapsed.as_secs_f64() * 1000.0;

    if json {
        let items: Vec<_> = explanation
            .hits
            .iter()
            .zip(contexts)
            .map(|(entry, context)| {
                let hit = &entry.hit;
                let presence = TermPresence::from_context(context);
                let matched_terms: Vec<_> = entry
                    .matched_terms
                    .iter()
                    .map(|term| {
                        serde_json::json!({
                            "term": term.term,
                            "contribution": term.contribution,
                            "index_text_score": term.index_text_score,
                            "search_label_score": term.search_label_score,
                            "in_body": term.index_text_score > 0.0 && presence.body.contains(&term.term),
                            "in_heading_context": term.index_text_score > 0.0 && presence.heading_context.contains(&term.term),
                            "in_code_language": term.index_text_score > 0.0 && presence.code_language.contains(&term.term),
                        })
                    })
                    .collect();
                let term_score_sum: f32 = entry
                    .matched_terms
                    .iter()
                    .map(|term| term.contribution)
                    .sum();
                serde_json::json!({
                    "source": hit.source_id,
                    "path": hit.relative_path,
                    "revision": blake3::Hash::from_bytes(hit.revision).to_hex().to_string(),
                    "start_byte": hit.start_byte,
                    "end_byte": hit.end_byte,
                    "heading_path_json": hit.heading_path_json,
                    "token_count": hit.token_count,
                    "score": hit.score,
                    "text": context.text,
                    "explain": {
                        "matched_terms": matched_terms,
                        "absent_terms": entry.absent_terms,
                        "keyword_context_indexed": keyword_context_indexed,
                        "has_search_label": context.has_search_label,
                        "term_score_sum": term_score_sum,
                    },
                })
            })
            .collect();
        let payload = serde_json::json!({
            "results": items,
            "keyword_ms": keyword_ms,
            "query_terms": explanation.analyzed_terms,
            "search_label_weight": explanation.search_label_weight,
        });
        serde_json::to_writer_pretty(&mut output, &payload).map_err(io::Error::other)?;
        writeln!(output)?;
        return output.flush();
    }

    if explanation
        .hits
        .is_empty()
    {
        writeln!(output, "No matches.")?;
        writeln!(output, "\nTimings\n  keyword_ms: {keyword_ms:.2}")?;
        writeln!(
            output,
            "Analyzed query terms: {}",
            explanation
                .analyzed_terms
                .join(", ")
        )?;
        return output.flush();
    }

    for (index, (entry, context)) in explanation
        .hits
        .iter()
        .zip(contexts)
        .enumerate()
    {
        let hit = &entry.hit;
        let presence = TermPresence::from_context(context);
        let matched = entry
            .matched_terms
            .iter()
            .map(|term| format_matched_term(term, &presence))
            .collect::<Vec<_>>()
            .join(", ");
        let absent = if entry
            .absent_terms
            .is_empty()
        {
            "(none)".to_owned()
        } else {
            entry
                .absent_terms
                .join(", ")
        };

        writeln!(
            output,
            "[{}] {} / {} [{}..{}] (score {:.4})",
            index + 1,
            hit.source_id,
            hit.relative_path,
            hit.start_byte,
            hit.end_byte,
            hit.score
        )?;
        writeln!(output, "    headings: {}", hit.heading_path_json)?;
        writeln!(output, "    tokens: {}", hit.token_count)?;
        if !keyword_context_indexed {
            writeln!(output, "    context_indexed: false")?;
        }
        writeln!(output, "    matched: {matched}")?;
        writeln!(output, "    absent: {absent}\n")?;
        writeln!(output, "{}\n", context.text)?;
    }

    writeln!(
        output,
        "Analyzed query terms: {}",
        explanation
            .analyzed_terms
            .join(", ")
    )?;
    writeln!(output, "\nTimings\n  keyword_ms: {keyword_ms:.2}")?;
    output.flush()
}

fn format_matched_term(term: &KeywordTermExplanation, presence: &TermPresence) -> String {
    let mut parts = Vec::with_capacity(2);
    if term.index_text_score > 0.0 {
        let mut sources = Vec::with_capacity(3);
        if presence
            .body
            .contains(&term.term)
        {
            sources.push("body");
        }
        if presence
            .heading_context
            .contains(&term.term)
        {
            sources.push("context");
        }
        if presence
            .code_language
            .contains(&term.term)
        {
            sources.push("code_lang");
        }
        let source_label = if sources.is_empty() {
            "index_text".to_owned()
        } else {
            sources.join("+")
        };
        if term.search_label_score > 0.0 {
            parts.push(format!(
                "index_text +{:.4} [{source_label}]",
                term.index_text_score
            ));
        } else {
            parts.push(source_label);
        }
    }
    if term.search_label_score > 0.0 {
        if term.index_text_score > 0.0 {
            parts.push(format!("label +{:.4}", term.search_label_score));
        } else {
            parts.push("label only".to_owned());
        }
    }

    format!(
        "{} (+{:.4}; {})",
        term.term,
        term.contribution,
        parts.join(", ")
    )
}

pub(super) fn write_report(report: &IngestReport, json: bool) -> io::Result<()> {
    // Send diagnostics to stderr in both output formats.
    for failure in &report.failures {
        eprintln!("hrr: {:?}: {}", failure.relative_path, failure.error);
    }

    let mut output = io::stdout().lock();

    // Return after writing the machine-readable report.
    if json {
        let failures: Vec<_> = report
            .failures
            .iter()
            .map(|failure| {
                serde_json::json!({
                    "path": failure.relative_path,
                    "error": failure.error.to_string(),
                })
            })
            .collect();
        let payload = serde_json::json!({
            "added": report.added,
            "updated": report.updated,
            "unchanged": report.unchanged,
            "deleted": 0,
            "failed": report.failures.len(),
            "chunks": report.chunks_written,
            "failures": failures,
        });
        serde_json::to_writer_pretty(&mut output, &payload).map_err(io::Error::other)?;
        writeln!(output)?;
        return output.flush();
    }

    // Keep the text summary on one line.
    writeln!(
        output,
        "Added {}, updated {}, unchanged {}, deleted 0, failed {}, chunks {}",
        report.added,
        report.updated,
        report.unchanged,
        report
            .failures
            .len(),
        report.chunks_written
    )?;
    output.flush()
}
