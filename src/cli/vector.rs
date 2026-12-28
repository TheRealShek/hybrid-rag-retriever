use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context, anyhow};
use hrr::{EmbeddingError, QwenPassageEncoder, VectorIndex};

use super::args::{DeviceChoice, VectorOptions};
use super::{CliExit, validate_query};

pub(super) fn encoder(device: Option<DeviceChoice>) -> Result<QwenPassageEncoder, CliExit> {
    let model = std::env::var_os("HRR_QWEN_MODEL")
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            CliExit::invalid(anyhow!("set HRR_QWEN_MODEL to the pinned Qwen3 ONNX model"))
        })?;
    let mut encoder = QwenPassageEncoder::with_device(
        Path::new(&model),
        device
            .unwrap_or_default()
            .into(),
    )
    .context("loading Qwen3 encoder")?;
    warn_fallback(&mut encoder);
    Ok(encoder)
}

pub(super) fn warn_fallback(encoder: &mut QwenPassageEncoder) {
    if let Some(warning) = encoder.take_fallback_warning() {
        eprintln!("hrr: warning: {warning}");
    }
}

pub(crate) fn build(
    data_dir: &Path,
    options: VectorOptions,
    batch_size: u8,
    json: bool,
) -> Result<ExitCode, CliExit> {
    let snapshot = options
        .snapshot
        .unwrap_or_else(|| data_dir.join("vectors"));
    let mut encoder = encoder(options.device)?;
    let batch_size =
        NonZeroUsize::new(usize::from(batch_size)).context("vector batch size must be positive")?;
    let built = VectorIndex::build_from_sqlite_with_batch_size(
        data_dir,
        &snapshot,
        &mut encoder,
        batch_size,
    );
    warn_fallback(&mut encoder);
    built.with_context(|| format!("building vector snapshot at {}", snapshot.display()))?;
    let device = encoder.device();

    let mut output = io::stdout().lock();
    if json {
        writeln!(
            output,
            "{}",
            serde_json::json!({"snapshot": snapshot.to_string_lossy(), "device": device})
        )
    } else {
        writeln!(
            output,
            "Built vector snapshot at {} (embedding device: {device})",
            snapshot.display()
        )
    }
    .context("writing build report")?;
    output
        .flush()
        .context("flushing build report")?;
    Ok(ExitCode::SUCCESS)
}

pub(crate) struct SearchOutput {
    pub(crate) explain: bool,
    pub(crate) json: bool,
}

pub(crate) fn search(
    data_dir: &Path,
    options: VectorOptions,
    query: &str,
    tenant: &str,
    sources: &[String],
    limit: usize,
    format: SearchOutput,
) -> Result<ExitCode, CliExit> {
    validate_query(query)?;
    let index = open_snapshot(data_dir, options.snapshot)?;
    let mut encoder = encoder(options.device)?;

    let embedding_start = Instant::now();
    let query = embed_query(&mut encoder, query)?;
    let device = encoder.device();
    let embedding_ms = embedding_start
        .elapsed()
        .as_secs_f64()
        * 1000.0;

    let sources: Vec<_> = sources
        .iter()
        .map(String::as_str)
        .collect();
    let search_start = Instant::now();
    let mut hits = index
        .search(&query, tenant, &sources)
        .context("scoring vectors")?;
    hits.truncate(limit);
    let vector_ms = search_start
        .elapsed()
        .as_secs_f64()
        * 1000.0;
    if format.explain {
        let details = index
            .load_corpus_details(data_dir, &hits)
            .context("loading vector passages for explain")?;
        write_explained_results(
            &hits,
            &details,
            SearchTimings {
                embedding_ms,
                vector_ms,
            },
            device,
            format.json,
        )
        .context("writing vector search results")?;
        return Ok(ExitCode::SUCCESS);
    }

    let passages = index
        .load_corpus_passages(data_dir, &hits)
        .context("loading vector passages")?;

    write_results(&hits, passages, device, format.json).context("writing vector search results")?;
    Ok(ExitCode::SUCCESS)
}

pub(super) fn open_snapshot(
    data_dir: &Path,
    snapshot: Option<PathBuf>,
) -> Result<VectorIndex, CliExit> {
    let snapshot = snapshot.unwrap_or_else(|| data_dir.join("vectors"));
    Ok(VectorIndex::open(&snapshot).with_context(|| {
        format!(
            "opening vector snapshot at {}; use hrr build-vectors to create one",
            snapshot.display()
        )
    })?)
}

pub(super) fn embed_query(
    encoder: &mut QwenPassageEncoder,
    query: &str,
) -> Result<[f32; hrr::EMBEDDING_DIMENSIONS], CliExit> {
    let result = encoder.embed_query(query);
    warn_fallback(encoder);
    result.map_err(|error| {
        if matches!(error, EmbeddingError::InputTooLong { .. }) {
            CliExit::invalid(error.into())
        } else {
            CliExit::operational(error.into())
        }
    })
}

struct SearchTimings {
    embedding_ms: f64,
    vector_ms: f64,
}

fn write_results(
    hits: &[hrr::VectorHit<'_>],
    passages: Vec<String>,
    device: &str,
    json: bool,
) -> io::Result<()> {
    let mut output = io::stdout().lock();
    if json {
        let results: Vec<_> = hits
            .iter()
            .zip(passages)
            .map(|(hit, text)| {
                let location = hit.occurrence;
                serde_json::json!({
                    "source": location.source_id,
                    "path": location.relative_path,
                    "revision": blake3::Hash::from_bytes(location.revision).to_hex().to_string(),
                    "start_byte": location.start_byte,
                    "end_byte": location.end_byte,
                    "score": hit.score,
                    "text": text,
                })
            })
            .collect();
        let payload = serde_json::json!({"results": results, "device": device});
        serde_json::to_writer_pretty(&mut output, &payload).map_err(io::Error::other)?;
        writeln!(output)?;
    } else {
        if hits.is_empty() {
            writeln!(output, "No matches.")?;
        }
        for (rank, (hit, text)) in hits
            .iter()
            .zip(passages)
            .enumerate()
        {
            let location = hit.occurrence;
            writeln!(
                output,
                "[{}] {} / {} [{}..{}] (score {:.4})\n{text}\n",
                rank + 1,
                location.source_id,
                location.relative_path,
                location.start_byte,
                location.end_byte,
                hit.score,
            )?;
        }
        writeln!(output, "Embedding device: {device}")?;
    }
    output.flush()
}

fn write_explained_results(
    hits: &[hrr::VectorHit<'_>],
    details: &[hrr::VectorPassageDetail],
    timings: SearchTimings,
    device: &str,
    json: bool,
) -> io::Result<()> {
    let mut output = io::stdout().lock();
    let top_score = hits
        .first()
        .map(|hit| hit.score);

    if json {
        let results: Vec<_> = hits
            .iter()
            .zip(details)
            .map(|(hit, detail)| {
                let location = hit.occurrence;
                let gap_from_top = top_score.map_or(0.0, |top| top - hit.score);
                let byte_len = location
                    .end_byte
                    .saturating_sub(location.start_byte);
                serde_json::json!({
                    "source": location.source_id,
                    "path": location.relative_path,
                    "revision": blake3::Hash::from_bytes(location.revision).to_hex().to_string(),
                    "start_byte": location.start_byte,
                    "end_byte": location.end_byte,
                    "score": hit.score,
                    "text": detail.text,
                    "explain": {
                        "similarity": hit.score,
                        "matched_question": hit.matched_question,
                        "gap_from_top": gap_from_top,
                        "heading_path_json": detail.heading_path_json,
                        "context_prefix": detail.context_prefix,
                        "code_language": detail.code_language,
                        "token_count": detail.token_count,
                        "byte_len": byte_len,
                    },
                })
            })
            .collect();
        let payload = serde_json::json!({
            "results": results,
            "device": device,
            "embedding_ms": timings.embedding_ms,
            "vector_ms": timings.vector_ms,
        });
        serde_json::to_writer_pretty(&mut output, &payload).map_err(io::Error::other)?;
        writeln!(output)?;
        return output.flush();
    }

    if hits.is_empty() {
        writeln!(output, "No matches.\n")?;
    }

    for (rank, (hit, detail)) in hits
        .iter()
        .zip(details)
        .enumerate()
    {
        let location = hit.occurrence;
        let gap_from_top = top_score.map_or(0.0, |top| top - hit.score);
        let byte_len = location
            .end_byte
            .saturating_sub(location.start_byte);
        let context = if detail
            .context_prefix
            .is_empty()
        {
            "(none)"
        } else {
            &detail.context_prefix
        };
        writeln!(
            output,
            "[{}] {} / {} [{}..{}] (score {:.4})",
            rank + 1,
            location.source_id,
            location.relative_path,
            location.start_byte,
            location.end_byte,
            hit.score,
        )?;
        if let Some(question) = hit.matched_question {
            writeln!(output, "    matched question: {question}")?;
        }
        writeln!(output, "    headings: {}", detail.heading_path_json)?;
        writeln!(output, "    context: {context}")?;
        if let Some(language) = &detail.code_language {
            writeln!(
                output,
                "    tokens: {} | bytes: {byte_len} | code: {language} | gap_from_top: {gap_from_top:.4}\n",
                detail.token_count
            )?;
        } else {
            writeln!(
                output,
                "    tokens: {} | bytes: {byte_len} | gap_from_top: {gap_from_top:.4}\n",
                detail.token_count
            )?;
        }
        writeln!(output, "{}\n", detail.text)?;
    }

    writeln!(
        output,
        "Timings\n  embedding_ms: {:.2}\n  vector_ms: {:.2}",
        timings.embedding_ms, timings.vector_ms
    )?;
    writeln!(output, "Embedding device: {device}")?;
    output.flush()
}
