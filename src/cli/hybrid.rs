use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::Context;
use hrr::{
    ChunkLocation, DEFAULT_CONTEXT_BUDGET, HybridError, HybridSearch, KeywordError, KeywordIndex,
    PackedContext, search_hybrid,
};

use super::args::{DeviceChoice, HybridOptions, VectorOptions};
use super::vector::{SearchOutput, embed_query, encoder, open_snapshot};
use super::{CliExit, validate_query};

pub(super) fn reranker(
    options: &HybridOptions,
    device: Option<DeviceChoice>,
) -> Result<hrr::Nemotron, CliExit> {
    let root = std::env::var_os("XDG_DATA_HOME")
        .filter(|path| !path.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::home_dir().map(|home| home.join(".local/share")))
        .context("locating the Nemotron asset directory")?
        .join("hrr/models/llama-nemotron-rerank-1b-v2");
    let mut model = hrr::Nemotron::new(
        &root,
        device
            .unwrap_or_default()
            .into(),
    )
    .context("loading Nemotron (prepare assets with uv run scripts/setup-reranker.py)")?;
    if let Some(depth) = options
        .rerank_depth
        .and_then(|depth| std::num::NonZeroUsize::new(depth.into()))
    {
        model.set_depth(depth);
    }
    Ok(model)
}

pub(super) fn warn_fallback(model: &mut hrr::Nemotron) {
    if let Some(warning) = model.take_fallback_warning() {
        eprintln!("hrr: warning: {warning}");
    }
}

pub(crate) fn search(
    data_dir: &Path,
    vector: VectorOptions,
    query: &str,
    scope: (&str, &[String]),
    options: HybridOptions,
    limit: usize,
    format: SearchOutput,
) -> Result<ExitCode, CliExit> {
    validate_query(query)?;
    let fusion = options
        .fusion()
        .map_err(CliExit::invalid)?;
    let index = open_snapshot(data_dir, vector.snapshot)?;
    if !KeywordIndex::is_up_to_date(data_dir).context("checking keyword index")? {
        KeywordIndex::build_from_sqlite(data_dir).context("rebuilding keyword index")?;
    }
    let mut encoder = encoder(vector.device)?;

    let started = Instant::now();
    let query_vector = embed_query(&mut encoder, query)?;
    let embedding_time = started.elapsed();
    let (tenant, sources) = scope;
    let sources: Vec<_> = sources
        .iter()
        .map(String::as_str)
        .collect();
    let budget = options
        .budget
        .map_or(DEFAULT_CONTEXT_BUDGET, usize::from);
    let mut model = reranker(&options, vector.device)?;
    let results = search_hybrid(
        data_dir,
        &index,
        query,
        &query_vector,
        (tenant, &sources),
        fusion,
        &mut model,
    )
    .map_err(|error| match error {
        HybridError::Keyword(KeywordError::InvalidInput(_)) => CliExit::invalid(error.into()),
        error => CliExit::operational(error.into()),
    })?;

    warn_fallback(&mut model);

    let packed = results
        .pack(limit, budget)
        .context("packing hybrid passages")?;
    write_results(
        &results,
        &packed,
        budget,
        format,
        embedding_time,
        (encoder.device(), &model),
        fusion,
    )
    .context("writing hybrid search results")?;
    Ok(ExitCode::SUCCESS)
}

fn write_results(
    results: &HybridSearch,
    packed: &PackedContext<'_>,
    budget: usize,
    format: SearchOutput,
    embedding_time: Duration,
    (device, model): (&str, &hrr::Nemotron),
    fusion: hrr::Fusion,
) -> io::Result<()> {
    let count = model
        .depth()
        .min(
            results
                .passages
                .len(),
        );
    let weights = fusion.weights();
    let mut output = io::stdout().lock();
    let ms = |duration: Duration| duration.as_secs_f64() * 1000.0;
    if format.json {
        let items: Vec<_> = packed
            .passages
            .iter()
            .map(|item| {
                let passage = item.passage;
                let hit = &passage.hit;
                let location = &hit.location;
                let mut result = serde_json::json!({
                    "source": location.source_id,
                    "path": location.relative_path,
                    "revision": blake3::Hash::from_bytes(location.revision).to_hex().to_string(),
                    "start_byte": location.start_byte,
                    "end_byte": location.end_byte,
                    "score": passage.score(),
                    "bm25_rank": hit.bm25_rank,
                    "vector_rank": hit.vector_rank,
                    "text": passage.text,
                    "token_count": item.token_count,
                    "citations": item.citations.iter().map(|citation| citation_json(citation)).collect::<Vec<_>>(),
                });
                if let Some(score) = passage.rerank_score {
                    result["rerank_score"] = score.into();
                    result["fusion_score"] = hit.score.into();
                }
                result
            })
            .collect();
        let mut payload = if format.explain {
            serde_json::json!({
                "results": items,
                "device": device,
                "context": packed.context,
                "token_count": packed.token_count,
                "budget": budget,
                "fusion": fusion.name(),
                "alpha": fusion.alpha(),
                "bm25_weight": weights.0,
                "vector_weight": weights.1,
                "embedding_ms": ms(embedding_time),
                "keyword_ms": ms(results.keyword_time),
                "vector_ms": ms(results.vector_time),
                "fusion_ms": ms(results.fusion_time),
            })
        } else {
            serde_json::json!({"results": items, "device": device, "context": packed.context, "token_count": packed.token_count})
        };
        payload["reranker"] = serde_json::json!({
            "model": "nvidia/llama-nemotron-rerank-1b-v2",
            "device": model.device(),
            "depth": model.depth(),
            "count": count,
            "ms": ms(results.rerank_time)
        });
        serde_json::to_writer_pretty(&mut output, &payload).map_err(io::Error::other)?;
        writeln!(output)?;
        return output.flush();
    }

    if packed
        .passages
        .is_empty()
    {
        let message = if results
            .passages
            .is_empty()
        {
            "No matches."
        } else {
            "No passages fit the token budget."
        };
        writeln!(output, "{message}\n")?;
    }
    let rank_text =
        |rank: Option<usize>| rank.map_or_else(|| "n/a".to_owned(), |rank| rank.to_string());
    for (rank, item) in packed
        .passages
        .iter()
        .enumerate()
    {
        let passage = item.passage;
        let hit = &passage.hit;
        let location = &hit.location;
        writeln!(
            output,
            "[{}] {} / {} [{}..{}] (score {:.4})",
            rank + 1,
            location.source_id,
            location.relative_path,
            location.start_byte,
            location.end_byte,
            passage.score(),
        )?;
        for citation in item
            .citations
            .iter()
            .skip(1)
        {
            writeln!(
                output,
                "    Also in {} / {} [{}..{}]",
                citation.source_id, citation.relative_path, citation.start_byte, citation.end_byte,
            )?;
        }
        if format.explain {
            if passage
                .rerank_score
                .is_some()
            {
                writeln!(output, "    Fusion score: {:.4}", hit.score)?;
            }
            writeln!(
                output,
                "    BM25 rank: {}\n    Vector rank: {}\n    Passage tokens: {}\n",
                rank_text(hit.bm25_rank),
                rank_text(hit.vector_rank),
                item.token_count
            )?;
        }
        writeln!(output, "{}\n", passage.text)?;
    }

    writeln!(
        output,
        "Nemotron: {count} passages on {} in {:.2} ms",
        model.device(),
        ms(results.rerank_time)
    )?;
    writeln!(output, "Embedding device: {device}")?;
    writeln!(output, "Context tokens: {} / {budget}", packed.token_count)?;
    if format.explain {
        writeln!(
            output,
            "Fusion: {}\nWeights\n  bm25: {}\n  vector: {}\n",
            fusion.name(),
            weights.0,
            weights.1
        )?;
        writeln!(
            output,
            "Timings\n  embedding_ms: {:.2}\n  keyword_ms: {:.2}\n  vector_ms: {:.2}\n  fusion_ms: {:.2}",
            ms(embedding_time),
            ms(results.keyword_time),
            ms(results.vector_time),
            ms(results.fusion_time)
        )?;
    }
    output.flush()
}

fn citation_json(location: &ChunkLocation) -> serde_json::Value {
    serde_json::json!({
        "source": location.source_id,
        "path": location.relative_path,
        "revision": blake3::Hash::from_bytes(location.revision).to_hex().to_string(),
        "start_byte": location.start_byte,
        "end_byte": location.end_byte,
    })
}
