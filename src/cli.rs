use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::Context;
use clap::{Parser, Subcommand, ValueEnum};
use hrr::{
    Chunker, DEFAULT_MAX_TOKENS, DEFAULT_TOKENIZER_BLAKE3, DEFAULT_TOKENIZER_PATH, EvalConfig,
    EvalError, EvalReport, IngestError, IngestReport, KeywordError, KeywordHit, KeywordIndex,
    ingest_with_chunker, run_eval,
};

#[derive(Parser)]
#[command(about = "Retrieve passages from local documentation.")]
struct Cli {
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Import Markdown and plain text from a source directory.
    Ingest {
        root: PathBuf,
        #[arg(long, value_parser = nonblank_id)]
        tenant: String,
        #[arg(long, value_parser = nonblank_id)]
        source: String,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
    },
    /// Search indexed passages within one tenant (BM25 keyword search).
    Search {
        query: String,
        #[arg(long, value_parser = nonblank_id)]
        tenant: String,
        #[arg(long = "source", value_parser = nonblank_id)]
        sources: Vec<String>,
        #[arg(long, value_enum, default_value_t = SearchMode::Bm25)]
        mode: SearchMode,
        #[arg(long, default_value_t = 5, value_parser = parse_limit)]
        limit: usize,
        #[arg(long)]
        explain: bool,
    },
    /// Evaluate retrieval quality from a TOML experiment config.
    Eval {
        #[arg(long)]
        config: PathBuf,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum SearchMode {
    Bm25,
}

struct CliExit {
    code: ExitCode,
    error: anyhow::Error,
}

impl CliExit {
    fn operational(error: anyhow::Error) -> Self {
        Self {
            code: ExitCode::FAILURE,
            error,
        }
    }

    fn invalid(error: anyhow::Error) -> Self {
        Self {
            code: ExitCode::from(2),
            error,
        }
    }
}

impl From<anyhow::Error> for CliExit {
    fn from(error: anyhow::Error) -> Self {
        Self::operational(error)
    }
}

pub(crate) fn run() -> ExitCode {
    let cli = Cli::parse();
    let default_data_dir = PathBuf::from(".hrr");
    let result = match cli.command {
        Command::Ingest {
            root,
            tenant,
            source,
            tokenizer,
        } => {
            let data_dir = cli
                .data_dir
                .as_deref()
                .unwrap_or(&default_data_dir);
            run_ingest(data_dir, &root, &tenant, &source, tokenizer, cli.json)
        }
        Command::Search {
            query,
            tenant,
            sources,
            mode: SearchMode::Bm25,
            limit,
            explain,
        } => {
            let data_dir = cli
                .data_dir
                .as_deref()
                .unwrap_or(&default_data_dir);
            run_search(
                data_dir, &query, &tenant, &sources, limit, explain, cli.json,
            )
        }
        Command::Eval { config } => run_eval_cmd(
            &config,
            cli.data_dir
                .as_deref(),
            cli.json,
        ),
    };

    match result {
        Ok(code) => code,
        Err(exit) => {
            eprintln!("hrr: {:#}", exit.error);
            exit.code
        }
    }
}

fn run_ingest(
    data_dir: &Path,
    root: &Path,
    tenant: &str,
    source: &str,
    tokenizer: Option<PathBuf>,
    json: bool,
) -> Result<ExitCode, CliExit> {
    let chunker = match tokenizer {
        Some(path) => Chunker::from_file(&path, DEFAULT_MAX_TOKENS),
        None => Chunker::from_pinned_file(
            Path::new(DEFAULT_TOKENIZER_PATH),
            DEFAULT_TOKENIZER_BLAKE3,
            DEFAULT_MAX_TOKENS,
        ),
    }
    .context("loading tokenizer")?;

    let report =
        ingest_with_chunker(root, tenant, source, data_dir, &chunker).map_err(|error| {
            if matches!(error, IngestError::InvalidInput(_)) {
                CliExit::invalid(error.into())
            } else {
                CliExit::operational(error.into())
            }
        })?;

    // Match `ingest.rs`: when every file failed, SQLite rolled back (and a fresh data dir
    // has no schema yet), so skip index inspection and still emit the failure report.
    let committed = report
        .failures
        .is_empty()
        || report.added + report.updated + report.unchanged > 0;
    if committed {
        // Check the stored SQLite fingerprint so unchanged retries after a failed rebuild
        // still detect and refresh a stale keyword index.
        let index_current =
            KeywordIndex::is_up_to_date(data_dir).context("checking keyword index")?;
        if !index_current {
            KeywordIndex::build_from_sqlite(data_dir).context("rebuilding keyword index")?;
        }
    }

    write_report(&report, json).context("writing import report")?;

    Ok(
        if report
            .failures
            .is_empty()
        {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(3)
        },
    )
}

fn run_search(
    data_dir: &Path,
    query: &str,
    tenant: &str,
    sources: &[String],
    limit: usize,
    explain: bool,
    json: bool,
) -> Result<ExitCode, CliExit> {
    if query
        .trim()
        .is_empty()
    {
        return Err(CliExit::invalid(anyhow::anyhow!("query must not be blank")));
    }

    let index = if KeywordIndex::is_up_to_date(data_dir).context("checking keyword index")? {
        KeywordIndex::open(data_dir).context("opening keyword index")?
    } else {
        eprintln!("hrr: building keyword index from SQLite...");
        KeywordIndex::build_from_sqlite(data_dir).context("building keyword index")?
    };

    let source_refs: Vec<&str> = sources
        .iter()
        .map(String::as_str)
        .collect();
    let scope = (!source_refs.is_empty()).then_some(source_refs.as_slice());

    let search_start = Instant::now();
    let hits = index
        .search(query, tenant, scope, limit)
        .map_err(|error| {
            if matches!(error, KeywordError::InvalidInput(_)) {
                CliExit::invalid(error.into())
            } else {
                CliExit::operational(error.into())
            }
        })?;
    let search_elapsed = search_start.elapsed();

    let passages = KeywordIndex::load_passages(data_dir, &hits).context("loading passages")?;
    write_search_results(&hits, &passages, explain, json, search_elapsed)
        .context("writing search results")?;

    Ok(ExitCode::SUCCESS)
}

fn run_eval_cmd(
    config_path: &Path,
    data_dir_override: Option<&Path>,
    json: bool,
) -> Result<ExitCode, CliExit> {
    let mut config = EvalConfig::from_file(config_path).map_err(|error| {
        if matches!(
            error,
            EvalError::InvalidInput(_) | EvalError::ConfigParse(_)
        ) {
            CliExit::invalid(error.into())
        } else {
            CliExit::operational(error.into())
        }
    })?;
    if let Some(override_dir) = data_dir_override {
        config.data_dir = override_dir.to_owned();
    }

    let report = run_eval(&config).map_err(|error| {
        if matches!(
            error,
            EvalError::InvalidInput(_)
                | EvalError::JsonLine { .. }
                | EvalError::Keyword(KeywordError::InvalidInput(_))
        ) {
            CliExit::invalid(error.into())
        } else {
            CliExit::operational(error.into())
        }
    })?;

    write_eval_report(&report, json).context("writing evaluation report")?;
    Ok(ExitCode::SUCCESS)
}

fn write_eval_report(report: &EvalReport, json: bool) -> io::Result<()> {
    let mut output = io::stdout().lock();
    if json {
        serde_json::to_writer_pretty(&mut output, report).map_err(io::Error::other)?;
        writeln!(output)?;
        return output.flush();
    }

    writeln!(
        output,
        "Eval split={} result_limit={} candidate_limit={}",
        report.split, report.result_limit, report.candidate_limit
    )?;
    for mode in &report.modes {
        if mode.status != "ok" {
            writeln!(output, "  mode={}: {}", mode.mode, mode.status)?;
            continue;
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
            report.result_limit,
            mode.mean_recall_at_k,
            report.result_limit,
            mode.mean_hit_at_k,
            mode.mean_mrr,
            report.result_limit,
            mode.mean_ndcg_at_k,
            mode.total_duplicate_slots
        )?;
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
    }
    output.flush()
}

fn write_search_results(
    hits: &[KeywordHit],
    passages: &[String],
    explain: bool,
    json: bool,
    search_elapsed: Duration,
) -> io::Result<()> {
    let mut output = io::stdout().lock();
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
        let payload = if explain {
            serde_json::json!({
                "results": items,
                "keyword_ms": search_elapsed.as_secs_f64() * 1000.0,
            })
        } else {
            serde_json::json!({ "results": items })
        };
        serde_json::to_writer_pretty(&mut output, &payload).map_err(io::Error::other)?;
        writeln!(output)?;
        return output.flush();
    }
    if hits.is_empty() {
        writeln!(output, "No matches.")?;
        if explain {
            writeln!(
                output,
                "keyword_ms: {:.2}",
                search_elapsed.as_secs_f64() * 1000.0
            )?;
        }
        return output.flush();
    }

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
        if explain {
            writeln!(
                output,
                "    headings: {} | tokens: {}",
                hit.heading_path_json, hit.token_count
            )?;
        }
        writeln!(output, "{passage}\n")?;
    }

    if explain {
        writeln!(
            output,
            "keyword_ms: {:.2}",
            search_elapsed.as_secs_f64() * 1000.0
        )?;
    }
    output.flush()
}

fn parse_limit(raw: &str) -> Result<usize, String> {
    let limit: usize = raw
        .parse()
        .map_err(|_| "limit must be an integer between 1 and 50".to_owned())?;
    if !(1..=50).contains(&limit) {
        return Err("limit must be between 1 and 50".to_owned());
    }

    Ok(limit)
}

fn write_report(report: &IngestReport, json: bool) -> io::Result<()> {
    for failure in &report.failures {
        eprintln!("hrr: {:?}: {}", failure.relative_path, failure.error);
    }

    let mut output = io::stdout().lock();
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

fn nonblank_id(value: &str) -> Result<String, &'static str> {
    if value
        .trim()
        .is_empty()
    {
        return Err("ID must contain a non-whitespace character");
    }

    Ok(value.to_owned())
}
