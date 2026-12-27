pub(super) mod args;
#[cfg(feature = "embeddings")]
pub(super) mod hybrid;
mod output;
#[cfg(feature = "embeddings")]
pub(super) mod vector;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use anyhow::Context;
use hrr::{
    Chunker, DEFAULT_TOKENIZER_BLAKE3, DEFAULT_TOKENIZER_PATH, EvalConfig, EvalError, IngestError,
    KeywordError, KeywordIndex, ingest_with_chunker, ingest_with_context_labels, run_eval,
};

pub(super) struct CliExit {
    pub(super) code: ExitCode,
    pub(super) error: anyhow::Error,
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

pub(super) struct IngestChunking {
    pub(super) tokenizer: Option<PathBuf>,
    pub(super) max_tokens: u16,
    pub(super) overlap_tokens: u16,
    pub(super) keyword_context: bool,
    pub(super) context_labels: Option<PathBuf>,
}

pub(super) fn run_ingest(
    data_dir: &Path,
    root: &Path,
    tenant: &str,
    source: &str,
    chunking: IngestChunking,
    json: bool,
) -> Result<ExitCode, CliExit> {
    let report = if let Some(path) = chunking.context_labels {
        ingest_with_context_labels(root, tenant, source, data_dir, &path)
    } else {
        let max_tokens = usize::from(chunking.max_tokens);
        let chunker = match chunking.tokenizer {
            Some(path) => Chunker::from_file(&path, max_tokens),
            None => Chunker::from_pinned_file(
                Path::new(DEFAULT_TOKENIZER_PATH),
                DEFAULT_TOKENIZER_BLAKE3,
                max_tokens,
            ),
        }
        .context("loading tokenizer")?
        .with_overlap_tokens(usize::from(chunking.overlap_tokens))
        .map_err(|error| CliExit::invalid(error.into()))?
        .with_keyword_context(chunking.keyword_context);
        ingest_with_chunker(root, tenant, source, data_dir, &chunker)
    }
    .map_err(|error| {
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

    // File failures still produce a report and exit status 3.
    output::write_report(&report, json).context("writing import report")?;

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

pub(super) fn run_search(
    data_dir: &Path,
    query: &str,
    tenant: &str,
    sources: &[String],
    limit: usize,
    explain: bool,
    json: bool,
) -> Result<ExitCode, CliExit> {
    validate_query(query)?;

    // Omitted sources include every source in the tenant.
    let source_refs: Vec<&str> = sources
        .iter()
        .map(String::as_str)
        .collect();
    let scope = (!source_refs.is_empty()).then_some(source_refs.as_slice());

    if explain {
        let index = if let Some(snapshot) =
            KeywordIndex::open_current_snapshot(data_dir).context("checking keyword index")?
        {
            snapshot
        } else {
            eprintln!("hrr: building keyword index from SQLite...");
            KeywordIndex::build_snapshot(data_dir).context("building keyword index")?
        };

        // Time ranking separately from passage loading and output.
        let search_start = Instant::now();
        let explanation = index
            .search_with_explain(query, tenant, scope, limit)
            .map_err(|error| {
                if matches!(error, KeywordError::InvalidInput(_)) {
                    CliExit::invalid(error.into())
                } else {
                    CliExit::operational(error.into())
                }
            })?;
        let search_elapsed = search_start.elapsed();
        let hits: Vec<_> = explanation
            .hits
            .iter()
            .map(|entry| &entry.hit)
            .collect();
        let (keyword_context_indexed, contexts) = index
            .load_explain_context(data_dir, &hits)
            .context("loading passages for explain")?;
        output::write_explained_search_results(
            &explanation,
            keyword_context_indexed,
            &contexts,
            json,
            search_elapsed,
        )
        .context("writing search results")?;
        return Ok(ExitCode::SUCCESS);
    }

    // Refresh the index on demand.
    let index = if KeywordIndex::is_up_to_date(data_dir).context("checking keyword index")? {
        KeywordIndex::open(data_dir).context("opening keyword index")?
    } else {
        eprintln!("hrr: building keyword index from SQLite...");
        KeywordIndex::build_from_sqlite(data_dir).context("building keyword index")?
    };

    let hits = index
        .search(query, tenant, scope, limit)
        .map_err(|error| {
            if matches!(error, KeywordError::InvalidInput(_)) {
                CliExit::invalid(error.into())
            } else {
                CliExit::operational(error.into())
            }
        })?;

    let passages = KeywordIndex::load_passages(data_dir, &hits).context("loading passages")?;
    output::write_search_results(&hits, &passages, json).context("writing search results")?;

    Ok(ExitCode::SUCCESS)
}

fn validate_query(query: &str) -> Result<(), CliExit> {
    if query
        .trim()
        .is_empty()
    {
        return Err(CliExit::invalid(anyhow::anyhow!("query must not be blank")));
    }

    Ok(())
}

pub(super) fn run_eval_cmd(
    config_path: &Path,
    data_dir_override: Option<&Path>,
    json: bool,
    #[cfg(feature = "embeddings")] vector: args::VectorOptions,
    #[cfg(feature = "embeddings")] hybrid: args::HybridOptions,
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

    #[cfg(feature = "embeddings")]
    {
        if config
            .modes
            .iter()
            .any(|mode| mode == "hybrid")
        {
            let default_snapshot = config
                .data_dir
                .join("vectors");
            let snapshot = vector
                .snapshot
                .as_deref()
                .unwrap_or(&default_snapshot);
            let options = hrr::HybridEvalOptions {
                fusion: hybrid
                    .fusion()
                    .map_err(CliExit::invalid)?,
                budget: hybrid
                    .budget
                    .map_or(hrr::DEFAULT_CONTEXT_BUDGET, usize::from),
            };
            let mut encoder = vector::encoder(vector.device)?;
            let mut reranker = hybrid::reranker(&hybrid, vector.device)?;
            let report =
                hrr::run_eval_with_hybrid(&config, snapshot, &mut encoder, options, &mut reranker);
            hybrid::warn_fallback(&mut reranker);
            vector::warn_fallback(&mut encoder);
            let report = report.map_err(|error| match error {
                hrr::HybridEvalError::Eval(error) => eval_run_error(error),
                hrr::HybridEvalError::Vector(error) => vector_eval_error(error),
                error => CliExit::operational(error.into()),
            })?;
            output::write_hybrid_eval_report(&report, json)
                .context("writing hybrid evaluation report")?;
            return Ok(ExitCode::SUCCESS);
        }
        if hybrid.is_set() {
            return Err(CliExit::invalid(anyhow::anyhow!(
                "--rerank-depth, --budget, --fusion, --alpha, --bm25-weight, --vector-weight, and --rrf-k require hybrid in the evaluation modes"
            )));
        }

        if config
            .modes
            .iter()
            .any(|mode| mode == "vector")
        {
            let default_snapshot = config
                .data_dir
                .join("vectors");
            let snapshot = vector
                .snapshot
                .as_deref()
                .unwrap_or(&default_snapshot);
            let mut encoder = vector::encoder(vector.device)?;
            let report = hrr::run_eval_with_vectors(&config, snapshot, &mut encoder);
            vector::warn_fallback(&mut encoder);
            let report = report.map_err(vector_eval_error)?;
            output::write_vector_eval_report(&report, json)
                .context("writing vector evaluation report")?;
            return Ok(ExitCode::SUCCESS);
        }
        if vector
            .snapshot
            .is_some()
            || vector
                .device
                .is_some()
        {
            return Err(CliExit::invalid(anyhow::anyhow!(
                "--snapshot and --device require vector or hybrid in the evaluation modes"
            )));
        }
    }

    let report = run_eval(&config).map_err(eval_run_error)?;
    output::write_eval_report(&report, json).context("writing evaluation report")?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "embeddings")]
fn vector_eval_error(error: hrr::VectorEvalError) -> CliExit {
    match error {
        hrr::VectorEvalError::Eval(error) => eval_run_error(error),
        error @ hrr::VectorEvalError::Query {
            source: hrr::EmbeddingError::InputTooLong { .. },
            ..
        } => CliExit::invalid(error.into()),
        error => CliExit::operational(error.into()),
    }
}

fn eval_run_error(error: EvalError) -> CliExit {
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
}
