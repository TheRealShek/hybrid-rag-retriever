mod cli;

use std::path::Path;
use std::process::ExitCode;

#[cfg(feature = "embeddings")]
use clap::CommandFactory;
use clap::Parser;
use cli::args::{Cli, Command, SearchMode};

fn main() -> ExitCode {
    // Let clap handle help and usage errors before opening any files.
    let cli = Cli::parse();
    let data_dir = cli
        .data_dir
        .as_deref()
        .unwrap_or_else(|| Path::new(".hrr"));

    // Eval keeps its configured directory unless explicitly overridden.
    let result = match cli.command {
        Command::Ingest {
            root,
            tenant,
            source,
            tokenizer,
        } => cli::run_ingest(data_dir, &root, &tenant, &source, tokenizer, cli.json),
        Command::Search {
            query,
            tenant,
            sources,
            mode: SearchMode::Bm25,
            #[cfg(feature = "embeddings")]
            snapshot,
            #[cfg(feature = "embeddings")]
            hybrid,
            limit,
            explain,
        } => {
            #[cfg(feature = "embeddings")]
            if snapshot.is_some() || hybrid.is_set() {
                Cli::command()
                    .error(
                        clap::error::ErrorKind::ArgumentConflict,
                        "BM25 mode does not accept --snapshot, --budget, or hybrid weights",
                    )
                    .exit();
            }
            cli::run_search(
                data_dir, &query, &tenant, &sources, limit, explain, cli.json,
            )
        }
        #[cfg(feature = "embeddings")]
        Command::BuildVectors { snapshot } => cli::vector::build(data_dir, snapshot, cli.json),
        #[cfg(feature = "embeddings")]
        Command::Search {
            query,
            tenant,
            sources,
            mode: SearchMode::Vector,
            snapshot,
            hybrid,
            limit,
            explain,
        } => {
            if hybrid.is_set() {
                Cli::command()
                    .error(
                        clap::error::ErrorKind::ArgumentConflict,
                        "--budget, --bm25-weight, and --vector-weight require --mode hybrid",
                    )
                    .exit();
            }
            cli::vector::search(
                data_dir,
                snapshot,
                &query,
                &tenant,
                &sources,
                limit,
                cli::vector::SearchOutput {
                    explain,
                    json: cli.json,
                },
            )
        }
        #[cfg(feature = "embeddings")]
        Command::Search {
            query,
            tenant,
            sources,
            mode: SearchMode::Hybrid,
            snapshot,
            hybrid,
            limit,
            explain,
        } => cli::hybrid::search(
            data_dir,
            snapshot,
            &query,
            (&tenant, &sources),
            hybrid,
            limit,
            cli::vector::SearchOutput {
                explain,
                json: cli.json,
            },
        ),
        Command::Eval {
            config,
            #[cfg(feature = "embeddings")]
            snapshot,
            #[cfg(feature = "embeddings")]
            hybrid,
        } => cli::run_eval_cmd(
            &config,
            cli.data_dir
                .as_deref(),
            cli.json,
            #[cfg(feature = "embeddings")]
            snapshot.as_deref(),
            #[cfg(feature = "embeddings")]
            hybrid,
        ),
    };

    // Keep diagnostics on stderr and preserve the command's exit status.
    match result {
        Ok(code) => code,
        Err(exit) => {
            eprintln!("hrr: {:#}", exit.error);
            exit.code
        }
    }
}
