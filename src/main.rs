mod cli;

use std::path::Path;
use std::process::ExitCode;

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
            limit,
            explain,
        } => cli::run_search(
            data_dir, &query, &tenant, &sources, limit, explain, cli.json,
        ),
        Command::Eval { config } => cli::run_eval_cmd(
            &config,
            cli.data_dir
                .as_deref(),
            cli.json,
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
