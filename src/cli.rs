use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use hrr::discover_source;

#[derive(Parser)]
#[command(about = "Retrieve passages from local documentation.")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Scan a source directory for Markdown and plain text.
    Ingest {
        root: PathBuf,
        #[arg(long, value_parser = nonblank_id)]
        tenant: String,
        #[arg(long, value_parser = nonblank_id)]
        source: String,
    },
}

pub(crate) fn run() -> ExitCode {
    let Command::Ingest {
        root,
        tenant,
        source,
    } = Cli::parse().command;
    let discovered = match discover_source(&root) {
        Ok(discovered) => discovered,
        Err(error) => {
            eprintln!("hrr: {error}");
            return ExitCode::FAILURE;
        }
    };

    let mut output = io::stdout().lock();
    let report = writeln!(
        output,
        "Discovered {} files for tenant {tenant:?}, source {source:?} in {:?}",
        discovered
            .relative_paths
            .len(),
        discovered.root
    );
    if let Err(error) = report.and_then(|()| {
        for path in discovered.relative_paths {
            writeln!(output, "{path:?}")?;
        }

        output.flush()
    }) {
        eprintln!("hrr: cannot write scan report: {error}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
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
