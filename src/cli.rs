use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use hrr::{
    Chunker, DEFAULT_MAX_TOKENS, DEFAULT_TOKENIZER_BLAKE3, DEFAULT_TOKENIZER_PATH, IngestError,
    IngestReport, ingest_with_chunker,
};

#[derive(Parser)]
#[command(about = "Retrieve passages from local documentation.")]
struct Cli {
    #[arg(long, default_value = ".hrr", global = true)]
    data_dir: PathBuf,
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
}

pub(crate) fn run() -> ExitCode {
    let cli = Cli::parse();
    let Command::Ingest {
        root,
        tenant,
        source,
        tokenizer,
    } = cli.command;

    let chunker = match tokenizer {
        Some(path) => Chunker::from_file(&path, DEFAULT_MAX_TOKENS),
        None => Chunker::from_pinned_file(
            std::path::Path::new(DEFAULT_TOKENIZER_PATH),
            DEFAULT_TOKENIZER_BLAKE3,
            DEFAULT_MAX_TOKENS,
        ),
    };
    let chunker = match chunker {
        Ok(chunker) => chunker,
        Err(error) => {
            eprintln!("hrr: {error}");
            return ExitCode::FAILURE;
        }
    };

    let report = match ingest_with_chunker(&root, &tenant, &source, &cli.data_dir, &chunker) {
        Ok(report) => report,
        Err(error) => {
            eprintln!("hrr: {error}");
            return if matches!(error, IngestError::InvalidInput(_)) {
                ExitCode::from(2)
            } else {
                ExitCode::FAILURE
            };
        }
    };

    if let Err(error) = write_report(&report) {
        eprintln!("hrr: cannot write import report: {error}");
        return ExitCode::FAILURE;
    }

    if report
        .failures
        .is_empty()
    {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(3)
    }
}

fn write_report(report: &IngestReport) -> io::Result<()> {
    for failure in &report.failures {
        eprintln!("hrr: {:?}: {}", failure.relative_path, failure.error);
    }

    let mut output = io::stdout().lock();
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
