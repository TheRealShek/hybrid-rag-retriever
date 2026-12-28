use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(about = "Retrieve passages from local documentation.")]
pub(crate) struct Cli {
    #[arg(long, global = true)]
    pub(crate) data_dir: Option<PathBuf>,
    #[arg(long, global = true)]
    pub(crate) json: bool,
    #[command(subcommand)]
    pub(crate) command: Command,
}

#[derive(Subcommand)]
pub(crate) enum Command {
    /// Import Markdown and plain text from a source directory.
    Ingest {
        root: PathBuf,
        #[arg(long, value_parser = nonblank_id)]
        tenant: String,
        #[arg(long, value_parser = nonblank_id)]
        source: String,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Maximum tokens per chunk including context and special tokens.
        #[arg(long, default_value_t = hrr::DEFAULT_MAX_TOKENS as u16, value_parser = clap::value_parser!(u16).range(16..=512))]
        max_tokens: u16,
        /// Optional prose overlap tokens carried from the previous chunk in the same section.
        #[arg(long, default_value_t = 0)]
        overlap_tokens: u16,
        /// Omit title/heading context from BM25 indexing (default: include headings in BM25 and vectors).
        #[arg(long, default_value_t = false)]
        no_keyword_context: bool,
        /// Read frozen BM25 labels and optional vector question triples (464-token base chunks).
        #[arg(long, conflicts_with_all = ["tokenizer", "max_tokens", "overlap_tokens", "no_keyword_context"])]
        context_labels: Option<PathBuf>,
    },
    /// Build a vector snapshot in a fresh directory.
    #[cfg(feature = "embeddings")]
    BuildVectors {
        #[command(flatten)]
        vector: VectorOptions,
        /// Maximum passages per batch before memory-pressure retries.
        #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u8).range(1..=64))]
        batch_size: u8,
    },
    /// Search indexed passages within one tenant.
    Search {
        query: String,
        #[arg(long, value_parser = nonblank_id)]
        tenant: String,
        #[arg(long = "source", value_parser = nonblank_id)]
        sources: Vec<String>,
        #[arg(long, value_enum, default_value_t = SearchMode::Bm25)]
        mode: SearchMode,
        #[cfg(feature = "embeddings")]
        #[command(flatten)]
        vector: VectorOptions,
        #[cfg(feature = "embeddings")]
        #[command(flatten)]
        hybrid: HybridOptions,
        #[arg(long, default_value_t = 5, value_parser = parse_limit)]
        limit: usize,
        #[arg(long)]
        explain: bool,
    },
    /// Evaluate retrieval quality from a TOML experiment config.
    Eval {
        #[arg(long)]
        config: PathBuf,
        #[cfg(feature = "embeddings")]
        #[command(flatten)]
        vector: VectorOptions,
        #[cfg(feature = "embeddings")]
        #[command(flatten)]
        hybrid: HybridOptions,
    },
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum SearchMode {
    Bm25,
    #[cfg(feature = "embeddings")]
    Vector,
    #[cfg(feature = "embeddings")]
    Hybrid,
}

#[cfg(feature = "embeddings")]
#[derive(clap::Args)]
pub(crate) struct VectorOptions {
    /// Override the vector snapshot path.
    #[arg(long)]
    pub(crate) snapshot: Option<PathBuf>,
    /// Inference device for vector or hybrid retrieval (default cpu).
    #[arg(long, value_enum)]
    pub(crate) device: Option<DeviceChoice>,
}

#[cfg(feature = "embeddings")]
#[derive(Clone, Copy, Default, ValueEnum)]
pub(crate) enum DeviceChoice {
    #[default]
    Cpu,
    Cuda,
    Auto,
}

#[cfg(feature = "embeddings")]
impl From<DeviceChoice> for hrr::EmbeddingDevice {
    fn from(choice: DeviceChoice) -> Self {
        match choice {
            DeviceChoice::Cpu => Self::Cpu,
            DeviceChoice::Cuda => Self::Cuda,
            DeviceChoice::Auto => Self::Auto,
        }
    }
}

#[cfg(feature = "embeddings")]
#[derive(Clone, Copy, Default, ValueEnum)]
pub(crate) enum FusionChoice {
    #[default]
    Rrf,
    Minmax,
}

#[cfg(feature = "embeddings")]
#[derive(clap::Args)]
pub(crate) struct HybridOptions {
    /// Number of fused candidates to rescore with Nemotron (default 20).
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..=100))]
    pub(crate) rerank_depth: Option<u16>,
    /// Maximum tokens of joined text in hybrid mode (default 1024).
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..=hrr::MAX_CONTEXT_BUDGET as i64))]
    pub(crate) budget: Option<u16>,
    /// Fusion method for hybrid ranking (default rrf).
    #[arg(long, value_enum)]
    pub(crate) fusion: Option<FusionChoice>,
    /// Select min-max fusion and set BM25 weight in `0.0..=1.0` (default 0.5; vector gets `1 - alpha`).
    #[arg(long)]
    pub(crate) alpha: Option<f64>,
    /// BM25 weight for `--fusion rrf` (default 1).
    #[arg(long)]
    pub(crate) bm25_weight: Option<f32>,
    /// Vector weight for `--fusion rrf` (default 1).
    #[arg(long)]
    pub(crate) vector_weight: Option<f32>,
    /// RRF rank constant k for `--fusion rrf` (default 60).
    #[arg(long)]
    pub(crate) rrf_k: Option<f64>,
}

#[cfg(feature = "embeddings")]
impl HybridOptions {
    pub(crate) fn fusion(&self) -> Result<hrr::Fusion, anyhow::Error> {
        let fusion = self
            .fusion
            .unwrap_or_else(|| {
                if self
                    .alpha
                    .is_some()
                {
                    FusionChoice::Minmax
                } else {
                    FusionChoice::default()
                }
            });

        match fusion {
            FusionChoice::Rrf => {
                if self
                    .alpha
                    .is_some()
                {
                    anyhow::bail!("--alpha requires --fusion minmax");
                }
                let fusion = hrr::WeightedRrf::new(
                    self.bm25_weight
                        .unwrap_or(1.0),
                    self.vector_weight
                        .unwrap_or(1.0),
                )?;
                let fusion = match self.rrf_k {
                    Some(k) => fusion.with_rank_constant(k)?,
                    None => fusion,
                };
                Ok(hrr::Fusion::Rrf(fusion))
            }
            FusionChoice::Minmax => {
                if self
                    .bm25_weight
                    .is_some()
                    || self
                        .vector_weight
                        .is_some()
                    || self
                        .rrf_k
                        .is_some()
                {
                    anyhow::bail!(
                        "--bm25-weight, --vector-weight, and --rrf-k cannot be used with --fusion minmax"
                    );
                }
                let alpha = self
                    .alpha
                    .unwrap_or(hrr::DEFAULT_CONVEX_ALPHA);
                Ok(hrr::Fusion::MinMax(hrr::MinMaxConvex::new(alpha)?))
            }
        }
    }

    pub(crate) fn is_set(&self) -> bool {
        self.rerank_depth
            .is_some()
            || self
                .budget
                .is_some()
            || self
                .fusion
                .is_some()
            || self
                .alpha
                .is_some()
            || self
                .bm25_weight
                .is_some()
            || self
                .vector_weight
                .is_some()
            || self
                .rrf_k
                .is_some()
    }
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

fn nonblank_id(value: &str) -> Result<String, &'static str> {
    if value
        .trim()
        .is_empty()
    {
        return Err("ID must contain a non-whitespace character");
    }

    Ok(value.to_owned())
}
