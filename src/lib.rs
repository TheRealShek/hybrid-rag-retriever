mod chunking;
mod discovery;
mod ingest;
mod parsing;

pub use chunking::{
    Chunk, ChunkError, Chunker, DEFAULT_MAX_TOKENS, DEFAULT_TOKENIZER_BLAKE3,
    DEFAULT_TOKENIZER_PATH, TOKENIZER_ID, TOKENIZER_REVISION,
};
pub use discovery::{DiscoveredSource, DiscoveryError, discover_source};
pub use ingest::{DocumentFailure, IngestError, IngestReport, ingest, ingest_with_chunker};
pub use parsing::{BlockKind, DocumentBlock, DocumentFormat, ParsedDocument, parse_document};
