mod discovery;
mod ingest;
mod parsing;

pub use discovery::{DiscoveredSource, DiscoveryError, discover_source};
pub use ingest::{DocumentFailure, IngestError, IngestReport, ingest};
pub use parsing::{BlockKind, DocumentBlock, DocumentFormat, ParsedDocument, parse_document};
