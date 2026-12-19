mod discovery;
mod ingest;

pub use discovery::{DiscoveredSource, DiscoveryError, discover_source};
pub use ingest::{DocumentFailure, IngestError, IngestReport, ingest};
