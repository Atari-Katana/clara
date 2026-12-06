//! Real local library document extraction, structure-aware chunking, security limits,
//! atomic versioned publication, and debounced directory watching.

mod daemon;
mod daemon_worker;
mod extract_html;
mod extract_odt;
mod extract_pdf_docx;
mod extract_tables_chunk;
mod ingest_prep;
mod ingest_publish;
mod ingest_scan;
mod markup_common;
mod types;
mod watcher;

pub use daemon::{LibraryDaemon, LibraryDaemonConfig, LibraryDaemonStats};
pub use ingest_publish::ingest_single_file;
pub use ingest_scan::{list_document_statuses, scan_and_ingest_directory};
pub use types::{
    format_capability_matrix, DocumentLocator, DocumentStatusRow, ExtractedBlock,
    FileIngestionResult, FormatCapability, IngestionStatus, LibraryError, ScanReport,
    SupportedFormat, CHUNKER_VERSION, EXTRACTOR_VERSION,
};
pub use watcher::LibraryWatcher;

#[cfg(test)]
mod tests;
