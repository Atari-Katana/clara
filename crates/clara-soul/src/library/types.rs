use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::storage::StorageError;

pub const EXTRACTOR_VERSION: &str = "clara-extract-v1";
pub const CHUNKER_VERSION: &str = "text-splitter-0.33-v1";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum SupportedFormat {
    Txt,
    Markdown,
    Pdf,
    Docx,
    Xlsx,
    Ods,
    Html,
    Odt,
}

impl SupportedFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            SupportedFormat::Txt => "txt",
            SupportedFormat::Markdown => "markdown",
            SupportedFormat::Pdf => "pdf",
            SupportedFormat::Docx => "docx",
            SupportedFormat::Xlsx => "xlsx",
            SupportedFormat::Ods => "ods",
            SupportedFormat::Html => "html",
            SupportedFormat::Odt => "odt",
        }
    }

    pub fn from_extension(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "txt" | "log" | "csv" | "toml" | "json" | "rs" => Some(SupportedFormat::Txt),
            "md" | "markdown" => Some(SupportedFormat::Markdown),
            "pdf" => Some(SupportedFormat::Pdf),
            "docx" => Some(SupportedFormat::Docx),
            "xlsx" | "xlsm" => Some(SupportedFormat::Xlsx),
            "ods" => Some(SupportedFormat::Ods),
            "html" | "htm" => Some(SupportedFormat::Html),
            "odt" => Some(SupportedFormat::Odt),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FormatCapability {
    pub format: String,
    pub supported: bool,
    pub extractor: String,
    pub notes: String,
}

/// Honest format capability matrix advertised by `clara-soul`.
pub fn format_capability_matrix() -> Vec<FormatCapability> {
    vec![
        FormatCapability {
            format: "txt".into(),
            supported: true,
            extractor: "strict-utf8".into(),
            notes: "Line & byte locators; rejects binary/zip/PDF bytes".into(),
        },
        FormatCapability {
            format: "markdown".into(),
            supported: true,
            extractor: "strict-utf8 + text-splitter(markdown)".into(),
            notes: "Preserves headings/code fences; line & byte locators".into(),
        },
        FormatCapability {
            format: "pdf (text-bearing)".into(),
            supported: true,
            extractor: "lopdf 0.47".into(),
            notes: "Page-level PdfPage locators; rejects encrypted PDFs".into(),
        },
        FormatCapability {
            format: "pdf (scanned / image-only OCR)".into(),
            supported: false,
            extractor: "none".into(),
            notes: "Marked needs_ocr; no unverified OCR binary bundled".into(),
        },
        FormatCapability {
            format: "docx".into(),
            supported: true,
            extractor: "docx-rs 0.4".into(),
            notes: "Headings, paragraphs, and table cell labels".into(),
        },
        FormatCapability {
            format: "xlsx / ods".into(),
            supported: true,
            extractor: "calamine 0.39".into(),
            notes: "Sheet/cell ranges keeping header columns with values".into(),
        },
        FormatCapability {
            format: "html".into(),
            supported: true,
            extractor: "quick-xml 0.41 (local-only)".into(),
            notes: "Strips script/style/noscript, decodes HTML entities, extracts headings/paragraphs/tables into HtmlSection locators; zero remote fetches".into(),
        },
        FormatCapability {
            format: "odt".into(),
            supported: true,
            extractor: "zip 8.6 + quick-xml 0.41".into(),
            notes: "Extracts content.xml headings, paragraphs, and tables into OdtParagraph locators with zip-bomb and decompression ratio guards".into(),
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum DocumentLocator {
    TextRange {
        line_start: usize,
        line_end: usize,
        byte_start: usize,
        byte_end: usize,
    },
    PdfPage {
        page: u32,
        char_start: usize,
        char_end: usize,
    },
    DocxLocation {
        heading: Option<String>,
        paragraph_index: usize,
        table_cell: Option<String>,
    },
    SpreadsheetRange {
        sheet: String,
        cell_range: String,
    },
    HtmlSection {
        heading: Option<String>,
        section_index: usize,
        element: String,
    },
    OdtParagraph {
        heading: Option<String>,
        paragraph_index: usize,
        table_cell: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExtractedBlock {
    pub text: String,
    pub locator: DocumentLocator,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum IngestionStatus {
    Ok,
    Unchanged,
    NeedsOcr,
    UnsupportedFormat,
    EncryptedOrCorrupt,
    Oversized,
    PermissionDenied,
    PathEscape,
    UnstableFile,
}

impl IngestionStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            IngestionStatus::Ok => "ok",
            IngestionStatus::Unchanged => "unchanged",
            IngestionStatus::NeedsOcr => "needs_ocr",
            IngestionStatus::UnsupportedFormat => "unsupported_format",
            IngestionStatus::EncryptedOrCorrupt => "encrypted_or_corrupt",
            IngestionStatus::Oversized => "oversized",
            IngestionStatus::PermissionDenied => "permission_denied",
            IngestionStatus::PathEscape => "path_escape",
            IngestionStatus::UnstableFile => "unstable_file",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileIngestionResult {
    pub doc_id: String,
    pub source_path: String,
    pub format: String,
    pub version: i64,
    pub chunks_written: usize,
    pub extracted_bytes: usize,
    pub status: IngestionStatus,
    pub warning: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentStatusRow {
    pub doc_id: String,
    pub source_path: String,
    pub format: String,
    pub current_version: i64,
    pub content_hash: String,
    pub status: String,
    pub warnings: String,
    pub available_at_source: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ScanReport {
    pub files_seen: usize,
    pub ingested: usize,
    pub unchanged: usize,
    pub failed: usize,
    pub missing_marked: usize,
    pub results: Vec<FileIngestionResult>,
}

#[derive(Debug)]
pub enum LibraryError {
    Storage(StorageError),
    Io(String),
}

impl std::fmt::Display for LibraryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LibraryError::Storage(e) => write!(f, "library storage error: {e}"),
            LibraryError::Io(msg) => write!(f, "library I/O error: {msg}"),
        }
    }
}

impl std::error::Error for LibraryError {}

impl From<StorageError> for LibraryError {
    fn from(value: StorageError) -> Self {
        LibraryError::Storage(value)
    }
}

impl From<rusqlite::Error> for LibraryError {
    fn from(value: rusqlite::Error) -> Self {
        LibraryError::Storage(StorageError::Sql(value))
    }
}
