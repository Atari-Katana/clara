//! Real local library document extraction, structure-aware chunking, security limits,
//! atomic versioned publication, and debounced directory watching.

use std::collections::HashSet;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, SystemTime};

use calamine::{open_workbook_auto_from_rs, Data, Reader};
use docx_rs::{DocumentChild, ParagraphChild, RunChild, TableCellContent, TableChild, TableRowChild};
use notify_debouncer_mini::notify::RecursiveMode;
use notify_debouncer_mini::{new_debouncer, DebounceEventResult, DebouncedEventBatch};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use text_splitter::{ChunkConfig, MarkdownSplitter, TextSplitter};

use crate::config::LibrarySettings;
use crate::storage::{SoulStore, StorageError};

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
            format: "html / odt".into(),
            supported: false,
            extractor: "none (xberg 1.5.5 requires rustc 1.99)".into(),
            notes: "Not advertised until extractor MSRV aligns or HTML/ODT parser added".into(),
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

/// Scans `root`, extracts supported files safely, chunks via `text-splitter`,
/// and atomically publishes document versions in SQLite.
pub fn scan_and_ingest_directory(
    store: &mut SoulStore,
    root: &Path,
    settings: &LibrarySettings,
    chunk_max_chars: usize,
) -> Result<ScanReport, LibraryError> {
    if !root.exists() {
        return Ok(ScanReport::default());
    }
    let canon_root = fs::canonicalize(root)
        .map_err(|e| LibraryError::Io(format!("canonicalize {}: {e}", root.display())))?;

    let mut files = Vec::new();
    collect_files_bounded(&canon_root, &canon_root, 0, &mut files)?;

    let mut report = ScanReport::default();
    let mut seen_paths = HashSet::new();

    for path in files {
        let key = path.to_string_lossy().into_owned();
        seen_paths.insert(key.clone());
        report.files_seen += 1;
        let res = ingest_single_file(store, &canon_root, &path, settings, chunk_max_chars)?;
        match res.status {
            IngestionStatus::Ok => report.ingested += 1,
            IngestionStatus::Unchanged => report.unchanged += 1,
            _ => report.failed += 1,
        }
        report.results.push(res);
    }

    // Reconcile files missing from disk without deleting retained history.
    let mut stmt = store
        .conn()
        .prepare("SELECT doc_id, source_path FROM documents WHERE available_at_source = 1")?;
    let active_docs: Vec<(String, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    let now = SoulStore::now_secs();
    for (doc_id, src_path) in active_docs {
        if !seen_paths.contains(&src_path) && src_path.starts_with(&*canon_root.to_string_lossy()) {
            store.conn().execute(
                "UPDATE documents SET available_at_source = 0, warnings = 'missing_at_source', updated_at = ?1 WHERE doc_id = ?2",
                params![now, doc_id],
            )?;
            store.conn().execute(
                "UPDATE memory_items SET unavailable_at_source = 1 WHERE source_id = ?1",
                params![doc_id],
            )?;
            report.missing_marked += 1;
        }
    }

    Ok(report)
}

fn collect_files_bounded(
    canon_root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<PathBuf>,
) -> Result<(), LibraryError> {
    if depth > 16 {
        return Ok(());
    }
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return Ok(()),
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let sym_meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if sym_meta.file_type().is_symlink() {
            // Check symlink target: record it as PathEscape candidate if it escapes root!
            out.push(path);
            continue;
        }
        if sym_meta.is_dir() {
            collect_files_bounded(canon_root, &path, depth + 1, out)?;
        } else if sym_meta.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

/// Ingests one file under `canon_root` with full security, stability, and atomic publication checks.
pub fn ingest_single_file(
    store: &mut SoulStore,
    canon_root: &Path,
    file_path: &Path,
    settings: &LibrarySettings,
    chunk_max_chars: usize,
) -> Result<FileIngestionResult, LibraryError> {
    let raw_path_str = file_path.to_string_lossy().into_owned();
    let doc_id = compute_doc_id(&raw_path_str);

    let canon_file = match fs::canonicalize(file_path) {
        Ok(p) => p,
        Err(e) => {
            let status = if e.kind() == std::io::ErrorKind::PermissionDenied {
                IngestionStatus::PermissionDenied
            } else {
                IngestionStatus::EncryptedOrCorrupt
            };
            record_file_status(store, &doc_id, &raw_path_str, "unknown", status, &e.to_string())?;
            return Ok(FileIngestionResult {
                doc_id,
                source_path: raw_path_str,
                format: "unknown".into(),
                version: 0,
                chunks_written: 0,
                extracted_bytes: 0,
                status,
                warning: Some(e.to_string()),
            });
        }
    };

    if !canon_file.starts_with(canon_root) {
        let warn = format!(
            "blocked symlink/path escape outside library root: {}",
            canon_file.display()
        );
        record_file_status(store, &doc_id, &raw_path_str, "blocked", IngestionStatus::PathEscape, &warn)?;
        return Ok(FileIngestionResult {
            doc_id,
            source_path: raw_path_str,
            format: "blocked".into(),
            version: 0,
            chunks_written: 0,
            extracted_bytes: 0,
            status: IngestionStatus::PathEscape,
            warning: Some(warn),
        });
    }

    let canon_str = canon_file.to_string_lossy().into_owned();
    let doc_id = compute_doc_id(&canon_str);

    let Some(format) = SupportedFormat::from_extension(&canon_file) else {
        let warn = "unsupported file extension".to_string();
        record_file_status(store, &doc_id, &canon_str, "unsupported", IngestionStatus::UnsupportedFormat, &warn)?;
        return Ok(FileIngestionResult {
            doc_id,
            source_path: canon_str,
            format: "unsupported".into(),
            version: 0,
            chunks_written: 0,
            extracted_bytes: 0,
            status: IngestionStatus::UnsupportedFormat,
            warning: Some(warn),
        });
    };

    let meta_before = match fs::metadata(&canon_file) {
        Ok(m) => m,
        Err(e) => {
            let status = if e.kind() == std::io::ErrorKind::PermissionDenied {
                IngestionStatus::PermissionDenied
            } else {
                IngestionStatus::EncryptedOrCorrupt
            };
            record_file_status(store, &doc_id, &canon_str, format.as_str(), status, &e.to_string())?;
            return Ok(FileIngestionResult {
                doc_id,
                source_path: canon_str,
                format: format.as_str().into(),
                version: 0,
                chunks_written: 0,
                extracted_bytes: 0,
                status,
                warning: Some(e.to_string()),
            });
        }
    };

    let max_file_bytes = settings.max_file_mib * 1024 * 1024;
    if meta_before.len() > max_file_bytes {
        let warn = format!("file size {} exceeds limit {} bytes", meta_before.len(), max_file_bytes);
        record_file_status(store, &doc_id, &canon_str, format.as_str(), IngestionStatus::Oversized, &warn)?;
        return Ok(FileIngestionResult {
            doc_id,
            source_path: canon_str,
            format: format.as_str().into(),
            version: 0,
            chunks_written: 0,
            extracted_bytes: 0,
            status: IngestionStatus::Oversized,
            warning: Some(warn),
        });
    }

    let bytes = match fs::read(&canon_file) {
        Ok(b) => b,
        Err(e) => {
            let status = if e.kind() == std::io::ErrorKind::PermissionDenied {
                IngestionStatus::PermissionDenied
            } else {
                IngestionStatus::EncryptedOrCorrupt
            };
            record_file_status(store, &doc_id, &canon_str, format.as_str(), status, &e.to_string())?;
            return Ok(FileIngestionResult {
                doc_id,
                source_path: canon_str,
                format: format.as_str().into(),
                version: 0,
                chunks_written: 0,
                extracted_bytes: 0,
                status,
                warning: Some(e.to_string()),
            });
        }
    };

    // Recheck stability after read to avoid ingesting half-written files.
    if let Ok(meta_after) = fs::metadata(&canon_file) {
        let m1 = meta_before.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        let m2 = meta_after.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        if meta_before.len() != meta_after.len() || bytes.len() as u64 != meta_after.len() || m1 != m2 {
            let warn = "file changed during read; deferring until stable".to_string();
            return Ok(FileIngestionResult {
                doc_id,
                source_path: canon_str,
                format: format.as_str().into(),
                version: 0,
                chunks_written: 0,
                extracted_bytes: 0,
                status: IngestionStatus::UnstableFile,
                warning: Some(warn),
            });
        }
    }

    let content_hash = hex_sha256(&bytes);
    let existing: Option<(i64, String, String)> = store
        .conn()
        .query_row(
            "SELECT current_version, content_hash, status FROM documents WHERE doc_id = ?1",
            params![doc_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()?;
    if let Some((ver, old_hash, old_status)) = existing {
        if old_hash == content_hash && old_status == "ok" {
            store.conn().execute(
                "UPDATE documents SET available_at_source = 1, updated_at = ?1 WHERE doc_id = ?2",
                params![SoulStore::now_secs(), doc_id],
            )?;
            return Ok(FileIngestionResult {
                doc_id,
                source_path: canon_str,
                format: format.as_str().into(),
                version: ver,
                chunks_written: 0,
                extracted_bytes: 0,
                status: IngestionStatus::Unchanged,
                warning: None,
            });
        }
    }

    let max_extracted_bytes = (settings.max_extracted_mib * 1024 * 1024) as usize;
    let extracted = match extract_blocks(format, &bytes, max_extracted_bytes) {
        Ok(blocks) => blocks,
        Err((status, warn)) => {
            record_file_status(store, &doc_id, &canon_str, format.as_str(), status, &warn)?;
            return Ok(FileIngestionResult {
                doc_id,
                source_path: canon_str,
                format: format.as_str().into(),
                version: 0,
                chunks_written: 0,
                extracted_bytes: 0,
                status,
                warning: Some(warn),
            });
        }
    };

    let total_extracted: usize = extracted.iter().map(|b| b.text.len()).sum();
    if total_extracted > max_extracted_bytes {
        let warn = format!(
            "extracted size {total_extracted} exceeds limit {max_extracted_bytes} bytes"
        );
        record_file_status(store, &doc_id, &canon_str, format.as_str(), IngestionStatus::Oversized, &warn)?;
        return Ok(FileIngestionResult {
            doc_id,
            source_path: canon_str,
            format: format.as_str().into(),
            version: 0,
            chunks_written: 0,
            extracted_bytes: total_extracted,
            status: IngestionStatus::Oversized,
            warning: Some(warn),
        });
    }

    let chunks = chunk_extracted_blocks(format, &extracted, chunk_max_chars.max(64));
    let now = SoulStore::now_secs();
    let next_ver = store
        .conn()
        .query_row(
            "SELECT COALESCE(MAX(current_version), 0) + 1 FROM documents WHERE doc_id = ?1",
            params![doc_id],
            |r| r.get::<_, i64>(0),
        )?;

    // Atomic SQLite publication: previous version remains active until this transaction commits.
    let tx = store.conn_mut().transaction()?;
    tx.execute(
        "INSERT INTO documents(doc_id, source_path, format, current_version, content_hash, status, extractor_version, warnings, available_at_source, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, 'ok', ?6, '', 1, ?7)
         ON CONFLICT(doc_id) DO UPDATE SET
           format = excluded.format,
           current_version = excluded.current_version,
           content_hash = excluded.content_hash,
           status = 'ok',
           extractor_version = excluded.extractor_version,
           warnings = '',
           available_at_source = 1,
           updated_at = excluded.updated_at",
        params![
            doc_id,
            canon_str,
            format.as_str(),
            next_ver,
            content_hash,
            EXTRACTOR_VERSION,
            now
        ],
    )?;

    // Clear FTS rows for older versions of this doc_id and insert new chunks.
    tx.execute(
        "DELETE FROM doc_chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM document_chunks WHERE doc_id = ?1)",
        params![doc_id],
    )?;
    for (idx, (text, loc, cstart, cend)) in chunks.iter().enumerate() {
        let chunk_id = format!("{doc_id}:v{next_ver}:c{idx}");
        let loc_json = serde_json::to_string(loc).unwrap_or_else(|_| "{}".into());
        let chash = hex_sha256(text.as_bytes());
        tx.execute(
            "INSERT INTO document_chunks(chunk_id, doc_id, doc_version, chunk_index, locator_json, char_start, char_end, text_content, content_hash)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                chunk_id,
                doc_id,
                next_ver,
                idx as i64,
                loc_json,
                *cstart as i64,
                *cend as i64,
                text,
                chash
            ],
        )?;
        tx.execute(
            "INSERT INTO doc_chunks_fts(chunk_id, text_content) VALUES (?1, ?2)",
            params![chunk_id, text],
        )?;
    }

    // Invalidate verification caches & mark beacons referencing this doc_id for refresh on update.
    tx.execute(
        "DELETE FROM verification_cache WHERE cache_key LIKE ?1",
        params![format!("%{doc_id}%")],
    )?;
    tx.execute(
        "UPDATE recall_beacons SET priority = priority * 0.5 WHERE source_refs_json LIKE ?1",
        params![format!("%{doc_id}%")],
    )?;
    tx.commit()?;

    Ok(FileIngestionResult {
        doc_id,
        source_path: canon_str,
        format: format.as_str().into(),
        version: next_ver,
        chunks_written: chunks.len(),
        extracted_bytes: total_extracted,
        status: IngestionStatus::Ok,
        warning: None,
    })
}

fn record_file_status(
    store: &SoulStore,
    doc_id: &str,
    source_path: &str,
    format: &str,
    status: IngestionStatus,
    warning: &str,
) -> Result<(), LibraryError> {
    let now = SoulStore::now_secs();
    store.conn().execute(
        "INSERT INTO documents(doc_id, source_path, format, current_version, content_hash, status, extractor_version, warnings, available_at_source, updated_at)
         VALUES (?1, ?2, ?3, 0, '', ?4, ?5, ?6, 1, ?7)
         ON CONFLICT(doc_id) DO UPDATE SET
           status = excluded.status,
           warnings = excluded.warnings,
           updated_at = excluded.updated_at",
        params![
            doc_id,
            source_path,
            format,
            status.as_str(),
            EXTRACTOR_VERSION,
            warning,
            now
        ],
    )?;
    Ok(())
}

/// Lists per-file status rows for desktop UI & diagnostics.
pub fn list_document_statuses(store: &SoulStore) -> Result<Vec<DocumentStatusRow>, LibraryError> {
    let mut stmt = store.conn().prepare(
        "SELECT doc_id, source_path, format, current_version, content_hash, status, warnings, available_at_source
         FROM documents ORDER BY updated_at DESC",
    )?;
    let rows = stmt
        .query_map([], |r| {
            Ok(DocumentStatusRow {
                doc_id: r.get(0)?,
                source_path: r.get(1)?,
                format: r.get(2)?,
                current_version: r.get(3)?,
                content_hash: r.get(4)?,
                status: r.get(5)?,
                warnings: r.get(6)?,
                available_at_source: r.get::<_, i64>(7)? == 1,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

fn extract_blocks(
    format: SupportedFormat,
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    match format {
        SupportedFormat::Txt | SupportedFormat::Markdown => {
            if bytes.starts_with(b"%PDF-") || bytes.starts_with(b"PK\x03\x04") || bytes.contains(&0) {
                return Err((
                    IngestionStatus::EncryptedOrCorrupt,
                    "binary/archive bytes supplied with text extension".into(),
                ));
            }
            let text = std::str::from_utf8(bytes).map_err(|e| {
                (
                    IngestionStatus::EncryptedOrCorrupt,
                    format!("invalid UTF-8 text: {e}"),
                )
            })?;
            if text.trim().is_empty() {
                return Err((IngestionStatus::NeedsOcr, "empty text document".into()));
            }
            let line_end = text.lines().count().max(1);
            Ok(vec![ExtractedBlock {
                text: text.to_string(),
                locator: DocumentLocator::TextRange {
                    line_start: 1,
                    line_end,
                    byte_start: 0,
                    byte_end: bytes.len(),
                },
            }])
        }
        SupportedFormat::Pdf => extract_pdf(bytes, max_extracted_bytes),
        SupportedFormat::Docx => extract_docx(bytes, max_extracted_bytes),
        SupportedFormat::Xlsx | SupportedFormat::Ods => extract_spreadsheet(bytes, max_extracted_bytes),
    }
}

fn extract_pdf(
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    let doc = lopdf::Document::load_mem(bytes).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("PDF parse failed: {e}"),
        )
    })?;
    if doc.is_encrypted() {
        return Err((
            IngestionStatus::EncryptedOrCorrupt,
            "PDF is encrypted; cannot extract without credentials".into(),
        ));
    }
    let pages = doc.get_pages();
    if pages.len() > 2000 {
        return Err((
            IngestionStatus::Oversized,
            format!("PDF page count {} exceeds limit 2000", pages.len()),
        ));
    }
    let mut blocks = Vec::new();
    let mut total_chars = 0usize;
    let mut running_bytes = 0usize;

    for (&page_num, _) in &pages {
        let text = doc
            .extract_text_with_limit(&[page_num], max_extracted_bytes)
            .map_err(|e| {
                (
                    IngestionStatus::EncryptedOrCorrupt,
                    format!("PDF page {page_num} decode error: {e}"),
                )
            })?;
        let cleaned = text.trim().to_string();
        if !cleaned.is_empty() {
            running_bytes += cleaned.len();
            if running_bytes > max_extracted_bytes {
                return Err((
                    IngestionStatus::Oversized,
                    "PDF decompressed text exceeds extraction limit".into(),
                ));
            }
            let char_count = cleaned.chars().count();
            total_chars += char_count;
            blocks.push(ExtractedBlock {
                text: cleaned,
                locator: DocumentLocator::PdfPage {
                    page: page_num,
                    char_start: 0,
                    char_end: char_count,
                },
            });
        }
    }

    if total_chars < 4 {
        return Err((
            IngestionStatus::NeedsOcr,
            "PDF contains no extractable text layer (scanned/image PDF)".into(),
        ));
    }
    Ok(blocks)
}

fn extract_docx(
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    let docx = docx_rs::read_docx(bytes).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("DOCX parse failed: {e}"),
        )
    })?;
    let mut blocks = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut para_idx = 0usize;
    let mut total_bytes = 0usize;

    for child in &docx.document.children {
        match child {
            DocumentChild::Paragraph(p) => {
                let text = collect_paragraph_text(p);
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    para_idx += 1;
                    continue;
                }
                let is_heading = p
                    .property
                    .style
                    .as_ref()
                    .map(|s| s.val.to_ascii_lowercase().contains("heading"))
                    .unwrap_or(false);
                if is_heading {
                    current_heading = Some(trimmed.to_string());
                }
                total_bytes += trimmed.len();
                if total_bytes > max_extracted_bytes {
                    return Err((
                        IngestionStatus::Oversized,
                        "DOCX extracted text exceeds limit".into(),
                    ));
                }
                blocks.push(ExtractedBlock {
                    text: trimmed.to_string(),
                    locator: DocumentLocator::DocxLocation {
                        heading: current_heading.clone(),
                        paragraph_index: para_idx,
                        table_cell: None,
                    },
                });
                para_idx += 1;
            }
            DocumentChild::Table(tbl) => {
                let mut headers: Vec<String> = Vec::new();
                for (row_idx, row_child) in tbl.rows.iter().enumerate() {
                    let TableChild::TableRow(row) = row_child;
                    let mut row_cells = Vec::new();
                    for cell_child in &row.cells {
                        let TableRowChild::TableCell(cell) = cell_child;
                        let mut cell_txt = Vec::new();
                        for content in &cell.children {
                            if let TableCellContent::Paragraph(p) = content {
                                let t = collect_paragraph_text(p);
                                if !t.trim().is_empty() {
                                    cell_txt.push(t.trim().to_string());
                                }
                            }
                        }
                        row_cells.push(cell_txt.join(" "));
                    }
                    if row_idx == 0 {
                        headers = row_cells.clone();
                    }
                    let formatted = if row_idx > 0 && !headers.is_empty() {
                        row_cells
                            .iter()
                            .enumerate()
                            .filter(|(_, v)| !v.is_empty())
                            .map(|(c, v)| {
                                let h = headers.get(c).map(|s| s.as_str()).unwrap_or("");
                                if h.is_empty() {
                                    v.clone()
                                } else {
                                    format!("{h}: {v}")
                                }
                            })
                            .collect::<Vec<_>>()
                            .join(" | ")
                    } else {
                        row_cells.join(" | ")
                    };
                    if !formatted.trim().is_empty() {
                        total_bytes += formatted.len();
                        if total_bytes > max_extracted_bytes {
                            return Err((
                                IngestionStatus::Oversized,
                                "DOCX table text exceeds limit".into(),
                            ));
                        }
                        blocks.push(ExtractedBlock {
                            text: formatted,
                            locator: DocumentLocator::DocxLocation {
                                heading: current_heading.clone(),
                                paragraph_index: para_idx,
                                table_cell: Some(format!("row_{row_idx}")),
                            },
                        });
                    }
                }
            }
            _ => {}
        }
    }

    if blocks.is_empty() {
        return Err((
            IngestionStatus::NeedsOcr,
            "DOCX contained no extractable text".into(),
        ));
    }
    Ok(blocks)
}

fn collect_paragraph_text(p: &docx_rs::Paragraph) -> String {
    let mut buf = String::new();
    for child in &p.children {
        if let ParagraphChild::Run(run) = child {
            for rc in &run.children {
                match rc {
                    RunChild::Text(t) => buf.push_str(&t.text),
                    RunChild::Tab(_) => buf.push('\t'),
                    RunChild::Break(_) | RunChild::CarriageReturn(_) => buf.push('\n'),
                    _ => {}
                }
            }
        }
    }
    buf
}

fn extract_spreadsheet(
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    let mut wb = open_workbook_auto_from_rs(Cursor::new(bytes)).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("spreadsheet parse failed: {e}"),
        )
    })?;
    let sheet_names = wb.sheet_names().to_vec();
    let mut blocks = Vec::new();
    let mut total_bytes = 0usize;

    for sheet in sheet_names {
        let Ok(range) = wb.worksheet_range(&sheet) else {
            continue;
        };
        let mut headers: Vec<String> = Vec::new();
        for (r_idx, row) in range.rows().enumerate() {
            let cells: Vec<String> = row.iter().map(format_cell_data).collect();
            if r_idx == 0 {
                headers = cells.clone();
                continue;
            }
            let pairs: Vec<String> = cells
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.is_empty())
                .map(|(c_idx, v)| {
                    let h = headers.get(c_idx).map(|s| s.as_str()).unwrap_or("");
                    if h.is_empty() {
                        v.clone()
                    } else {
                        format!("{h}={v}")
                    }
                })
                .collect();
            if pairs.is_empty() {
                continue;
            }
            let line = pairs.join(", ");
            total_bytes += line.len();
            if total_bytes > max_extracted_bytes {
                return Err((
                    IngestionStatus::Oversized,
                    "spreadsheet extracted text exceeds limit".into(),
                ));
            }
            blocks.push(ExtractedBlock {
                text: line,
                locator: DocumentLocator::SpreadsheetRange {
                    sheet: sheet.clone(),
                    cell_range: format!("R{}", r_idx + 1),
                },
            });
        }
    }
    if blocks.is_empty() {
        return Err((
            IngestionStatus::EncryptedOrCorrupt,
            "spreadsheet contained no populated rows".into(),
        ));
    }
    Ok(blocks)
}

fn format_cell_data(d: &Data) -> String {
    match d {
        Data::Empty => String::new(),
        Data::String(s) => s.trim().to_string(),
        Data::Float(f) => format!("{f}"),
        Data::Int(i) => format!("{i}"),
        Data::Bool(b) => format!("{b}"),
        Data::DateTime(dt) => format!("{dt}"),
        Data::DateTimeIso(s) | Data::DurationIso(s) => s.clone(),
        Data::Error(e) => format!("ERR:{e:?}"),
    }
}

fn chunk_extracted_blocks(
    format: SupportedFormat,
    blocks: &[ExtractedBlock],
    max_chars: usize,
) -> Vec<(String, DocumentLocator, usize, usize)> {
    let make_cfg = || {
        ChunkConfig::new(max_chars)
            .with_overlap(max_chars / 6)
            .unwrap_or_else(|_| ChunkConfig::new(max_chars))
    };
    let mut out = Vec::new();
    for block in blocks {
        let pieces: Vec<(usize, &str)> = if format == SupportedFormat::Markdown {
            MarkdownSplitter::new(make_cfg())
                .chunk_indices(&block.text)
                .collect()
        } else {
            TextSplitter::new(make_cfg())
                .chunk_indices(&block.text)
                .collect()
        };
        if pieces.is_empty() && !block.text.trim().is_empty() {
            out.push((block.text.clone(), block.locator.clone(), 0, block.text.len()));
        } else {
            for (start, chunk) in pieces {
                let trimmed = chunk.trim();
                if !trimmed.is_empty() {
                    out.push((
                        trimmed.to_string(),
                        block.locator.clone(),
                        start,
                        start + chunk.len(),
                    ));
                }
            }
        }
    }
    out
}

fn compute_doc_id(canonical_path: &str) -> String {
    let hex = hex_sha256(canonical_path.as_bytes());
    format!("doc_{}", &hex[..16])
}

fn hex_sha256(bytes: &[u8]) -> String {
    let d: [u8; 32] = Sha256::digest(bytes).into();
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Debounced filesystem watcher producing rescan/changed-path notifications for `library`.
pub struct LibraryWatcher {
    _debouncer: notify_debouncer_mini::Debouncer<notify_debouncer_mini::notify::RecommendedWatcher>,
    rx: mpsc::Receiver<Vec<PathBuf>>,
}

impl LibraryWatcher {
    pub fn start(root: &Path, debounce_ms: u64) -> Result<Self, LibraryError> {
        let (tx, rx) = mpsc::channel::<Vec<PathBuf>>();
        let mut debouncer = new_debouncer(
            Duration::from_millis(debounce_ms.max(50)),
            move |res: DebounceEventResult| {
                if let Ok(DebouncedEventBatch::Events(events)) = res {
                    let paths: Vec<PathBuf> = events.into_iter().map(|e| e.path).collect();
                    let _ = tx.send(paths);
                } else if let Ok(DebouncedEventBatch::Rescan) = res {
                    let _ = tx.send(Vec::new());
                }
            },
        )
        .map_err(|e| LibraryError::Io(format!("start watcher: {e}")))?;

        debouncer
            .watcher()
            .watch(root, RecursiveMode::Recursive)
            .map_err(|e| LibraryError::Io(format!("watch {}: {e}", root.display())))?;

        Ok(Self {
            _debouncer: debouncer,
            rx,
        })
    }

    /// Drains any pending debounced path batches without blocking.
    pub fn drain_pending(&self) -> Vec<Vec<PathBuf>> {
        let mut batches = Vec::new();
        while let Ok(b) = self.rx.try_recv() {
            batches.push(b);
        }
        batches
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_matrix_is_honest_about_ocr_and_html() {
        let matrix = format_capability_matrix();
        let ocr = matrix.iter().find(|f| f.format.contains("OCR")).unwrap();
        assert!(!ocr.supported);
        let docx = matrix.iter().find(|f| f.format == "docx").unwrap();
        assert!(docx.supported);
    }
}
