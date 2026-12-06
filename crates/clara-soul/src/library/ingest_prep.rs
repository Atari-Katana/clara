use std::fs;
use std::io::Read;
use std::path::Path;
use std::time::SystemTime;

use rusqlite::{params, OptionalExtension};

use crate::config::LibrarySettings;
use crate::storage::SoulStore;

use super::ingest_scan::{compute_doc_id, hex_sha256};
use super::{FileIngestionResult, IngestionStatus, LibraryError, SupportedFormat};

pub(super) struct PreparedFile {
    pub(super) doc_id: String,
    pub(super) canon_str: String,
    pub(super) format: SupportedFormat,
    pub(super) bytes: Vec<u8>,
    pub(super) content_hash: String,
}

pub(super) struct EarlyIngestionOutcome {
    pub(super) result: FileIngestionResult,
    pub(super) persist_status: bool,
}

pub(super) fn make_failed_result(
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

#[allow(clippy::result_large_err)]
pub(super) fn prepare_file_bytes(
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

    let meta_before = fs::metadata(&canon_file).map_err(|e| EarlyIngestionOutcome {
        result: make_failed_result(
            doc_id.clone(),
            canon_str.clone(),
            SupportedFormat::from_extension(&canon_file)
                .map_or("unknown", |f| f.as_str())
                .into(),
            io_error_status(&e),
            e.to_string(),
            0,
        ),
        persist_status: true,
    })?;
    if meta_before.is_dir() {
        return Err(EarlyIngestionOutcome {
            result: make_failed_result(
                doc_id,
                canon_str,
                "directory".into(),
                IngestionStatus::UnsupportedFormat,
                "path resolves to a directory".into(),
                0,
            ),
            persist_status: false,
        });
    }
    if !meta_before.is_file() {
        return Err(EarlyIngestionOutcome {
            result: make_failed_result(
                doc_id,
                canon_str,
                "special_file".into(),
                IngestionStatus::UnsupportedFormat,
                "path does not resolve to a regular file".into(),
                0,
            ),
            persist_status: false,
        });
    }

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

    let max_file_bytes = settings.max_file_mib.saturating_mul(1024 * 1024);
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

    let file = fs::File::open(&canon_file).map_err(|e| EarlyIngestionOutcome {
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
    let mut bytes = Vec::new();
    file.take(max_file_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| EarlyIngestionOutcome {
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
    if (bytes.len() as u64) > max_file_bytes {
        let warn = format!(
            "file size {} exceeds limit {} bytes",
            bytes.len(),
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

    // Recheck stability after read to avoid ingesting half-written files; fail closed on stat error.
    let meta_after = fs::metadata(&canon_file).map_err(|e| EarlyIngestionOutcome {
        result: make_failed_result(
            doc_id.clone(),
            canon_str.clone(),
            format.as_str().into(),
            IngestionStatus::UnstableFile,
            format!("post-read stat failed: {e}"),
            0,
        ),
        persist_status: false,
    })?;
    {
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

pub(super) fn check_existing_unchanged(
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
                "UPDATE documents SET available_at_source = 1, warnings = '', updated_at = ?1 WHERE doc_id = ?2",
                params![SoulStore::now_secs(), prepared.doc_id],
            )?;
            store.conn().execute(
                "UPDATE memory_items SET unavailable_at_source = 0 WHERE source_id = ?1 AND unavailable_at_source = 1",
                params![prepared.doc_id],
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
