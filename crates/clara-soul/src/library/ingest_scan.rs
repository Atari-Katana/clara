use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::params;
use sha2::{Digest, Sha256};

use crate::config::LibrarySettings;
use crate::storage::SoulStore;

use super::ingest_publish::ingest_single_file;
use super::{DocumentStatusRow, IngestionStatus, LibraryError, ScanReport};

/// Scans `root`, extracts supported files safely, chunks via `text-splitter`,
/// and atomically publishes document versions in SQLite.
pub fn scan_and_ingest_directory(
    store: &mut SoulStore,
    root: &Path,
    settings: &LibrarySettings,
    chunk_max_chars: usize,
) -> Result<ScanReport, LibraryError> {
    let _span =
        tracing::info_span!(target: "clara_soul::library", "library.scan_directory").entered();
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
        seen_paths.insert(res.source_path.clone());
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

pub(super) fn reconcile_missing_under_root(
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

    let now = SoulStore::now_secs();
    let mut missing_marked = 0usize;
    for (doc_id, src_path) in active_docs {
        if !seen_paths.contains(&src_path) && Path::new(&src_path).starts_with(canon_root) {
            mark_doc_missing_at_source(store, &doc_id, now)?;
            missing_marked += 1;
        }
    }
    Ok(missing_marked)
}

pub(super) fn mark_doc_missing_at_source(
    store: &SoulStore,
    doc_id: &str,
    now: i64,
) -> Result<(), LibraryError> {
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

pub(super) fn collect_files_bounded(
    _canon_root: &Path,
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
            collect_files_bounded(_canon_root, &path, depth + 1, out)?;
        } else if sym_meta.is_file() {
            out.push(path);
        }
    }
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

pub(super) fn compute_doc_id(canonical_path: &str) -> String {
    let hex = hex_sha256(canonical_path.as_bytes());
    format!("doc_{}", &hex[..16])
}

pub(super) fn hex_sha256(bytes: &[u8]) -> String {
    let d: [u8; 32] = Sha256::digest(bytes).into();
    d.iter().map(|b| format!("{b:02x}")).collect()
}
