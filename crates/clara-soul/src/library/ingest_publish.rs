use std::path::Path;
use std::sync::{Arc, Mutex};

use rusqlite::params;

use crate::config::LibrarySettings;
use crate::storage::SoulStore;

use super::extract_pdf_docx::extract_blocks;
use super::extract_tables_chunk::chunk_extracted_blocks;
use super::ingest_prep::{
    check_existing_unchanged, make_failed_result, prepare_file_bytes, PreparedFile,
};
use super::ingest_scan::hex_sha256;
use super::{
    DocumentLocator, FileIngestionResult, IngestionStatus, LibraryError, EXTRACTOR_VERSION,
};

type ExtractedChunks = Vec<(String, DocumentLocator, usize, usize)>;

fn extract_and_chunk_prepared(
    prepared: &PreparedFile,
    max_extracted_bytes: usize,
    chunk_max_chars: usize,
) -> Result<(usize, ExtractedChunks), (IngestionStatus, String, usize)> {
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
    let _span = tracing::info_span!(
        target: "clara_soul::library",
        "library.publish_chunks",
        chunks = chunks.len()
    )
    .entered();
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

    // Clear unavailability on derived memory items and invalidate caches / beacons on update.
    tx.execute(
        "UPDATE memory_items SET unavailable_at_source = 0 WHERE source_id = ?1 AND unavailable_at_source = 1",
        params![prepared.doc_id],
    )?;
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

    let max_extracted_bytes = max_extracted_bytes_from_settings(settings);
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
pub(super) fn ingest_single_file_shared(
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

    let max_extracted_bytes = max_extracted_bytes_from_settings(settings);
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
    if let Some(unchanged) = check_existing_unchanged(&guard, &prepared)? {
        return Ok(unchanged);
    }
    publish_document_chunks(&mut guard, &prepared, total_extracted, &chunks)
}

fn max_extracted_bytes_from_settings(settings: &LibrarySettings) -> usize {
    usize::try_from(settings.max_extracted_mib.saturating_mul(1024 * 1024)).unwrap_or(usize::MAX)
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
           available_at_source = 1,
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
