use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use zip::CompressionMethod;

use crate::adapter::CancellationToken;
use crate::config::LibrarySettings;
use crate::storage::SoulStore;

use super::super::*;
use super::{build_odt_bytes, make_temp_dir};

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
    // Long reconcile interval so ODT ingestion below proves LibraryWatcher event processing!
    let settings = LibrarySettings {
        reconcile_seconds: 60,
        workers: 2,
        ..Default::default()
    };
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
    assert!(
        ingested_initial,
        "expected initial reconcile to ingest .htm file"
    );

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
    assert!(
        odt_seen,
        "expected LibraryDaemon watcher to ingest new ODT file"
    );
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
    assert!(
        marked_missing,
        "expected deleted .htm file to be marked unavailable_at_source"
    );

    daemon.shutdown().await;
    assert!(cancel.is_cancelled());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn reconcile_missing_does_not_affect_sibling_prefix_directories() {
    let base = make_temp_dir("sibling_prefix");
    let lib1 = base.join("lib");
    let lib2 = base.join("lib_archive");
    fs::create_dir_all(&lib1).unwrap();
    fs::create_dir_all(&lib2).unwrap();
    fs::write(lib1.join("a.txt"), "alpha content").unwrap();
    fs::write(lib2.join("b.txt"), "beta content").unwrap();

    let mut store = SoulStore::open_in_memory().unwrap();
    let settings = LibrarySettings::default();
    assert_eq!(
        scan_and_ingest_directory(&mut store, &lib2, &settings, 500)
            .unwrap()
            .ingested,
        1
    );

    let rep1 = scan_and_ingest_directory(&mut store, &lib1, &settings, 500).unwrap();
    assert_eq!(rep1.ingested, 1);
    assert_eq!(rep1.missing_marked, 0);

    let statuses = list_document_statuses(&store).unwrap();
    assert!(statuses.iter().all(|s| s.available_at_source));
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn restoring_missing_file_clears_warning_and_memory_unavailable_flag() {
    use crate::memory::{LongTermMemory, MemoryRecord, MemoryScope, SourceKind};

    let dir = make_temp_dir("restore_missing");
    let file_path = dir.join("spec.txt");
    fs::write(&file_path, "Clara library spec v1").unwrap();

    let mut store = SoulStore::open_in_memory().unwrap();
    let settings = LibrarySettings::default();
    let rep1 = scan_and_ingest_directory(&mut store, &dir, &settings, 500).unwrap();
    assert_eq!(rep1.ingested, 1);
    let doc_id = rep1.results[0].doc_id.clone();

    let mem = MemoryRecord {
        id: "mem_from_spec".into(),
        source_kind: SourceKind::ImportedClaim,
        source_id: doc_id.clone(),
        source_revision: "1".into(),
        content_hash: MemoryRecord::compute_content_hash("Clara library spec v1"),
        scope: MemoryScope::Operational,
        observed_at: 100,
        valid_from: 100,
        valid_until: None,
        verification_status: "imported".into(),
        superseded_by: None,
        confidence_hint: 0.9,
        visibility: "visible".into(),
        text_content: "Clara library spec v1".into(),
        unavailable_at_source: false,
    };
    assert!(LongTermMemory::upsert_item(&mut store, &mem, 64, false).unwrap());

    // Delete file -> marked missing_at_source and memory_items.unavailable_at_source = 1
    fs::remove_file(&file_path).unwrap();
    let rep2 = scan_and_ingest_directory(&mut store, &dir, &settings, 500).unwrap();
    assert_eq!(rep2.missing_marked, 1);
    let unavail: i64 = store
        .conn()
        .query_row(
            "SELECT unavailable_at_source FROM memory_items WHERE id = 'mem_from_spec'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(unavail, 1);

    // Restore identical content -> Unchanged clears missing_at_source warning and unavailable_at_source
    fs::write(&file_path, "Clara library spec v1").unwrap();
    let rep3 = scan_and_ingest_directory(&mut store, &dir, &settings, 500).unwrap();
    assert_eq!(rep3.unchanged, 1);
    let row = list_document_statuses(&store)
        .unwrap()
        .into_iter()
        .find(|r| r.doc_id == doc_id)
        .unwrap();
    assert!(row.available_at_source);
    assert_eq!(row.warnings, "");
    let unavail_after_unchanged: i64 = store
        .conn()
        .query_row(
            "SELECT unavailable_at_source FROM memory_items WHERE id = 'mem_from_spec'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(unavail_after_unchanged, 0);

    // Delete again, then restore with corrupt bytes -> record_file_status sets available_at_source = true
    fs::remove_file(&file_path).unwrap();
    assert_eq!(
        scan_and_ingest_directory(&mut store, &dir, &settings, 500)
            .unwrap()
            .missing_marked,
        1
    );
    fs::write(&file_path, [0xff, 0xfe, 0xfd]).unwrap();
    let rep4 = scan_and_ingest_directory(&mut store, &dir, &settings, 500).unwrap();
    assert_eq!(rep4.failed, 1);
    let corrupt_row = list_document_statuses(&store)
        .unwrap()
        .into_iter()
        .find(|r| r.doc_id == doc_id)
        .unwrap();
    assert!(corrupt_row.available_at_source);
    assert_eq!(corrupt_row.status, "encrypted_or_corrupt");

    // Restore with new valid text -> publish_document_chunks clears unavailable_at_source
    fs::write(&file_path, "Clara library spec v2").unwrap();
    let rep5 = scan_and_ingest_directory(&mut store, &dir, &settings, 500).unwrap();
    assert_eq!(rep5.ingested, 1);
    let unavail_after_update: i64 = store
        .conn()
        .query_row(
            "SELECT unavailable_at_source FROM memory_items WHERE id = 'mem_from_spec'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(unavail_after_update, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn symlink_to_internal_directory_does_not_persist_directory_document() {
    let dir = make_temp_dir("internal_dir_symlink");
    let sub = dir.join("subdir");
    fs::create_dir_all(&sub).unwrap();
    fs::write(sub.join("inside.txt"), "valid file inside subdir").unwrap();
    std::os::unix::fs::symlink(&sub, dir.join("alias_dir")).unwrap();

    let mut store = SoulStore::open_in_memory().unwrap();
    let rep = scan_and_ingest_directory(&mut store, &dir, &LibrarySettings::default(), 500)
        .unwrap();
    assert_eq!(rep.ingested, 1);

    let statuses = list_document_statuses(&store).unwrap();
    assert_eq!(statuses.len(), 1);
    assert!(statuses[0].source_path.ends_with("inside.txt"));
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn prepare_file_rejects_fifo_without_blocking() {
    let dir = make_temp_dir("fifo_reject");
    let canon_root = fs::canonicalize(&dir).unwrap();
    let fifo = dir.join("pipe.txt");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("mkfifo should run");
    assert!(status.success());

    let mut store = SoulStore::open_in_memory().unwrap();
    let direct =
        ingest_single_file(&mut store, &canon_root, &fifo, &LibrarySettings::default(), 500)
            .unwrap();
    assert_eq!(direct.status, IngestionStatus::UnsupportedFormat);

    std::os::unix::fs::symlink(&fifo, dir.join("pipe_link.txt")).unwrap();
    let rep = scan_and_ingest_directory(&mut store, &dir, &LibrarySettings::default(), 500)
        .unwrap();
    assert_eq!(rep.ingested, 0);
    assert_eq!(rep.failed, 1);
    assert_eq!(rep.results[0].status, IngestionStatus::UnsupportedFormat);
    let _ = fs::remove_dir_all(&dir);
}
