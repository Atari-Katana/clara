use std::fs;
use std::sync::Arc;
use std::time::Duration;

use clara_soul::adapter::{DreadnoughtInferenceBackend, SharedInferenceScheduler};
use clara_soul::config::{LibrarySettings, PersonaManager, SoulConfig};
use clara_soul::coordinator::SoulCoordinator;
use clara_soul::embeddings::LexicalOnlyProvider;
use clara_soul::library::{
    ingest_single_file, list_document_statuses, scan_and_ingest_directory, IngestionStatus,
    LibraryDaemonConfig,
};
use clara_soul::retrieval::{HybridRetriever, RetrievalFilter};
use clara_soul::storage::SoulStore;
use dreadnought_rotorquant::Mode as RotorQuantMode;

use crate::temp_dir;

#[test]
fn live_library_daemon_detects_dropped_files_and_shuts_down_cleanly() {
    let dir = temp_dir("daemon_live");
    let lib = dir.join("library");
    fs::create_dir_all(&lib).unwrap();

    let mut cfg = SoulConfig::default();
    cfg.library.reconcile_seconds = 60;
    cfg.library.watch = true;
    let store = SoulStore::open(&dir.join("soul.db")).unwrap();
    let backend = Arc::new(DreadnoughtInferenceBackend::new(
        RotorQuantMode::Rq3Iso,
        42,
        777,
    ));
    let sched = Arc::new(SharedInferenceScheduler::new(backend));
    let embedder = Arc::new(LexicalOnlyProvider::new("test", "chk1"));
    let coord = SoulCoordinator::new(
        cfg.clone(),
        store,
        PersonaManager::load(dir.clone(), "personality.toml", None),
        embedder,
        None,
        sched,
    );

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let mut daemon_cfg = LibraryDaemonConfig::new(lib.clone(), cfg.library.clone());
        daemon_cfg.watch_debounce_ms = 60;
        let daemon = coord
            .start_library_daemon_with_config(daemon_cfg, None)
            .unwrap();

        // Trigger initial reconcile, then drop an HTML file and wait for watcher ingestion
        daemon.trigger_reconcile().await.unwrap();
        tokio::time::sleep(Duration::from_millis(80)).await;

        fs::write(
            lib.join("dropped.html"),
            "<html><body><h1>Live Drop</h1><p>LibraryDaemon watched this HTML file.</p></body></html>",
        )
        .unwrap();

        let mut ingested = false;
        for _ in 0..40 {
            let docs = coord.ui_state().documents;
            if docs
                .iter()
                .any(|d| d.source_path.ends_with("dropped.html") && d.status == "ok")
            {
                ingested = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(ingested, "LibraryDaemon did not ingest dropped.html via watcher");

        let stats = daemon.stats();
        assert!(stats.files_ingested >= 1);
        daemon.shutdown().await;
    });

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn directory_symlink_escape_and_dotdot_path_traversal_are_blocked() {
    let dir = temp_dir("escape_guards");
    let lib = dir.join("library");
    let outside_dir = dir.join("outside_dir");
    fs::create_dir_all(&lib).unwrap();
    fs::create_dir_all(&outside_dir).unwrap();

    fs::write(
        lib.join("inside.txt"),
        "Authorized local documentation inside root.\n",
    )
    .unwrap();
    fs::write(
        outside_dir.join("secret.txt"),
        "OUTSIDE_DIR_SECRET_TOKEN must never be ingested.\n",
    )
    .unwrap();
    let outside_file = dir.join("outside_secret.txt");
    fs::write(
        &outside_file,
        "OUTSIDE_DOTDOT_SECRET_TOKEN must never be ingested.\n",
    )
    .unwrap();

    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside_dir, lib.join("escape_dir")).unwrap();

    let mut store = SoulStore::open_in_memory().unwrap();
    let settings = LibrarySettings::default();
    let report = scan_and_ingest_directory(&mut store, &lib, &settings, 500).unwrap();
    assert_eq!(report.ingested, 1);

    let lex = LexicalOnlyProvider::new("test", "chk1");
    #[cfg(unix)]
    {
        assert!(report.failed >= 1);
        let statuses = list_document_statuses(&store).unwrap();
        assert!(statuses
            .iter()
            .any(|s| s.source_path.ends_with("escape_dir") && s.status == "path_escape"));
        assert!(!statuses.iter().any(|s| s.source_path.contains("secret.txt")));

        let dir_hit = HybridRetriever::search(
            &store,
            &lex,
            None,
            "OUTSIDE_DIR_SECRET_TOKEN",
            &RetrievalFilter::default(),
        )
        .unwrap();
        assert!(dir_hit.results.is_empty());
    }

    // Direct ingest_single_file call with `..` traversal escaping canon_root
    let canon_lib = fs::canonicalize(&lib).unwrap();
    let traversal = lib.join("../outside_secret.txt");
    let dotdot_res =
        ingest_single_file(&mut store, &canon_lib, &traversal, &settings, 500).unwrap();
    assert_eq!(dotdot_res.status, IngestionStatus::PathEscape);

    let statuses_after = list_document_statuses(&store).unwrap();
    assert!(statuses_after
        .iter()
        .any(|s| s.source_path.contains("outside_secret.txt") && s.status == "path_escape"));
    let dotdot_hit = HybridRetriever::search(
        &store,
        &lex,
        None,
        "OUTSIDE_DOTDOT_SECRET_TOKEN",
        &RetrievalFilter::default(),
    )
    .unwrap();
    assert!(dotdot_hit.results.is_empty());

    let _ = fs::remove_dir_all(&dir);
}
