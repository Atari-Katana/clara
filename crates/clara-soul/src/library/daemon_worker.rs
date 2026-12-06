use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use tokio::sync::{mpsc as tokio_mpsc, Semaphore};

use crate::adapter::CancellationToken;
use crate::storage::SoulStore;

use super::daemon::{LibraryDaemon, LibraryDaemonConfig, LibraryDaemonStats};
use super::ingest_publish::ingest_single_file_shared;
use super::ingest_scan::{
    collect_files_bounded, compute_doc_id, mark_doc_missing_at_source, reconcile_missing_under_root,
};
use super::{IngestionStatus, LibraryError, LibraryWatcher};

pub(super) struct DaemonRunCtx<'a> {
    pub store: &'a Arc<Mutex<SoulStore>>,
    pub config: &'a LibraryDaemonConfig,
    pub semaphore: &'a Arc<Semaphore>,
    pub stats: &'a Arc<Mutex<LibraryDaemonStats>>,
    pub cancellation: &'a CancellationToken,
    pub dispatch: &'a tracing::Dispatch,
}

impl LibraryDaemon {
    pub(super) fn maybe_attach_watcher(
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

    pub(super) async fn run_bounded_file_batch(
        ctx: &DaemonRunCtx<'_>,
        canon_root: &Path,
        paths: Vec<PathBuf>,
    ) {
        let mut handles = Vec::with_capacity(paths.len());
        for path in paths {
            if ctx.cancellation.is_cancelled() {
                break;
            }
            let Ok(permit) = Arc::clone(ctx.semaphore).acquire_owned().await else {
                break;
            };
            let store = Arc::clone(ctx.store);
            let canon_root = canon_root.to_path_buf();
            let settings = ctx.config.settings.clone();
            let chunk_max_chars = ctx.config.chunk_max_chars;
            let timeout_dur = ctx.config.per_file_timeout;
            let stats = Arc::clone(ctx.stats);
            let path_for_err = path.clone();
            let task_dispatch = ctx.dispatch.clone();

            handles.push(tokio::spawn(async move {
                let blocking = tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    tracing::dispatcher::with_default(&task_dispatch, || {
                        let _span = tracing::info_span!(
                            target: "clara_soul::library",
                            "library.daemon_ingest_file"
                        )
                        .entered();
                        ingest_single_file_shared(
                            &store,
                            &canon_root,
                            &path,
                            &settings,
                            chunk_max_chars,
                        )
                    })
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

    pub(super) async fn run_reconcile(ctx: &DaemonRunCtx<'_>) {
        if !ctx.config.root.exists() {
            if let Ok(mut s) = ctx.stats.lock() {
                s.reconcile_runs += 1;
            }
            return;
        }
        let canon_root = match fs::canonicalize(&ctx.config.root) {
            Ok(p) => p,
            Err(e) => {
                if let Ok(mut s) = ctx.stats.lock() {
                    s.reconcile_runs += 1;
                    s.last_error = Some(format!("canonicalize {}: {e}", ctx.config.root.display()));
                }
                return;
            }
        };

        let scan_root = canon_root.clone();
        let scan_dispatch = ctx.dispatch.clone();
        let files = match tokio::task::spawn_blocking(move || {
            tracing::dispatcher::with_default(&scan_dispatch, || {
                let _span = tracing::info_span!(
                    target: "clara_soul::library",
                    "library.daemon_reconcile_scan"
                )
                .entered();
                let mut out = Vec::new();
                collect_files_bounded(&scan_root, &scan_root, 0, &mut out)?;
                Ok::<_, LibraryError>(out)
            })
        })
        .await
        {
            Ok(Ok(f)) => f,
            Ok(Err(e)) => {
                if let Ok(mut s) = ctx.stats.lock() {
                    s.reconcile_runs += 1;
                    s.last_error = Some(e.to_string());
                }
                return;
            }
            Err(e) => {
                if let Ok(mut s) = ctx.stats.lock() {
                    s.reconcile_runs += 1;
                    s.last_error = Some(format!("directory scan panicked: {e}"));
                }
                return;
            }
        };

        let mut seen_paths = HashSet::with_capacity(files.len() * 2);
        for p in &files {
            seen_paths.insert(p.to_string_lossy().into_owned());
            if let Ok(canon) = fs::canonicalize(p) {
                seen_paths.insert(canon.to_string_lossy().into_owned());
            }
        }

        Self::run_bounded_file_batch(ctx, &canon_root, files).await;

        if ctx.cancellation.is_cancelled() {
            return;
        }

        let store_clone = Arc::clone(ctx.store);
        let root_clone = canon_root;
        let missing_dispatch = ctx.dispatch.clone();
        let missing_res = tokio::task::spawn_blocking(move || {
            tracing::dispatcher::with_default(&missing_dispatch, || {
                let mut guard = store_clone
                    .lock()
                    .map_err(|_| LibraryError::Io("SoulStore mutex poisoned".into()))?;
                reconcile_missing_under_root(&mut guard, &root_clone, &seen_paths)
            })
        })
        .await;

        if let Ok(mut s) = ctx.stats.lock() {
            s.reconcile_runs += 1;
            match missing_res {
                Ok(Ok(n)) => s.missing_marked += n as u64,
                Ok(Err(e)) => s.last_error = Some(e.to_string()),
                Err(e) => s.last_error = Some(format!("reconcile missing panicked: {e}")),
            }
        }
    }

    pub(super) async fn process_watch_batch(ctx: &DaemonRunCtx<'_>, raw_paths: Vec<PathBuf>) {
        if !ctx.config.root.exists() {
            return;
        }
        let Ok(canon_root) = fs::canonicalize(&ctx.config.root) else {
            return;
        };

        let mut unique = HashSet::new();
        let mut seen_ingest = HashSet::new();
        let mut to_ingest = Vec::new();
        let mut maybe_deleted = Vec::new();

        for p in raw_paths {
            if !unique.insert(p.clone()) {
                continue;
            }
            match fs::symlink_metadata(&p) {
                Ok(meta) => {
                    if meta.is_file() || meta.file_type().is_symlink() {
                        if seen_ingest.insert(p.clone()) {
                            to_ingest.push(p);
                        }
                    } else if meta.is_dir() {
                        let mut dir_files = Vec::new();
                        let _ = collect_files_bounded(&canon_root, &p, 0, &mut dir_files);
                        for df in dir_files {
                            if seen_ingest.insert(df.clone()) {
                                to_ingest.push(df);
                            }
                        }
                    }
                }
                Err(_) => {
                    maybe_deleted.push(p);
                }
            }
        }

        if !to_ingest.is_empty() {
            Self::run_bounded_file_batch(ctx, &canon_root, to_ingest).await;
        }

        if !maybe_deleted.is_empty() {
            let store_clone = Arc::clone(ctx.store);
            let cfg_root = ctx.config.root.clone();
            let canon_root_clone = canon_root.clone();
            let deleted_dispatch = ctx.dispatch.clone();
            let missing_res = tokio::task::spawn_blocking(move || {
                tracing::dispatcher::with_default(&deleted_dispatch, || {
                let guard = store_clone
                    .lock()
                    .map_err(|_| LibraryError::Io("SoulStore mutex poisoned".into()))?;
                let now = SoulStore::now_secs();
                let mut deleted_prefixes = Vec::new();
                for p in maybe_deleted {
                    if fs::symlink_metadata(&p).is_err() {
                        deleted_prefixes.push(p.clone());
                        if let Ok(rel) = p.strip_prefix(&cfg_root) {
                            deleted_prefixes.push(canon_root_clone.join(rel));
                        }
                    }
                }
                if deleted_prefixes.is_empty() {
                    return Ok::<_, LibraryError>(0usize);
                }
                let active_docs: Vec<(String, String)> = {
                    let mut stmt = guard.conn().prepare(
                        "SELECT doc_id, source_path FROM documents WHERE available_at_source = 1",
                    )?;
                    let rows = stmt
                        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                        .collect::<Result<Vec<_>, _>>()?;
                    rows
                };
                let mut marked = 0usize;
                for (doc_id, src_path) in active_docs {
                    let src = Path::new(&src_path);
                    let matches = deleted_prefixes.iter().any(|del| {
                        src == del.as_path()
                            || src.starts_with(del.as_path())
                            || compute_doc_id(&del.to_string_lossy()) == doc_id
                    });
                    if matches {
                        mark_doc_missing_at_source(&guard, &doc_id, now)?;
                        marked += 1;
                    }
                }
                Ok::<_, LibraryError>(marked)
                })
            })
            .await;

            if let Ok(Ok(n)) = missing_res {
                if let Ok(mut s) = ctx.stats.lock() {
                    s.missing_marked += n as u64;
                }
            }
        }

        if let Ok(mut s) = ctx.stats.lock() {
            s.watch_batches += 1;
        }
    }
}
