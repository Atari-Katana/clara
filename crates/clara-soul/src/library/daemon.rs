use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc as tokio_mpsc, watch, Semaphore};
use tokio::task::JoinHandle;

use crate::adapter::CancellationToken;
use crate::config::LibrarySettings;
use crate::storage::SoulStore;

use super::{LibraryError, LibraryWatcher};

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

        let initial_watcher = if config.settings.enabled
            && config.settings.watch
            && config.root.exists()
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
        let dispatch = tracing::dispatcher::get_default(|d| d.clone());
        let join_handle = tokio::spawn(async move {
            let mut watcher = initial_watcher;
            let reconcile_secs = config.settings.reconcile_seconds.max(1);
            let mut reconcile_tick = tokio::time::interval(Duration::from_secs(reconcile_secs));
            reconcile_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            let mut cancel_poll_tick = tokio::time::interval(Duration::from_millis(50));
            cancel_poll_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            let ctx = super::daemon_worker::DaemonRunCtx {
                store: &store,
                config: &config,
                semaphore: &semaphore,
                stats: &task_stats,
                cancellation: &task_cancel,
                dispatch: &dispatch,
            };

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
                            Self::run_reconcile(&ctx).await;
                        }
                    }
                    _ = reconcile_tick.tick() => {
                        Self::maybe_attach_watcher(&config, &watch_tx, &mut watcher, &task_stats);
                        if config.settings.enabled {
                            Self::run_reconcile(&ctx).await;
                        }
                    }
                    Some(paths) = watch_rx.recv() => {
                        if !config.settings.enabled {
                            continue;
                        }
                        if paths.is_empty() {
                            Self::run_reconcile(&ctx).await;
                        } else {
                            Self::process_watch_batch(&ctx, paths).await;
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
