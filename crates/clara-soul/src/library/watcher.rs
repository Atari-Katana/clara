use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use notify_debouncer_mini::notify::RecursiveMode;
use notify_debouncer_mini::{new_debouncer, DebounceEventResult, DebouncedEventBatch};
use tokio::sync::mpsc as tokio_mpsc;

use super::LibraryError;

/// Debounced filesystem watcher producing rescan/changed-path notifications for `library`.
pub struct LibraryWatcher {
    _debouncer: notify_debouncer_mini::Debouncer<notify_debouncer_mini::notify::RecommendedWatcher>,
    rx: Option<mpsc::Receiver<Vec<PathBuf>>>,
}

impl LibraryWatcher {
    fn start_with_forwarder<F>(
        root: &Path,
        debounce_ms: u64,
        on_batch: F,
    ) -> Result<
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

    pub(super) fn start_tokio_channel(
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
