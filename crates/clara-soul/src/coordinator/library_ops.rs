use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::adapter::CancellationToken;
use crate::embeddings::EmbeddingMode;
use crate::library::{
    list_document_statuses, scan_and_ingest_directory, LibraryDaemon, LibraryDaemonConfig,
    ScanReport,
};
use crate::retrieval::rebuild_vector_index_atomic;
use crate::storage::SoulStore;

use super::{DesktopUiState, SoulCoordinator, SoulError};

impl SoulCoordinator {
    /// Background-friendly library scan + optional vector index rebuild that yields to interactive chat.
    pub fn refresh_library(
        &self,
        library_dir: &Path,
        vector_index_path: Option<&Path>,
    ) -> Result<ScanReport, SoulError> {
        if self.scheduler.should_background_yield() {
            std::thread::yield_now();
        }
        let cfg = self.config.lock().unwrap().clone();
        let mut store = self.store.lock().unwrap();
        let report = scan_and_ingest_directory(&mut store, library_dir, &cfg.library, 900)
            .map_err(|e| SoulError::Other(e.to_string()))?;

        if let Some(vpath) = vector_index_path {
            if !matches!(self.embedder.mode(), EmbeddingMode::LexicalOnly { .. }) {
                let idx = rebuild_vector_index_atomic(&store, &*self.embedder, vpath)
                    .map_err(|e| SoulError::Other(e.to_string()))?;
                *self.vector_index.lock().unwrap() = Some(idx);
            }
        }
        Ok(report)
    }

    /// Starts an async Tokio [`LibraryDaemon`] against this coordinator's store and settings.
    pub fn start_library_daemon(
        &self,
        library_dir: PathBuf,
        vector_index_path: Option<PathBuf>,
    ) -> Result<LibraryDaemon, SoulError> {
        let cfg = self.config.lock().unwrap().clone();
        if let Some(vpath) = vector_index_path.as_deref() {
            if !matches!(self.embedder.mode(), EmbeddingMode::LexicalOnly { .. }) {
                let store = self.store.lock().unwrap();
                let idx = rebuild_vector_index_atomic(&store, &*self.embedder, vpath)
                    .map_err(|e| SoulError::Other(e.to_string()))?;
                *self.vector_index.lock().unwrap() = Some(idx);
            }
        }
        let daemon_cfg = LibraryDaemonConfig::new(library_dir, cfg.library);
        LibraryDaemon::start(Arc::clone(&self.store), daemon_cfg, None)
            .map_err(|e| SoulError::Other(e.to_string()))
    }

    /// Starts an async Tokio [`LibraryDaemon`] with custom daemon configuration and cancellation token.
    pub fn start_library_daemon_with_config(
        &self,
        daemon_cfg: LibraryDaemonConfig,
        cancellation: Option<CancellationToken>,
    ) -> Result<LibraryDaemon, SoulError> {
        LibraryDaemon::start(Arc::clone(&self.store), daemon_cfg, cancellation)
            .map_err(|e| SoulError::Other(e.to_string()))
    }

    /// Rebuilds and activates the coordinator's [`VectorIndex`] from the current SQLite store.
    pub fn sync_vector_index(&self, vector_index_path: &Path) -> Result<usize, SoulError> {
        if matches!(self.embedder.mode(), EmbeddingMode::LexicalOnly { .. }) {
            return Ok(0);
        }
        let store = self.store.lock().unwrap();
        let idx = rebuild_vector_index_atomic(&store, &*self.embedder, vector_index_path)
            .map_err(|e| SoulError::Other(e.to_string()))?;
        let count = idx.len();
        *self.vector_index.lock().unwrap() = Some(idx);
        Ok(count)
    }

    /// Returns a live snapshot of UI/diagnostics state for GPUI settings and inspection panels.
    pub fn ui_state(&self) -> DesktopUiState {
        let persona = self.persona.lock().unwrap();
        let store = self.store.lock().unwrap();
        let docs = list_document_statuses(&store).unwrap_or_default();
        DesktopUiState {
            active_persona: persona.snapshot(),
            persona_last_error: persona.last_error().map(|s| s.to_string()),
            embedding_mode: self.embedder.mode(),
            last_context_manifest: self.last_context_manifest.lock().unwrap().clone(),
            last_evidence_report: self.last_evidence_report.lock().unwrap().clone(),
            last_turn_stats: self.last_turn_stats.lock().unwrap().clone(),
            documents: docs,
            total_scheduler_dispatches: self.scheduler.total_dispatched(),
            last_storage_error: self.last_storage_error.lock().unwrap().clone(),
        }
    }

    /// Controlled read access to the underlying SQLite store for diagnostics/tests.
    pub fn with_store<R>(&self, f: impl FnOnce(&mut SoulStore) -> R) -> R {
        let mut store = self.store.lock().unwrap();
        f(&mut store)
    }

    /// Atomically saves updated personality files and reloads the active persona snapshot.
    pub fn save_persona(
        &self,
        file: &crate::config::PersonalityFile,
        chat_prompt: &str,
        cognitive_prompt: &str,
    ) -> Result<crate::config::PersonaSnapshot, String> {
        self.persona
            .lock()
            .map_err(|_| "persona lock poisoned".to_string())?
            .save_and_reload(file, chat_prompt, cognitive_prompt)
            .map_err(|e| e.to_string())
    }

    /// Runs a scoped hybrid FTS5 + vector search against the coordinator's store and active index.
    pub fn search_memory(
        &self,
        query: &str,
        filter: &crate::retrieval::RetrievalFilter,
    ) -> Result<crate::retrieval::RetrievalReport, String> {
        let store = self
            .store
            .lock()
            .map_err(|_| "store lock poisoned".to_string())?;
        let v_guard = self
            .vector_index
            .lock()
            .map_err(|_| "vector index lock poisoned".to_string())?;
        crate::retrieval::HybridRetriever::search(&store, &*self.embedder, v_guard.as_ref(), query, filter)
            .map_err(|e| e.to_string())
    }
}
