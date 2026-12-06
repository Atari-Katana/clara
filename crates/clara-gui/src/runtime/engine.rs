use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

use clara_soul::adapter::{CancellationToken, SharedInferenceScheduler, SoulEvent};
use clara_soul::beacons::{BeaconStore, RecallBeacon};
use clara_soul::config::{
    InlinePersonaConfig, PersonaManager, PersonaSnapshot, PersonaStyle, PersonalityFile,
};
use clara_soul::coordinator::{DesktopUiState, SoulCoordinator, SoulTurnRequest};
use clara_soul::diagnostics::{run_diagnostics_with_llm, DiagnosticsReport};
use clara_soul::embeddings::LexicalOnlyProvider;
use clara_soul::library::{LibraryDaemon, LibraryDaemonConfig, ScanReport};
use clara_soul::memory::{MemoryScope, RetentionGovernor, ShortTermMemory, StoredTurn};
use clara_soul::retrieval::{RetrievalFilter, RetrievalReport};
use clara_soul::storage::SoulStore;

use super::config::{build_backend, load_soul_config};
use super::types::{
    BackendDescriptor, DaemonUiStatus, GuiLaunchConfig, MemoryItemSummary, SessionSummary,
    TurnStreamUpdate,
};

/// Real backend runtime bridging GPUI to `SoulCoordinator`, SQLite `SoulStore`, and `LibraryDaemon`.
pub struct ClaraRuntime {
    launch: Mutex<GuiLaunchConfig>,
    coordinator: Mutex<Arc<SoulCoordinator>>,
    backend_desc: Mutex<BackendDescriptor>,
    tokio_rt: tokio::runtime::Runtime,
    daemon: Mutex<Option<LibraryDaemon>>,
    turn_counter: AtomicU64,
}

fn build_coordinator_from_launch(
    launch: &GuiLaunchConfig,
) -> Result<(Arc<SoulCoordinator>, BackendDescriptor), String> {
    let cfg = load_soul_config(&launch.config_dir);
    let store = SoulStore::open(&launch.db_path)
        .map_err(|e| format!("failed to open SQLite store {}: {e}", launch.db_path.display()))?;
    let (backend, desc) = build_backend(launch, &cfg)?;
    let mut persona = PersonaManager::load(
        launch.config_dir.clone(),
        &cfg.personality_file,
        cfg.inline_persona.clone(),
    );
    let snap = persona.snapshot();
    let prompt_tokens = backend
        .count_tokens(&snap.chat_prompt)
        .unwrap_or_else(|| snap.chat_prompt.chars().count().div_ceil(4));
    if prompt_tokens > backend.context_window() / 2 {
        persona = PersonaManager::load(
            PathBuf::from(".dreadnought-compact-persona"),
            &cfg.personality_file,
            Some(InlinePersonaConfig {
                name: Some(snap.name),
                biography: Some(snap.biography),
                chat_prompt: Some("You are Clara Pennington.".into()),
                cognitive_prompt: Some(snap.cognitive_prompt),
            }),
        );
    }
    let embedder = Arc::new(LexicalOnlyProvider::new(
        "Desktop local lexical+FTS5 mode (no external ONNX/HTTP embedder provisioned)",
        "gui_lex_v1",
    ));
    let scheduler = Arc::new(SharedInferenceScheduler::new(backend));
    let coord = Arc::new(SoulCoordinator::new(
        cfg, store, persona, embedder, None, scheduler,
    ));
    Ok((coord, desc))
}

impl ClaraRuntime {
    /// Opens durable storage, initializes inference backend + coordinator, and restores sessions.
    pub fn open(launch: GuiLaunchConfig) -> Result<Self, String> {
        let tokio_rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| format!("failed to build Tokio runtime: {e}"))?;
        let (coord, desc) = build_coordinator_from_launch(&launch)?;

        coord.with_store(|store| {
            let existing = ShortTermMemory::restore_latest_session(store, 1)
                .map_err(|e| e.to_string())?;
            if existing.is_none() {
                ShortTermMemory::ensure_session(store, "gui_session_1", None)
                    .map_err(|e| e.to_string())?;
            }
            Ok::<_, String>(())
        })?;

        Ok(Self {
            launch: Mutex::new(launch),
            coordinator: Mutex::new(coord),
            backend_desc: Mutex::new(desc),
            tokio_rt,
            daemon: Mutex::new(None),
            turn_counter: AtomicU64::new(1),
        })
    }

    fn coordinator(&self) -> Arc<SoulCoordinator> {
        Arc::clone(&self.coordinator.lock().unwrap())
    }

    pub fn launch_config(&self) -> GuiLaunchConfig {
        self.launch.lock().unwrap().clone()
    }

    pub fn backend_descriptor(&self) -> BackendDescriptor {
        self.backend_desc.lock().unwrap().clone()
    }

    pub fn ui_state(&self) -> DesktopUiState {
        self.coordinator().ui_state()
    }

    /// Rebuilds the coordinator with updated backend or directory settings, preserving working
    /// state if validation or weight loading fails.
    pub fn reconnect_backend(&self, updated: GuiLaunchConfig) -> Result<BackendDescriptor, String> {
        let _ = self.stop_daemon();
        let (new_coord, new_desc) = build_coordinator_from_launch(&updated)?;
        new_coord.with_store(|store| {
            let existing = ShortTermMemory::restore_latest_session(store, 1)
                .map_err(|e| e.to_string())?;
            if existing.is_none() {
                ShortTermMemory::ensure_session(store, "gui_session_1", None)
                    .map_err(|e| e.to_string())?;
            }
            Ok::<_, String>(())
        })?;
        *self.coordinator.lock().unwrap() = new_coord;
        *self.backend_desc.lock().unwrap() = new_desc.clone();
        *self.launch.lock().unwrap() = updated;
        Ok(new_desc)
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionSummary>, String> {
        self.coordinator().with_store(|store| {
            let conn = store.conn();
            let mut stmt = conn
                .prepare(
                    "SELECT s.session_id, s.updated_at, s.active_project,
                            (SELECT COUNT(*) FROM turns t WHERE t.session_id = s.session_id),
                            COALESCE((SELECT t2.plain_preview FROM turns t2
                                      WHERE t2.session_id = s.session_id
                                      ORDER BY t2.seq DESC, t2.rowid DESC LIMIT 1), '')
                     FROM sessions s
                     ORDER BY s.updated_at DESC, s.rowid DESC",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([], |r| {
                    Ok(SessionSummary {
                        session_id: r.get(0)?,
                        updated_at: r.get(1)?,
                        active_project: r.get(2)?,
                        turn_count: r.get::<_, i64>(3)?.max(0) as usize,
                        preview: r.get(4)?,
                    })
                })
                .map_err(|e| e.to_string())?;
            rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
        })
    }

    pub fn create_session(&self, session_id: &str, active_project: Option<&str>) -> Result<(), String> {
        let trimmed = session_id.trim();
        if trimmed.is_empty() {
            return Err("session_id cannot be empty".into());
        }
        self.coordinator().with_store(|store| {
            ShortTermMemory::ensure_session(store, trimmed, active_project)
                .map_err(|e| e.to_string())
        })
    }

    pub fn load_session_turns(&self, session_id: &str, limit: usize) -> Result<Vec<StoredTurn>, String> {
        self.coordinator().with_store(|store| {
            let mut turns = ShortTermMemory::page_turns(store, session_id, None, limit)
                .map_err(|e| e.to_string())?;
            turns.sort_by_key(|t| t.seq);
            Ok(turns)
        })
    }

    /// Starts a real streaming turn on a dedicated worker thread, pushing live `SoulEvent` updates.
    pub fn start_turn(
        &self,
        session_id: String,
        user_message: String,
        allowed_scopes: Vec<MemoryScope>,
        is_nvsr_fiction: bool,
        max_output_tokens: usize,
    ) -> (CancellationToken, mpsc::Receiver<TurnStreamUpdate>) {
        let seq = self.turn_counter.fetch_add(1, Ordering::Relaxed);
        let cancel = CancellationToken::new();
        let req = SoulTurnRequest {
            session_id,
            request_id: format!("gui_req_{seq}"),
            turn_id: format!("gui_turn_{seq}"),
            user_message,
            allowed_scopes,
            active_project: None,
            is_nvsr_fiction,
            max_output_tokens: max_output_tokens.max(1),
            cancellation: cancel.clone(),
            operational_evidence: Vec::new(),
        };

        let (tx, rx) = mpsc::channel::<TurnStreamUpdate>();
        let coord = self.coordinator();
        let dispatch = tracing::dispatcher::get_default(|d| d.clone());

        std::thread::spawn(move || {
            tracing::dispatcher::with_default(&dispatch, || {
                let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel::<SoulEvent>();
                let fwd_tx = tx.clone();
                let forwarder = std::thread::spawn(move || {
                    while let Some(ev) = ev_rx.blocking_recv() {
                        if fwd_tx.send(TurnStreamUpdate::Event(ev)).is_err() {
                            break;
                        }
                    }
                });
                let result = coord
                    .handle_turn_streaming(req, Some(ev_tx), None)
                    .map_err(|e| e.to_string());
                let _ = forwarder.join();
                let _ = tx.send(TurnStreamUpdate::Finished(Box::new(result)));
            });
        });

        (cancel, rx)
    }

    pub fn refresh_library(&self) -> Result<ScanReport, String> {
        let lib_dir = self.launch.lock().unwrap().library_dir.clone();
        self.coordinator()
            .refresh_library(&lib_dir, None)
            .map_err(|e| e.to_string())
    }

    pub fn start_daemon(&self) -> Result<DaemonUiStatus, String> {
        let mut guard = self.daemon.lock().unwrap();
        if let Some(ref d) = *guard {
            return Ok(DaemonUiStatus {
                running: true,
                stats: d.stats(),
            });
        }
        let lib_dir = self.launch.lock().unwrap().library_dir.clone();
        let coord = self.coordinator();
        let cfg = load_soul_config(&self.launch.lock().unwrap().config_dir);
        let daemon_cfg = LibraryDaemonConfig::new(lib_dir, cfg.library);
        let started = self.tokio_rt.block_on(async {
            let d = coord
                .start_library_daemon_with_config(daemon_cfg, None)
                .map_err(|e| e.to_string())?;
            let _ = d.trigger_reconcile().await;
            Ok::<_, String>(d)
        })?;
        let stats = started.stats();
        *guard = Some(started);
        Ok(DaemonUiStatus {
            running: true,
            stats,
        })
    }

    pub fn stop_daemon(&self) -> DaemonUiStatus {
        let taken = self.daemon.lock().unwrap().take();
        if let Some(daemon) = taken {
            let final_stats = daemon.stats();
            self.tokio_rt.block_on(async { daemon.shutdown().await });
            DaemonUiStatus {
                running: false,
                stats: final_stats,
            }
        } else {
            DaemonUiStatus::default()
        }
    }

    pub fn daemon_status(&self) -> DaemonUiStatus {
        let guard = self.daemon.lock().unwrap();
        if let Some(ref d) = *guard {
            DaemonUiStatus {
                running: true,
                stats: d.stats(),
            }
        } else {
            DaemonUiStatus::default()
        }
    }

    pub fn list_memory_items(&self, limit: usize) -> Result<Vec<MemoryItemSummary>, String> {
        self.coordinator().with_store(|store| {
            let mut stmt = store
                .conn()
                .prepare(
                    "SELECT id, source_kind, scope, visibility, verification_status,
                            text_content, superseded_by, observed_at
                     FROM memory_items
                     ORDER BY observed_at DESC, rowid DESC
                     LIMIT ?1",
                )
                .map_err(|e| e.to_string())?;
            let rows = stmt
                .query_map([limit as i64], |r| {
                    Ok(MemoryItemSummary {
                        id: r.get(0)?,
                        source_kind: r.get(1)?,
                        scope: r.get(2)?,
                        visibility: r.get(3)?,
                        verification_status: r.get(4)?,
                        text_content: r.get(5)?,
                        superseded_by: r.get(6)?,
                        observed_at: r.get(7)?,
                    })
                })
                .map_err(|e| e.to_string())?;
            rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())
        })
    }

    pub fn list_beacons(&self) -> Result<Vec<RecallBeacon>, String> {
        self.coordinator()
            .with_store(|store| BeaconStore::list_beacons(store).map_err(|e| e.to_string()))
    }

    pub fn forget_memory_item(&self, target_key: &str, scope: &str) -> Result<(), String> {
        self.coordinator().with_store(|store| {
            let existing: i64 = store
                .conn()
                .query_row("SELECT COUNT(*) FROM forget_manifest", [], |r| r.get(0))
                .map_err(|e| e.to_string())?;
            let gov = RetentionGovernor {
                deletion_allowance: (existing.max(0) as usize) + 1,
            };
            gov.forget_item(
                store,
                target_key,
                scope,
                "Forgotten via Clara GPUI Memory Inspector",
                "gui_user",
            )
            .map_err(|e| e.to_string())
        })
    }

    pub fn search_memory(
        &self,
        query: &str,
        allowed_scopes: Vec<MemoryScope>,
    ) -> Result<RetrievalReport, String> {
        let filter = RetrievalFilter {
            allowed_scopes,
            ..Default::default()
        };
        self.coordinator().search_memory(query, &filter)
    }

    pub fn run_diagnostics(&self) -> DiagnosticsReport {
        let launch = self.launch_config();
        run_diagnostics_with_llm(
            &launch.config_dir,
            None,
            launch.llm_dir.as_deref(),
            launch.draft_dir.as_deref(),
        )
    }

    pub fn reload_persona(&self) -> Result<PersonaSnapshot, String> {
        self.coordinator().reload_persona()
    }

    pub fn save_persona(
        &self,
        name: &str,
        biography: &str,
        chat_prompt: &str,
        cognitive_prompt: &str,
    ) -> Result<PersonaSnapshot, String> {
        let snap = self.coordinator().ui_state().active_persona;
        let file = PersonalityFile {
            schema_version: 1,
            name: name.to_string(),
            biography: biography.to_string(),
            chat_prompt_file: "personas/clara/chat.md".into(),
            cognitive_prompt_file: "personas/clara/cognitive.md".into(),
            style: PersonaStyle {
                warmth: snap.style.warmth,
                humor: snap.style.humor,
                verbosity: snap.style.verbosity,
                period_flavor: snap.style.period_flavor,
            },
        };
        self.coordinator()
            .save_persona(&file, chat_prompt, cognitive_prompt)
    }
}

impl Drop for ClaraRuntime {
    fn drop(&mut self) {
        let _ = self.stop_daemon();
    }
}
