use crate::application::events::AppEventEnvelope;
use crate::application::lifecycle::ApplicationRuntime;
use crate::audio::{
    split_sentences, AudioDeviceInfo, SttEngine, TtsBackend, VadConfig,
};
use crate::configuration::AppConfig;
use crate::core::conversation::ChatMessage;
use crate::core::persona::{Persona, PersonaVoiceConfig};
use crate::core::state::StateIntegrityReport;
use crate::memory::memoria::{MemoriaBranchInfo, MemoriaDiffResult};
use crate::memory::orchestrator::{
    ExperienceDetailView, HistoryRange, PersonaInspectorSnapshot, SnapshotComparison,
};
use crate::memory::palace::{
    PalaceDiaryEntry, PalaceExperienceStore, PalaceKnowledgeTriple, PalaceRetrievalHit,
};
use crate::persistence::backup::{create_backup, restore_backup};
use crate::persistence::{PersonaDeletePolicy, PersonaStateRepository};
use crate::personality::bhava::{BhavaAuthority, EmotionalEventProposal};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use tokio::sync::mpsc;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub enum UiCommand {
    RefreshAll,
    SelectAndActivatePersona(Uuid),
    DeactivatePersona(Uuid),
    SavePersona(Persona),
    CreatePersona(Persona),
    DuplicatePersona(Uuid),
    DeletePersona(Uuid, PersonaDeletePolicy),
    ImportPersonaJson(String),
    SendUserMessage(String),
    StartMicRecording,
    StopMicRecording,
    CancelMicRecording,
    SpeakText {
        text: String,
        voice: PersonaVoiceConfig,
    },
    StopSpeaking,
    RefreshInspector {
        persona_id: Uuid,
        range: HistoryRange,
    },
    SubmitEmotionalEvent {
        persona_id: Uuid,
        proposal: EmotionalEventProposal,
    },
    InspectExperienceDetail {
        persona_id: Uuid,
        experience_id: Uuid,
    },
    CreateMemoriaSnapshot {
        persona_id: Uuid,
        name: String,
        description: String,
    },
    CompareMemoriaSnapshot {
        persona_id: Uuid,
        name: String,
    },
    CreateMemoriaBranch {
        persona_id: Uuid,
        name: String,
        from_snapshot: Option<String>,
    },
    DiffMemoriaBranch {
        persona_id: Uuid,
        name: String,
    },
    MergeMemoriaBranch {
        persona_id: Uuid,
        name: String,
    },
    ValidatedRollback {
        persona_id: Uuid,
        snapshot_name: String,
        reason: String,
    },
    RunGovernance(Uuid),
    SyncOutbox(Option<Uuid>),
    SearchPalace {
        persona_id: Uuid,
        query: String,
        room: Option<String>,
    },
    LoadDiaries {
        persona_id: Uuid,
    },
    QueryKnowledgeGraph {
        persona_id: Uuid,
        entity: String,
    },
    RunDiagnostics,
    SaveAppConfig(AppConfig),
    CreateBackup(PathBuf),
    RestoreBackup(PathBuf),
    RefreshAudioDevices,
    InitializeKokoro {
        allow_download: bool,
    },
    Shutdown,
}

#[derive(Debug, Clone)]
pub struct UiSharedState {
    pub config: AppConfig,
    pub personas: Vec<Persona>,
    pub active_persona: Option<Persona>,
    pub active_conversation_id: Option<Uuid>,
    pub messages: Vec<ChatMessage>,
    pub streaming_reply: String,
    pub is_generating: bool,
    pub is_recording: bool,
    pub is_speaking: bool,
    pub live_rms: f32,
    pub auto_speak: bool,
    pub inspector_persona_id: Option<Uuid>,
    pub inspector_range: HistoryRange,
    pub inspector: Option<PersonaInspectorSnapshot>,
    pub experience_detail: Option<ExperienceDetailView>,
    pub last_snapshot_diff: Option<SnapshotComparison>,
    pub last_branch_diff: Option<MemoriaDiffResult>,
    pub branches: Vec<MemoriaBranchInfo>,
    pub palace_hits: Vec<PalaceRetrievalHit>,
    pub palace_diaries: Vec<PalaceDiaryEntry>,
    pub palace_kg_triples: Vec<PalaceKnowledgeTriple>,
    pub integrity: Option<StateIntegrityReport>,
    pub audio_devices: Vec<AudioDeviceInfo>,
    pub audio_device_error: Option<String>,
    pub kokoro_voices: Vec<String>,
    pub event_log: VecDeque<AppEventEnvelope>,
    pub status_message: Option<String>,
    pub error_message: Option<String>,
}

impl UiSharedState {
    pub fn new(config: AppConfig) -> Self {
        Self {
            config,
            personas: Vec::new(),
            active_persona: None,
            active_conversation_id: None,
            messages: Vec::new(),
            streaming_reply: String::new(),
            is_generating: false,
            is_recording: false,
            is_speaking: false,
            live_rms: 0.0,
            auto_speak: false,
            inspector_persona_id: None,
            inspector_range: HistoryRange::AllAvailable,
            inspector: None,
            experience_detail: None,
            last_snapshot_diff: None,
            last_branch_diff: None,
            branches: Vec::new(),
            palace_hits: Vec::new(),
            palace_diaries: Vec::new(),
            palace_kg_triples: Vec::new(),
            integrity: None,
            audio_devices: Vec::new(),
            audio_device_error: None,
            kokoro_voices: crate::audio::DEFAULT_VOICE_PRESETS
                .iter()
                .map(|p| p.voice_id.to_string())
                .collect(),
            event_log: VecDeque::with_capacity(200),
            status_message: None,
            error_message: None,
        }
    }
}

pub struct UiBridge {
    pub runtime: Arc<ApplicationRuntime>,
    pub state: Arc<RwLock<UiSharedState>>,
    cmd_tx: mpsc::UnboundedSender<UiCommand>,
    tokio_rt: Arc<tokio::runtime::Runtime>,
}

impl UiBridge {
    pub fn start(
        tokio_rt: Arc<tokio::runtime::Runtime>,
        runtime: Arc<ApplicationRuntime>,
        egui_ctx: egui::Context,
    ) -> Self {
        let initial_cfg = runtime
            .config
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        let state = Arc::new(RwLock::new(UiSharedState::new(initial_cfg)));
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<UiCommand>();

        // EventBus subscriber updating the UI asynchronously on backend events
        let mut bus_rx = runtime.event_bus.subscribe();
        let state_ev = Arc::clone(&state);
        let rt_ev = Arc::clone(&runtime);
        let ctx_ev = egui_ctx.clone();
        tokio_rt.spawn(async move {
            while let Ok(ev) = bus_rx.recv().await {
                if let Ok(mut st) = state_ev.write() {
                    if st.event_log.len() >= 200 {
                        st.event_log.pop_back();
                    }
                    st.event_log.push_front(ev.clone());
                }
                // Refresh Inspector snapshot when active inspected persona emits state change
                let target_pid = state_ev
                    .read()
                    .ok()
                    .and_then(|s| s.inspector_persona_id.or_else(|| s.active_persona.as_ref().map(|p| p.id)));
                let range = state_ev
                    .read()
                    .ok()
                    .map(|s| s.inspector_range)
                    .unwrap_or(HistoryRange::AllAvailable);
                if let (Some(pid), Some(ev_pid)) = (target_pid, ev.persona_id)
                    && pid == ev_pid
                        && let Ok(snap) = rt_ev.orchestrator.inspect_persona_state(pid, range).await
                            && let Ok(mut st) = state_ev.write() {
                                st.inspector = Some(snap);
                            }
                ctx_ev.request_repaint();
            }
        });

        // Main command processor loop
        let state_cmd = Arc::clone(&state);
        let rt_cmd = Arc::clone(&runtime);
        let ctx_cmd = egui_ctx;
        let handle = tokio_rt.handle().clone();
        tokio_rt.spawn(async move {
            while let Some(cmd) = cmd_rx.recv().await {
                let rt = Arc::clone(&rt_cmd);
                let st = Arc::clone(&state_cmd);
                let ctx = ctx_cmd.clone();
                handle.spawn(async move {
                    process_command(rt, st, cmd, ctx.clone()).await;
                    ctx.request_repaint();
                });
            }
        });

        let bridge = Self {
            runtime,
            state,
            cmd_tx,
            tokio_rt,
        };
        bridge.send(UiCommand::RefreshAll);
        bridge
    }

    pub fn send(&self, cmd: UiCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn shutdown_blocking(&self) {
        let rt = Arc::clone(&self.runtime);
        self.tokio_rt.block_on(async move {
            rt.graceful_shutdown().await;
        });
    }
}

async fn refresh_personas_and_messages(
    rt: &Arc<ApplicationRuntime>,
    state: &Arc<RwLock<UiSharedState>>,
) {
    let personas = rt.repo.list_personas().unwrap_or_default();
    let active = rt.repo.get_active_persona().ok().flatten();
    let active_conv_id = active
        .as_ref()
        .and_then(|p| rt.orchestrator.active_session(p.id).map(|s| s.conversation_id));
    let messages = active_conv_id
        .and_then(|cid| rt.repo.list_messages(cid, 100).ok())
        .unwrap_or_default();
    let voices = rt.tts.list_voices().await;

    if let Ok(mut st) = state.write() {
        st.personas = personas;
        st.active_persona = active.clone();
        st.active_conversation_id = active_conv_id;
        st.messages = messages;
        st.kokoro_voices = voices;
        if st.inspector_persona_id.is_none() {
            st.inspector_persona_id = active
                .as_ref()
                .map(|p| p.id)
                .or_else(|| st.personas.first().map(|p| p.id));
        }
    }
}

async fn process_command(
    rt: Arc<ApplicationRuntime>,
    state: Arc<RwLock<UiSharedState>>,
    cmd: UiCommand,
    ctx: egui::Context,
) {
    match cmd {
        UiCommand::RefreshAll => {
            refresh_personas_and_messages(&rt, &state).await;
            let pid = state.read().ok().and_then(|s| s.inspector_persona_id);
            let range = state
                .read()
                .ok()
                .map(|s| s.inspector_range)
                .unwrap_or(HistoryRange::AllAvailable);
            if let Some(pid) = pid
                && let Ok(snap) = rt.orchestrator.inspect_persona_state(pid, range).await
                    && let Ok(mut st) = state.write() {
                        st.inspector = Some(snap);
                    }
            let integrity = rt.run_diagnostics(pid).await;
            let dev_res = rt.discover_audio_devices().await;
            if let Ok(mut st) = state.write() {
                st.integrity = Some(integrity);
                match dev_res {
                    Ok(devs) => {
                        st.audio_devices = devs;
                        st.audio_device_error = None;
                    }
                    Err(e) => {
                        st.audio_device_error = Some(e);
                    }
                }
            }
        }

        UiCommand::SelectAndActivatePersona(pid) => {
            match rt.orchestrator.activate_persona(pid).await {
                Ok(_) => {
                    if let Ok(mut st) = state.write() {
                        st.inspector_persona_id = Some(pid);
                        st.error_message = None;
                        st.status_message = Some("Persona activated".to_string());
                    }
                    refresh_personas_and_messages(&rt, &state).await;
                    let range = state
                        .read()
                        .ok()
                        .map(|s| s.inspector_range)
                        .unwrap_or(HistoryRange::AllAvailable);
                    if let Ok(snap) = rt.orchestrator.inspect_persona_state(pid, range).await
                        && let Ok(mut st) = state.write() {
                            st.inspector = Some(snap);
                        }
                }
                Err(e) => set_err(&state, format!("Failed to activate persona: {e}")),
            }
        }

        UiCommand::DeactivatePersona(pid) => {
            match rt.orchestrator.deactivate_persona(pid).await {
                Ok(()) => {
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some("Persona deactivated cleanly".to_string());
                        st.error_message = None;
                    }
                    refresh_personas_and_messages(&rt, &state).await;
                }
                Err(e) => set_err(&state, format!("Deactivation error: {e}")),
            }
        }

        UiCommand::SavePersona(mut persona) => {
            persona.config_version += 1;
            persona.updated_at = chrono::Utc::now();
            if let Err(e) = persona.validate() {
                set_err(&state, e.to_string());
                return;
            }
            match rt.repo.save_persona(&persona) {
                Ok(()) => {
                    let _ = rt.orchestrator.bhava().update_personality_profile(
                        &persona,
                        persona.bhava_config.profile.clone(),
                        persona.bhava_config.archetype,
                        persona.bhava_config.identity.clone(),
                    );
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some(format!("Saved persona '{}'", persona.display_name));
                        st.error_message = None;
                    }
                    refresh_personas_and_messages(&rt, &state).await;
                    if let Ok(snap) = rt
                        .orchestrator
                        .inspect_persona_state(persona.id, HistoryRange::AllAvailable)
                        .await
                        && let Ok(mut st) = state.write() {
                            st.inspector = Some(snap);
                        }
                }
                Err(e) => set_err(&state, format!("Save persona failed: {e}")),
            }
        }

        UiCommand::CreatePersona(persona) => {
            if let Err(e) = persona.validate() {
                set_err(&state, e.to_string());
                return;
            }
            if let Err(e) = rt.repo.save_persona(&persona) {
                set_err(&state, e.to_string());
                return;
            }
            let _ = rt.bhava.initialize_persona(&persona);
            if let Ok(mut st) = state.write() {
                st.status_message = Some(format!("Created persona '{}'", persona.display_name));
                st.error_message = None;
            }
            refresh_personas_and_messages(&rt, &state).await;
        }

        UiCommand::DuplicatePersona(pid) => {
            if let Ok(Some(orig)) = rt.repo.get_persona(pid) {
                let mut copy = Persona::new(format!("{} (Copy)", orig.display_name));
                copy.description = orig.description;
                copy.avatar = orig.avatar;
                copy.background = orig.background;
                copy.system_prompt = orig.system_prompt;
                copy.persona_prompt = orig.persona_prompt;
                copy.restrictions_prompt = orig.restrictions_prompt;
                copy.bhava_config = orig.bhava_config;
                copy.emotional_config = orig.emotional_config;
                copy.relationship_config = orig.relationship_config;
                copy.memory_policy = orig.memory_policy;
                copy.voice_config = orig.voice_config;
                let _ = rt.repo.save_persona(&copy);
                let _ = rt.bhava.initialize_persona(&copy);
                if let Ok(mut st) = state.write() {
                    st.status_message = Some(format!("Duplicated as '{}'", copy.display_name));
                }
                refresh_personas_and_messages(&rt, &state).await;
            }
        }

        UiCommand::DeletePersona(pid, policy) => {
            match rt.orchestrator.delete_persona_with_policy(pid, policy).await {
                Ok(true) => {
                    if let Ok(mut st) = state.write() {
                        if st.inspector_persona_id == Some(pid) {
                            st.inspector_persona_id = None;
                            st.inspector = None;
                        }
                        st.status_message = Some("Persona deleted".to_string());
                        st.error_message = None;
                    }
                    refresh_personas_and_messages(&rt, &state).await;
                }
                Ok(false) => set_err(&state, "Persona not found".to_string()),
                Err(e) => set_err(&state, format!("Delete failed: {e}")),
            }
        }

        UiCommand::ImportPersonaJson(raw) => {
            match Persona::import_json(&raw, true) {
                Ok(p) => {
                    if let Err(e) = rt.repo.save_persona(&p) {
                        set_err(&state, e.to_string());
                        return;
                    }
                    let _ = rt.bhava.initialize_persona(&p);
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some(format!("Imported persona '{}'", p.display_name));
                        st.error_message = None;
                    }
                    refresh_personas_and_messages(&rt, &state).await;
                }
                Err(e) => set_err(&state, format!("Import rejected: {e}")),
            }
        }

        UiCommand::SendUserMessage(text) => {
            let active_opt = state.read().ok().and_then(|s| s.active_persona.clone());
            let Some(active) = active_opt else {
                set_err(&state, "Select and activate a persona first".to_string());
                return;
            };
            let llm_cfg = rt.config.read().map(|g| g.llm.clone()).unwrap_or_default();
            if let Ok(mut st) = state.write() {
                st.is_generating = true;
                st.streaming_reply.clear();
                st.error_message = None;
            }
            ctx.request_repaint();

            let (tx, mut rx) = mpsc::channel::<String>(128);
            let st_stream = Arc::clone(&state);
            let ctx_stream = ctx.clone();
            let stream_task = tokio::spawn(async move {
                while let Some(tok) = rx.recv().await {
                    if let Ok(mut st) = st_stream.write() {
                        st.streaming_reply.push_str(&tok);
                    }
                    ctx_stream.request_repaint();
                }
            });

            let res = rt
                .pipeline
                .execute_turn(Some(active.id), &text, &llm_cfg, Some(tx))
                .await;
            let _ = stream_task.await;

            if let Ok(mut st) = state.write() {
                st.is_generating = false;
                st.streaming_reply.clear();
            }

            match res {
                Ok(turn) => {
                    refresh_personas_and_messages(&rt, &state).await;
                    let auto_speak = state.read().ok().is_some_and(|s| s.auto_speak);
                    if auto_speak && active.voice_config.tts_enabled {
                        let out_dev = rt
                            .config
                            .read()
                            .ok()
                            .and_then(|c| c.audio.output_device.clone());
                        speak_chunks(&rt, &state, &turn.assistant_message.content, &active.voice_config, out_dev.as_deref()).await;
                    }
                }
                Err(e) => set_err(&state, format!("Conversation error: {e}")),
            }
        }

        UiCommand::StartMicRecording => {
            if let Ok(mut st) = state.write() {
                st.is_recording = true;
                st.error_message = None;
                st.status_message = Some("Listening via PipeWire/PulseAudio...".to_string());
            }
            let audio_cfg = rt.config.read().map(|g| g.audio.clone()).unwrap_or_else(|_| AppConfig::default().audio);
            let cap_rms = Arc::clone(&rt.capture);
            let st_rms = Arc::clone(&state);
            let ctx_rms = ctx.clone();
            let meter_task = tokio::spawn(async move {
                loop {
                    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                    let rec = st_rms.read().ok().is_some_and(|s| s.is_recording);
                    if !rec {
                        break;
                    }
                    if let Ok(mut st) = st_rms.write() {
                        st.live_rms = cap_rms.current_rms();
                    }
                    ctx_rms.request_repaint();
                }
            });

            let vad_cfg = VadConfig {
                energy_threshold: audio_cfg.vad_energy_threshold,
                silence_timeout_ms: audio_cfg.vad_silence_timeout_ms,
                sample_rate: 16_000,
            };
            let cap_res = rt
                .capture
                .capture_utterance(audio_cfg.input_device.as_deref(), vad_cfg, true, 30)
                .await;
            if let Ok(mut st) = state.write() {
                st.is_recording = false;
                st.live_rms = 0.0;
            }
            let _ = meter_task.await;

            match cap_res {
                Ok(samples) if !samples.is_empty() => {
                    match rt.stt.transcribe_pcm(samples, 16_000, 1).await {
                        Ok(tr) if !tr.text.trim().is_empty() => {
                            if let Ok(mut st) = state.write() {
                                st.status_message = Some(format!(
                                    "Transcribed ({}, {:.1}s): {}",
                                    tr.model_variant, tr.duration_secs, tr.text
                                ));
                            }
                            Box::pin(process_command(
                                rt,
                                state,
                                UiCommand::SendUserMessage(tr.text),
                                ctx,
                            ))
                            .await;
                        }
                        Ok(_) => set_err(&state, "Parakeet returned empty transcript".to_string()),
                        Err(e) => set_err(&state, format!("Parakeet STT failed (no transcript fabricated): {e}")),
                    }
                }
                Ok(_) => set_err(&state, "No audio samples captured".to_string()),
                Err(e) => set_err(&state, format!("Audio capture stopped: {e}")),
            }
        }

        UiCommand::StopMicRecording | UiCommand::CancelMicRecording => {
            rt.capture.cancel();
            rt.stt.cancel();
            if let Ok(mut st) = state.write() {
                st.is_recording = false;
                st.live_rms = 0.0;
                st.status_message = Some("Microphone capture cancelled".to_string());
            }
        }

        UiCommand::SpeakText { text, voice } => {
            let out_dev = rt
                .config
                .read()
                .ok()
                .and_then(|c| c.audio.output_device.clone());
            speak_chunks(&rt, &state, &text, &voice, out_dev.as_deref()).await;
        }

        UiCommand::StopSpeaking => {
            rt.tts.cancel();
            rt.playback.interrupt();
            if let Ok(mut st) = state.write() {
                st.is_speaking = false;
                st.status_message = Some("Speech playback interrupted".to_string());
            }
        }

        UiCommand::RefreshInspector { persona_id, range } => {
            if let Ok(mut st) = state.write() {
                st.inspector_persona_id = Some(persona_id);
                st.inspector_range = range;
            }
            match rt.orchestrator.inspect_persona_state(persona_id, range).await {
                Ok(snap) => {
                    if let Ok(mut st) = state.write() {
                        st.branches = snap.history.branches.clone();
                        st.inspector = Some(snap);
                        st.error_message = None;
                    }
                }
                Err(e) => set_err(&state, format!("Inspector refresh failed: {e}")),
            }
        }

        UiCommand::SubmitEmotionalEvent { persona_id, proposal } => {
            let sess_id = rt
                .orchestrator
                .active_session(persona_id)
                .map(|s| s.session_id)
                .unwrap_or_else(|| "inspector_manual_appraisal".to_string());
            match rt
                .orchestrator
                .process_emotional_event(persona_id, &sess_id, proposal, Vec::new())
                .await
            {
                Ok(out) => {
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some(format!(
                            "Bhava appraised emotional event -> {} (intensity {:.2})",
                            out.mood_label, out.intensity
                        ));
                        st.error_message = None;
                    }
                    let range = state
                        .read()
                        .ok()
                        .map(|s| s.inspector_range)
                        .unwrap_or(HistoryRange::AllAvailable);
                    if let Ok(snap) = rt.orchestrator.inspect_persona_state(persona_id, range).await
                        && let Ok(mut st) = state.write() {
                            st.inspector = Some(snap);
                        }
                }
                Err(e) => set_err(&state, format!("Bhava appraisal rejected: {e}")),
            }
        }

        UiCommand::InspectExperienceDetail {
            persona_id,
            experience_id,
        } => {
            match rt
                .orchestrator
                .inspect_experience_detail(persona_id, experience_id)
                .await
            {
                Ok(detail) => {
                    if let Ok(mut st) = state.write() {
                        st.experience_detail = detail;
                    }
                }
                Err(e) => set_err(&state, format!("Failed to inspect experience: {e}")),
            }
        }

        UiCommand::CreateMemoriaSnapshot {
            persona_id,
            name,
            description,
        } => {
            match rt
                .orchestrator
                .create_persona_snapshot(persona_id, &name, &description, false)
                .await
            {
                Ok(info) => {
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some(format!("Created Memoria snapshot '{}'", info.name));
                        st.error_message = None;
                    }
                }
                Err(e) => set_err(&state, format!("Snapshot creation failed: {e}")),
            }
        }

        UiCommand::CompareMemoriaSnapshot { persona_id, name } => {
            match rt
                .orchestrator
                .compare_persona_snapshots(persona_id, &name)
                .await
            {
                Ok(cmp) => {
                    if let Ok(mut st) = state.write() {
                        st.last_snapshot_diff = Some(cmp);
                        st.error_message = None;
                    }
                }
                Err(e) => set_err(&state, format!("Snapshot diff failed: {e}")),
            }
        }

        UiCommand::CreateMemoriaBranch {
            persona_id,
            name,
            from_snapshot,
        } => {
            match rt
                .orchestrator
                .create_branch(persona_id, &name, from_snapshot.as_deref())
                .await
            {
                Ok(br) => {
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some(format!("Created Memoria branch '{}'", br.name));
                    }
                }
                Err(e) => set_err(&state, format!("Branch creation failed: {e}")),
            }
        }

        UiCommand::DiffMemoriaBranch { persona_id, name } => {
            match rt.orchestrator.diff_branch(persona_id, &name).await {
                Ok(diff) => {
                    if let Ok(mut st) = state.write() {
                        st.last_branch_diff = Some(diff);
                    }
                }
                Err(e) => set_err(&state, format!("Branch diff failed: {e}")),
            }
        }

        UiCommand::MergeMemoriaBranch { persona_id, name } => {
            match rt.orchestrator.merge_branch(persona_id, &name).await {
                Ok(_) => {
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some(format!("Merged branch '{name}'"));
                    }
                }
                Err(e) => set_err(&state, format!("Branch merge failed: {e}")),
            }
        }

        UiCommand::ValidatedRollback {
            persona_id,
            snapshot_name,
            reason,
        } => {
            match rt
                .orchestrator
                .validated_historical_rollback(persona_id, &snapshot_name, None, &reason)
                .await
            {
                Ok(_) => {
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some(format!(
                            "Memoria rolled back to '{snapshot_name}' (Bhava canonical state preserved)"
                        ));
                    }
                }
                Err(e) => set_err(&state, format!("Rollback failed: {e}")),
            }
        }

        UiCommand::RunGovernance(pid) => {
            match rt.orchestrator.run_memoria_governance(pid).await {
                Ok(_) => {
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some("Memoria governance completed".to_string());
                    }
                }
                Err(e) => set_err(&state, format!("Governance failed: {e}")),
            }
        }

        UiCommand::SyncOutbox(pid_opt) => {
            let res = match pid_opt {
                Some(pid) => rt.orchestrator.synchronize_persona_history(pid).await,
                None => rt.orchestrator.synchronize_all_pending().await,
            };
            match res {
                Ok(rep) => {
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some(format!(
                            "Sync attempted={} succeeded={} failed={} remaining={}",
                            rep.attempted, rep.succeeded, rep.failed, rep.remaining_pending
                        ));
                    }
                }
                Err(e) => set_err(&state, format!("Sync error: {e}")),
            }
        }

        UiCommand::SearchPalace {
            persona_id,
            query,
            room,
        } => {
            match rt
                .orchestrator
                .search_palace_for_persona(persona_id, &query, room.as_deref(), 20)
                .await
            {
                Ok(hits) => {
                    if let Ok(mut st) = state.write() {
                        st.palace_hits = hits;
                        st.error_message = None;
                    }
                }
                Err(e) => set_err(&state, format!("Palace search failed: {e}")),
            }
        }

        UiCommand::LoadDiaries { persona_id } => {
            if let Ok(Some(p)) = rt.repo.get_persona(persona_id) {
                let ns = rt.orchestrator.namespace_for(&p);
                match rt.palace.read_diaries(&ns, 30).await {
                    Ok(d) => {
                        if let Ok(mut st) = state.write() {
                            st.palace_diaries = d;
                        }
                    }
                    Err(e) => set_err(&state, format!("Failed to load diaries: {e}")),
                }
            }
        }

        UiCommand::QueryKnowledgeGraph { persona_id, entity } => {
            if let Ok(Some(p)) = rt.repo.get_persona(persona_id) {
                let ns = rt.orchestrator.namespace_for(&p);
                match rt.palace.query_knowledge_graph(&ns, &entity).await {
                    Ok(triples) => {
                        if let Ok(mut st) = state.write() {
                            st.palace_kg_triples = triples;
                        }
                    }
                    Err(e) => set_err(&state, format!("KG query failed: {e}")),
                }
            }
        }

        UiCommand::RunDiagnostics => {
            let pid = state.read().ok().and_then(|s| s.inspector_persona_id);
            let report = rt.run_diagnostics(pid).await;
            if let Ok(mut st) = state.write() {
                st.integrity = Some(report);
            }
        }

        UiCommand::SaveAppConfig(cfg) => {
            if let Err(e) = cfg.validate() {
                set_err(&state, e.to_string());
                return;
            }
            let cfg_path = cfg.config_file_path();
            if let Err(e) = cfg.save(&cfg_path) {
                set_err(&state, e.to_string());
                return;
            }
            rt.llm.update_config(cfg.llm.clone()).await;
            let _ = rt
                .stt
                .configure_model_dir(cfg.audio.parakeet_model_dir.clone())
                .await;
            rt.tts.update_paths(
                cfg.audio.kokoro_model_path.clone(),
                cfg.audio.kokoro_voices_path.clone(),
            );
            if let Ok(mut g) = rt.config.write() {
                *g = cfg.clone();
            }
            if let Ok(mut st) = state.write() {
                st.config = cfg;
                st.status_message = Some("Application configuration saved".to_string());
                st.error_message = None;
            }
        }

        UiCommand::CreateBackup(dir) => {
            let palace_dir = rt
                .config
                .read()
                .map(|c| c.palace.data_dir.clone())
                .unwrap_or_default();
            match create_backup(&rt.repo.sqlite_connection(), &palace_dir, &dir) {
                Ok(out) => {
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some(format!("Backup created at {}", out.display()));
                    }
                }
                Err(e) => set_err(&state, format!("Backup failed: {e}")),
            }
        }

        UiCommand::RestoreBackup(dir) => {
            let palace_dir = rt
                .config
                .read()
                .map(|c| c.palace.data_dir.clone())
                .unwrap_or_default();
            match restore_backup(&dir, &rt.repo.sqlite_connection(), &palace_dir) {
                Ok(()) => {
                    if let Ok(mut st) = state.write() {
                        st.status_message = Some(format!("Restored backup from {}", dir.display()));
                    }
                    refresh_personas_and_messages(&rt, &state).await;
                }
                Err(e) => set_err(&state, format!("Restore failed: {e}")),
            }
        }

        UiCommand::RefreshAudioDevices => match rt.discover_audio_devices().await {
            Ok(devs) => {
                if let Ok(mut st) = state.write() {
                    st.audio_devices = devs;
                    st.audio_device_error = None;
                }
            }
            Err(e) => {
                if let Ok(mut st) = state.write() {
                    st.audio_device_error = Some(e);
                }
            }
        },

        UiCommand::InitializeKokoro { allow_download } => {
            match rt.tts.ensure_loaded(allow_download).await {
                Ok(()) => {
                    let voices = rt.tts.list_voices().await;
                    if let Ok(mut st) = state.write() {
                        st.kokoro_voices = voices;
                        st.status_message = Some("Kokoro ONNX model loaded".to_string());
                        st.error_message = None;
                    }
                }
                Err(e) => set_err(&state, format!("Kokoro init failed: {e}")),
            }
        }

        UiCommand::Shutdown => {
            rt.graceful_shutdown().await;
        }
    }
}

async fn speak_chunks(
    rt: &Arc<ApplicationRuntime>,
    state: &Arc<RwLock<UiSharedState>>,
    text: &str,
    voice: &PersonaVoiceConfig,
    output_device: Option<&str>,
) {
    if !voice.tts_enabled {
        return;
    }
    if let Ok(mut st) = state.write() {
        st.is_speaking = true;
    }
    for sentence in split_sentences(text) {
        if !state.read().ok().is_some_and(|s| s.is_speaking) {
            break;
        }
        match rt
            .tts
            .synthesize(&sentence, &voice.tts_voice, voice.speech_rate, 1.0)
            .await
        {
            Ok(audio) => {
                if let Err(e) = rt
                    .playback
                    .play_pcm_f32(&audio.samples, audio.sample_rate, voice.volume, output_device)
                    .await
                {
                    set_err(state, format!("Playback stopped: {e}"));
                    break;
                }
            }
            Err(e) => {
                set_err(state, format!("Kokoro TTS error: {e}"));
                break;
            }
        }
    }
    if let Ok(mut st) = state.write() {
        st.is_speaking = false;
    }
}

fn set_err(state: &Arc<RwLock<UiSharedState>>, msg: String) {
    if let Ok(mut st) = state.write() {
        st.error_message = Some(msg);
    }
}
