use crate::configuration::{AppConfig, MemoriaDeploymentMode, PalaceMode};
use crate::ui::bridge::{UiBridge, UiCommand, UiSharedState};
use crate::ui::state_inspector::render_health_row;
use egui::RichText;
use std::path::PathBuf;

pub struct DiagnosticsViewState {
    pub draft_config: Option<AppConfig>,
    pub parakeet_dir_buf: String,
    pub kokoro_model_buf: String,
    pub kokoro_voices_buf: String,
    pub backup_dir_buf: String,
}

impl Default for DiagnosticsViewState {
    fn default() -> Self {
        Self {
            draft_config: None,
            parakeet_dir_buf: String::new(),
            kokoro_model_buf: String::new(),
            kokoro_voices_buf: String::new(),
            backup_dir_buf: "./clara_backup".to_string(),
        }
    }
}

pub fn render(
    ui: &mut egui::Ui,
    bridge: &UiBridge,
    st: &UiSharedState,
    local: &mut DiagnosticsViewState,
) {
    if local.draft_config.is_none() {
        local.draft_config = Some(st.config.clone());
        local.parakeet_dir_buf = st
            .config
            .audio
            .parakeet_model_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        local.kokoro_model_buf = st
            .config
            .audio
            .kokoro_model_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        local.kokoro_voices_buf = st
            .config
            .audio
            .kokoro_voices_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
    }

    ui.horizontal(|ui| {
        ui.heading("Application Settings & Live Diagnostics");
        ui.separator();
        if ui.button("Run Health Checks").clicked() {
            bridge.send(UiCommand::RunDiagnostics);
        }
        if ui.button("Sync All Pending Outbox").clicked() {
            bridge.send(UiCommand::SyncOutbox(None));
        }
    });
    ui.separator();

    egui::ScrollArea::vertical().id_salt("diag_scroll").show(ui, |ui| {
        if let Some(report) = &st.integrity {
            ui.label(RichText::new("Verified Subsystem Health").strong());
            render_health_row(ui, "Bhava", &report.bhava);
            render_health_row(ui, "Palace", &report.palace);
            render_health_row(ui, "Memoria", &report.memoria);
            render_health_row(ui, "LLM Backend", &report.llm);
            render_health_row(ui, "Parakeet STT", &report.stt);
            render_health_row(ui, "Kokoro TTS", &report.tts);
            ui.separator();
        }

        if let Some(cfg) = local.draft_config.as_mut() {
            ui.collapsing("LLM Backend Configuration (OpenAI-Compatible)", |ui| {
                ui.horizontal(|ui| {
                    ui.label("Base URL:");
                    ui.text_edit_singleline(&mut cfg.llm.base_url);
                });
                ui.horizontal(|ui| {
                    ui.label("Model ID:");
                    ui.text_edit_singleline(&mut cfg.llm.model);
                });
                ui.add(egui::Slider::new(&mut cfg.llm.context_size, 512..=131072).text("Context Size"));
                ui.add(egui::Slider::new(&mut cfg.llm.temperature, 0.0..=2.0).text("Temperature"));
                ui.add(egui::Slider::new(&mut cfg.llm.top_p, 0.0..=1.0).text("Top-P"));
                ui.add(egui::Slider::new(&mut cfg.llm.repetition_penalty, 0.8..=2.0).text("Repetition Penalty"));
                ui.add(egui::Slider::new(&mut cfg.llm.max_tokens, 64..=8192).text("Max Tokens"));
                ui.checkbox(&mut cfg.llm.streaming, "Enable SSE Streaming");
            });

            ui.collapsing("Memoria & Palace Configuration", |ui| {
                ui.horizontal(|ui| {
                    ui.label("Memoria Mode:");
                    ui.selectable_value(&mut cfg.memoria.mode, MemoriaDeploymentMode::SelfHosted, "Self-Hosted REST");
                    ui.selectable_value(&mut cfg.memoria.mode, MemoriaDeploymentMode::Remote, "Remote REST");
                    ui.selectable_value(&mut cfg.memoria.mode, MemoriaDeploymentMode::McpSubprocess, "MCP Subprocess");
                });
                ui.horizontal(|ui| {
                    ui.label("Memoria URL:");
                    ui.text_edit_singleline(&mut cfg.memoria.base_url);
                });
                ui.horizontal(|ui| {
                    ui.label("Palace Mode:");
                    ui.selectable_value(&mut cfg.palace.mode, PalaceMode::Embedded, "Embedded Rust (palace-rs)");
                    ui.selectable_value(&mut cfg.palace.mode, PalaceMode::McpSubprocess, "MCP Subprocess");
                });
            });

            ui.collapsing("Audio, Parakeet STT & Kokoro TTS Configuration", |ui| {
                ui.horizontal(|ui| {
                    ui.label("Parakeet ONNX Model Dir:");
                    ui.text_edit_singleline(&mut local.parakeet_dir_buf);
                });
                ui.horizontal(|ui| {
                    ui.label("Kokoro ONNX Model Path:");
                    ui.text_edit_singleline(&mut local.kokoro_model_buf);
                });
                ui.horizontal(|ui| {
                    ui.label("Kokoro Voices Path:");
                    ui.text_edit_singleline(&mut local.kokoro_voices_buf);
                });
                ui.horizontal(|ui| {
                    if ui.button("Refresh PipeWire/PulseAudio Devices").clicked() {
                        bridge.send(UiCommand::RefreshAudioDevices);
                    }
                    if ui.button("Load Kokoro Engine (Local)").clicked() {
                        bridge.send(UiCommand::InitializeKokoro { allow_download: false });
                    }
                });
                if let Some(err) = &st.audio_device_error {
                    ui.label(format!("Audio device scan note: {err}"));
                }
                for dev in &st.audio_devices {
                    ui.label(format!(
                        "[{}] {} ({})",
                        if dev.is_input { "IN" } else { "OUT" },
                        dev.name,
                        dev.state
                    ));
                }
            });

            if ui.button("Validate & Save Settings").clicked() {
                cfg.audio.parakeet_model_dir = opt_path(&local.parakeet_dir_buf);
                cfg.audio.kokoro_model_path = opt_path(&local.kokoro_model_buf);
                cfg.audio.kokoro_voices_path = opt_path(&local.kokoro_voices_buf);
                bridge.send(UiCommand::SaveAppConfig(cfg.clone()));
            }
        }

        ui.separator();
        ui.label(RichText::new("Backup & Restore").strong());
        ui.horizontal(|ui| {
            ui.label("Backup Directory:");
            ui.text_edit_singleline(&mut local.backup_dir_buf);
            if ui.button("Create Atomic Backup").clicked() {
                bridge.send(UiCommand::CreateBackup(PathBuf::from(&local.backup_dir_buf)));
            }
            if ui.button("Restore from Backup").clicked() {
                bridge.send(UiCommand::RestoreBackup(PathBuf::from(&local.backup_dir_buf)));
            }
        });

        ui.separator();
        ui.label(RichText::new("Live Typed Event Bus Feed").strong());
        for ev in st.event_log.iter().take(25) {
            ui.label(
                RichText::new(format!(
                    "{} | {:?} | persona={:?} | {:?}",
                    ev.timestamp.format("%H:%M:%S"),
                    ev.source,
                    ev.persona_id,
                    ev.kind
                ))
                .small(),
            );
        }
    });
}

fn opt_path(s: &str) -> Option<PathBuf> {
    let t = s.trim();
    if t.is_empty() {
        None
    } else {
        Some(PathBuf::from(t))
    }
}
