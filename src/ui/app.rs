use crate::application::lifecycle::ApplicationRuntime;
use crate::core::state::HealthStatus;
use crate::ui::bridge::{UiBridge, UiCommand};
use crate::ui::conversation::{self, ConversationViewState};
use crate::ui::customization::{self, CustomizationState};
use crate::ui::diagnostics::{self, DiagnosticsViewState};
use crate::ui::memory::{self, MemoryViewState};
use crate::ui::persona::{self, PersonaManagerState};
use crate::ui::state_inspector::{self, StateInspectorUiState};
use egui::{Color32, RichText};
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveNavTab {
    Conversation,
    PersonaManager,
    Customization,
    StateInspector,
    Memory,
    Diagnostics,
}

pub struct ClaraDesktopApp {
    bridge: UiBridge,
    active_tab: ActiveNavTab,
    conv_state: ConversationViewState,
    persona_mgr_state: PersonaManagerState,
    cust_state: CustomizationState,
    insp_state: StateInspectorUiState,
    mem_state: MemoryViewState,
    diag_state: DiagnosticsViewState,
    pending_customize_id: Option<Uuid>,
}

impl ClaraDesktopApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        tokio_rt: Arc<tokio::runtime::Runtime>,
        runtime: Arc<ApplicationRuntime>,
    ) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        let bridge = UiBridge::start(tokio_rt, runtime, cc.egui_ctx.clone());
        Self {
            bridge,
            active_tab: ActiveNavTab::Conversation,
            conv_state: ConversationViewState::default(),
            persona_mgr_state: PersonaManagerState::default(),
            cust_state: CustomizationState::default(),
            insp_state: StateInspectorUiState::default(),
            mem_state: MemoryViewState::default(),
            diag_state: DiagnosticsViewState::default(),
            pending_customize_id: None,
        }
    }
}

impl eframe::App for ClaraDesktopApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let st = match self.bridge.state.read() {
            Ok(g) => g.clone(),
            Err(_) => return,
        };

        // Top status bar displaying verified live state
        egui::Panel::top("clara_top_bar").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("CLARA").strong().size(16.0));
                ui.separator();
                if let Some(p) = &st.active_persona {
                    ui.label(format!("Persona: {}", p.display_name));
                    ui.separator();
                    ui.label(format!("Voice: {}", p.voice_config.tts_voice));
                } else {
                    ui.colored_label(Color32::from_rgb(240, 185, 90), "No Active Persona");
                }
                if let Some(insp) = &st.inspector {
                    ui.separator();
                    ui.colored_label(
                        Color32::from_rgb(130, 210, 255),
                        format!("Mood: {} ({:.2})", insp.bhava.mood_state, insp.bhava.intensity),
                    );
                }
                if let Some(int) = &st.integrity {
                    ui.separator();
                    status_pill(ui, "LLM", int.llm.status);
                    status_pill(ui, "Palace", int.palace.status);
                    status_pill(ui, "Memoria", int.memoria.status);
                }
                if let Some(err) = &st.error_message {
                    ui.separator();
                    ui.colored_label(Color32::from_rgb(255, 110, 110), err);
                } else if let Some(msg) = &st.status_message {
                    ui.separator();
                    ui.colored_label(Color32::from_rgb(130, 225, 165), msg);
                }
            });
        });

        // Permanent Left Navigation Rail (Persona State Inspector is a first-class option)
        egui::Panel::left("clara_nav_rail")
            .default_size(190.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                for (tab, label) in [
                    (ActiveNavTab::Conversation, "Conversation"),
                    (ActiveNavTab::PersonaManager, "Persona Manager"),
                    (ActiveNavTab::Customization, "Persona Customization"),
                    (ActiveNavTab::StateInspector, "Persona State Inspector"),
                    (ActiveNavTab::Memory, "Memory Management"),
                    (ActiveNavTab::Diagnostics, "Settings & Diagnostics"),
                ] {
                    if ui
                        .selectable_label(self.active_tab == tab, label)
                        .clicked()
                    {
                        self.active_tab = tab;
                    }
                }
                ui.separator();
                if ui.button("Refresh State").clicked() {
                    self.bridge.send(UiCommand::RefreshAll);
                }
            });

        egui::CentralPanel::default().show(ui, |ui| match self.active_tab {
            ActiveNavTab::Conversation => {
                conversation::render(ui, &self.bridge, &st, &mut self.conv_state);
            }
            ActiveNavTab::PersonaManager => {
                let mut open_cust = None;
                persona::render(
                    ui,
                    &self.bridge,
                    &st,
                    &mut self.persona_mgr_state,
                    &mut open_cust,
                );
                if let Some(pid) = open_cust {
                    self.pending_customize_id = Some(pid);
                    self.active_tab = ActiveNavTab::Customization;
                }
            }
            ActiveNavTab::Customization => {
                customization::render(
                    ui,
                    &self.bridge,
                    &st,
                    &mut self.cust_state,
                    &mut self.pending_customize_id,
                );
            }
            ActiveNavTab::StateInspector => {
                state_inspector::render(ui, &self.bridge, &st, &mut self.insp_state);
            }
            ActiveNavTab::Memory => {
                memory::render(ui, &self.bridge, &st, &mut self.mem_state);
            }
            ActiveNavTab::Diagnostics => {
                diagnostics::render(ui, &self.bridge, &st, &mut self.diag_state);
            }
        });
    }

    fn on_exit(&mut self) {
        self.bridge.shutdown_blocking();
    }
}

fn status_pill(ui: &mut egui::Ui, name: &str, status: HealthStatus) {
    let color = match status {
        HealthStatus::Healthy => Color32::from_rgb(100, 225, 150),
        HealthStatus::Degraded => Color32::from_rgb(245, 195, 90),
        HealthStatus::Unavailable => Color32::from_rgb(245, 105, 105),
        HealthStatus::Unverified => Color32::GRAY,
    };
    ui.colored_label(color, format!("{name}:{status:?}"));
}
