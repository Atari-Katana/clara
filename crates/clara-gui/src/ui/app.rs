use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use clara_soul::adapter::CancellationToken;
use clara_soul::beacons::RecallBeacon;
use clara_soul::coordinator::{DesktopUiState, TurnThroughputStats};
use clara_soul::diagnostics::DiagnosticsReport;
use clara_soul::library::{format_capability_matrix, FormatCapability};
use clara_soul::memory::{MemoryScope, StoredTurn};
use clara_soul::profiling::{detect_host_profiling_tools, HostToolStatus};
use clara_soul::retrieval::RetrievalReport;
use gpui::{actions, div, prelude::*, px, Context, Entity, FocusHandle, Focusable, ScrollHandle, Window};

use crate::runtime::engine::ClaraRuntime;
use crate::runtime::types::{BackendDescriptor, DaemonUiStatus, MemoryItemSummary, SessionSummary};

use super::chat_view::render_chat_view;
use super::diagnostics_view::render_diagnostics_view;
use super::library_view::render_library_view;
use super::memory_view::render_memory_view;
use super::settings_view::render_settings_view;
use super::text_input::{TextInput, TextInputEvent};
use super::theme::{
    action_button, badge, c, ACCENT, BG_BASE, BG_ELEVATED, BG_SIDEBAR, BORDER, SUCCESS, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY,
};

actions!(clara_app, [NewSession, QuitApp]);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveTab {
    Chat,
    Library,
    Memory,
    Diagnostics,
    Settings,
}

pub struct ClaraApp {
    pub runtime: Arc<ClaraRuntime>,
    pub active_tab: ActiveTab,
    pub focus_handle: FocusHandle,
    pub ui_state: DesktopUiState,
    pub backend_desc: BackendDescriptor,
    pub sessions: Vec<SessionSummary>,
    pub active_session_id: String,
    pub turns: Vec<StoredTurn>,
    pub allowed_scopes: Vec<MemoryScope>,
    pub is_nvsr_fiction: bool,
    pub in_flight_cancel: Option<CancellationToken>,
    pub streaming_text: String,
    pub streaming_reasoning: String,
    pub streaming_draft_replaced: Option<String>,
    pub turn_started_at: Option<Instant>,
    pub first_token_at: Option<Instant>,
    pub stream_delta_count: usize,
    pub last_turn_stats: Option<TurnThroughputStats>,
    pub turn_stats_by_seq: HashMap<i64, TurnThroughputStats>,
    pub diagnostics: Option<DiagnosticsReport>,
    pub formats: Vec<FormatCapability>,
    pub host_tools: Vec<HostToolStatus>,
    pub daemon_status: DaemonUiStatus,
    pub memory_items: Vec<MemoryItemSummary>,
    pub beacons: Vec<RecallBeacon>,
    pub search_report: Option<RetrievalReport>,
    pub status_banner: String,
    pub chat_scroll: ScrollHandle,
    pub sidebar_scroll: ScrollHandle,
    pub panel_scroll: ScrollHandle,
    pub chat_input: Entity<TextInput>,
    pub memory_search_input: Entity<TextInput>,
    pub set_base_url: Entity<TextInput>,
    pub set_model_name: Entity<TextInput>,
    pub set_llm_dir: Entity<TextInput>,
    pub set_draft_dir: Entity<TextInput>,
    pub set_library_dir: Entity<TextInput>,
    pub set_max_tokens: Entity<TextInput>,
    pub set_persona_name: Entity<TextInput>,
    pub set_persona_bio: Entity<TextInput>,
    pub set_persona_chat: Entity<TextInput>,
    pub set_persona_cog: Entity<TextInput>,
}

impl ClaraApp {
    pub fn new(runtime: Arc<ClaraRuntime>, cx: &mut Context<Self>) -> Self {
        let launch = runtime.launch_config();
        let ui_state = runtime.ui_state();
        let backend_desc = runtime.backend_descriptor();
        let sessions = runtime.list_sessions().unwrap_or_default();
        let active_session_id = sessions
            .first()
            .map(|s| s.session_id.clone())
            .unwrap_or_else(|| "gui_session_1".into());
        let turns = runtime
            .load_session_turns(&active_session_id, 80)
            .unwrap_or_default();

        let chat_input = cx.new(|cx| TextInput::new(cx, "Message Clara (Enter to send)...", ""));
        let memory_search_input =
            cx.new(|cx| TextInput::new(cx, "Search hybrid FTS5 + vector memory...", ""));
        let set_base_url = cx.new(|cx| {
            TextInput::new(
                cx,
                "e.g. http://127.0.0.1:8080/v1",
                launch.base_url.as_deref().unwrap_or(""),
            )
        });
        let set_model_name = cx.new(|cx| TextInput::new(cx, "Model identifier", &launch.model_name));
        let set_llm_dir = cx.new(|cx| {
            let v = launch
                .llm_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            TextInput::new(cx, "/path/to/hf-model", &v)
        });
        let set_draft_dir = cx.new(|cx| {
            let v = launch
                .draft_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            TextInput::new(cx, "/path/to/eagle3-draft", &v)
        });
        let set_library_dir = cx.new(|cx| {
            TextInput::new(cx, "~/library", &launch.library_dir.display().to_string())
        });
        let set_max_tokens =
            cx.new(|cx| TextInput::new(cx, "128", &launch.max_output_tokens.to_string()));

        let persona = &ui_state.active_persona;
        let set_persona_name = cx.new(|cx| TextInput::new(cx, "Persona Name", &persona.name));
        let set_persona_bio = cx.new(|cx| TextInput::new(cx, "Biography", &persona.biography));
        let set_persona_chat = cx.new(|cx| TextInput::new(cx, "Chat Prompt", &persona.chat_prompt));
        let set_persona_cog =
            cx.new(|cx| TextInput::new(cx, "Cognitive Prompt", &persona.cognitive_prompt));

        cx.subscribe(&chat_input, |this, _, ev: &TextInputEvent, cx| {
            if matches!(ev, TextInputEvent::Submit) && this.in_flight_cancel.is_none() {
                this.send_chat_message(cx);
            }
        })
        .detach();
        cx.subscribe(&memory_search_input, |this, _, ev: &TextInputEvent, cx| {
            if matches!(ev, TextInputEvent::Submit) {
                this.run_memory_search(cx);
            }
        })
        .detach();

        let initial_status = if backend_desc.kind == "DreadnoughtLocal" {
            "Untrained demo weights active — set LLM Dir in Settings or run ./launch.sh download".into()
        } else {
            format!("Ready ({})", backend_desc.kind)
        };

        Self {
            diagnostics: Some(runtime.run_diagnostics()),
            formats: format_capability_matrix(),
            host_tools: detect_host_profiling_tools(),
            daemon_status: runtime.daemon_status(),
            memory_items: runtime.list_memory_items(60).unwrap_or_default(),
            beacons: runtime.list_beacons().unwrap_or_default(),
            runtime,
            active_tab: ActiveTab::Chat,
            focus_handle: cx.focus_handle(),
            last_turn_stats: ui_state.last_turn_stats.clone(),
            turn_stats_by_seq: HashMap::new(),
            ui_state,
            backend_desc,
            sessions,
            active_session_id,
            turns,
            allowed_scopes: vec![MemoryScope::Personal, MemoryScope::Operational],
            is_nvsr_fiction: false,
            in_flight_cancel: None,
            streaming_text: String::new(),
            streaming_reasoning: String::new(),
            streaming_draft_replaced: None,
            turn_started_at: None,
            first_token_at: None,
            stream_delta_count: 0,
            search_report: None,
            status_banner: initial_status,
            chat_scroll: ScrollHandle::new(),
            sidebar_scroll: ScrollHandle::new(),
            panel_scroll: ScrollHandle::new(),
            chat_input,
            memory_search_input,
            set_base_url,
            set_model_name,
            set_llm_dir,
            set_draft_dir,
            set_library_dir,
            set_max_tokens,
            set_persona_name,
            set_persona_bio,
            set_persona_chat,
            set_persona_cog,
        }
    }

    pub(super) fn sync_from_runtime(&mut self) {
        self.ui_state = self.runtime.ui_state();
        self.backend_desc = self.runtime.backend_descriptor();
        self.sessions = self.runtime.list_sessions().unwrap_or_default();
        self.turns = self
            .runtime
            .load_session_turns(&self.active_session_id, 100)
            .unwrap_or_default();
        self.daemon_status = self.runtime.daemon_status();
        self.memory_items = self.runtime.list_memory_items(60).unwrap_or_default();
        self.beacons = self.runtime.list_beacons().unwrap_or_default();
    }

    /// Returns `(decode_tok_s, delta_count, ttft_ms)` while tokens are actively streaming.
    pub fn live_stream_metrics(&self) -> Option<(f64, usize, f64)> {
        let first = self.first_token_at?;
        let started = self.turn_started_at?;
        let ttft_ms = first.saturating_duration_since(started).as_secs_f64() * 1000.0;
        let decode_secs = first.elapsed().as_secs_f64();
        let tok_s = if self.stream_delta_count > 1 && decode_secs > 0.005 {
            (self.stream_delta_count - 1) as f64 / decode_secs
        } else {
            0.0
        };
        Some((tok_s, self.stream_delta_count, ttft_ms))
    }

    fn nav_item(
        &self,
        id: &'static str,
        label: &'static str,
        tab: ActiveTab,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let active = self.active_tab == tab;
        div()
            .id(id)
            .px_3()
            .py(px(7.0))
            .rounded_md()
            .bg(c(if active { ACCENT } else { BG_SIDEBAR }))
            .text_sm()
            .font_weight(if active {
                gpui::FontWeight::SEMIBOLD
            } else {
                gpui::FontWeight::NORMAL
            })
            .text_color(c(if active { TEXT_PRIMARY } else { TEXT_SECONDARY }))
            .cursor_pointer()
            .hover(move |s| s.bg(c(if active { ACCENT } else { BG_ELEVATED })))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.active_tab = tab;
                this.sync_from_runtime();
                cx.notify();
            }))
            .child(label)
    }
}

impl Focusable for ClaraApp {
    fn focus_handle(&self, _: &gpui::App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for ClaraApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mut session_list = div().flex().flex_col().gap_1();
        for (idx, sess) in self.sessions.iter().enumerate() {
            let sid = sess.session_id.clone();
            let active = sid == self.active_session_id;
            session_list = session_list.child(
                div()
                    .id(("sess_row", idx))
                    .p_2()
                    .rounded_sm()
                    .bg(c(if active { BG_ELEVATED } else { BG_SIDEBAR }))
                    .border_1()
                    .border_color(c(if active { ACCENT } else { BG_SIDEBAR }))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.select_session(sid.clone(), cx);
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(c(TEXT_PRIMARY))
                            .child(sess.session_id.clone()),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(c(TEXT_MUTED))
                            .child(format!("{} turns", sess.turn_count)),
                    ),
            );
        }

        let sidebar = div()
            .w(px(250.0))
            .h_full()
            .bg(c(BG_SIDEBAR))
            .border_r_1()
            .border_color(c(BORDER))
            .p_3()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .text_lg()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(c(TEXT_PRIMARY))
                            .child("Clara"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(c(TEXT_MUTED))
                            .child(self.ui_state.active_persona.name.clone()),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(self.nav_item("nav_chat", "Chat", ActiveTab::Chat, cx))
                    .child(self.nav_item("nav_lib", "Library", ActiveTab::Library, cx))
                    .child(self.nav_item("nav_mem", "Memory & CoVe", ActiveTab::Memory, cx))
                    .child(self.nav_item("nav_diag", "Diagnostics", ActiveTab::Diagnostics, cx))
                    .child(self.nav_item("nav_cfg", "Settings", ActiveTab::Settings, cx)),
            )
            .child(
                action_button("new_sess_btn", "+ New Session", false)
                    .on_click(cx.listener(|this, _, _, cx| this.create_new_session(cx))),
            )
            .child(
                div()
                    .id("sidebar_sessions_scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .track_scroll(&self.sidebar_scroll)
                    .child(session_list),
            )
            .child(
                div()
                    .pt_2()
                    .border_t_1()
                    .border_color(c(BORDER))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(badge(
                        if self.daemon_status.running { "Daemon: Running" } else { "Daemon: Stopped" },
                        if self.daemon_status.running { SUCCESS } else { BG_ELEVATED },
                    ))
                    .child(
                        div()
                            .text_xs()
                            .text_color(c(TEXT_MUTED))
                            .child(self.status_banner.clone()),
                    ),
            );

        let content = match self.active_tab {
            ActiveTab::Chat => render_chat_view(self, cx),
            ActiveTab::Library => render_library_view(self, cx),
            ActiveTab::Memory => render_memory_view(self, cx),
            ActiveTab::Diagnostics => render_diagnostics_view(self, cx),
            ActiveTab::Settings => render_settings_view(self, cx),
        };

        div()
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|this, _: &NewSession, _, cx| {
                this.create_new_session(cx);
            }))
            .on_action(cx.listener(|_, _: &QuitApp, _, cx| {
                cx.quit();
            }))
            .flex()
            .flex_row()
            .size_full()
            .bg(c(BG_BASE))
            .text_color(c(TEXT_PRIMARY))
            .child(sidebar)
            .child(div().flex_1().h_full().overflow_hidden().child(content))
    }
}
