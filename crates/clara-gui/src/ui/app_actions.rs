use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clara_soul::adapter::SoulEventKind;
use clara_soul::memory::{MemoryScope, TurnStatus};
use clara_soul::profiling::detect_host_profiling_tools;
use gpui::Context;

use crate::runtime::types::TurnStreamUpdate;

use super::app::ClaraApp;

impl ClaraApp {
    pub fn toggle_scope(&mut self, scope: MemoryScope, cx: &mut Context<Self>) {
        if let Some(pos) = self.allowed_scopes.iter().position(|s| *s == scope) {
            if self.allowed_scopes.len() > 1 {
                self.allowed_scopes.remove(pos);
            }
        } else {
            self.allowed_scopes.push(scope);
        }
        cx.notify();
    }

    pub fn create_new_session(&mut self, cx: &mut Context<Self>) {
        let next_idx = self.sessions.len() + 1;
        let new_id = format!(
            "gui_session_{next_idx}_{}",
            clara_soul::storage::SoulStore::now_secs()
        );
        match self.runtime.create_session(&new_id, None) {
            Ok(()) => {
                self.active_session_id = new_id;
                self.turn_stats_by_seq.clear();
                self.sync_from_runtime();
                self.status_banner = format!("Created session {}", self.active_session_id);
            }
            Err(err) => self.status_banner = format!("Create session failed: {err}"),
        }
        cx.notify();
    }

    pub fn select_session(&mut self, session_id: String, cx: &mut Context<Self>) {
        if self.in_flight_cancel.is_some() {
            return;
        }
        self.active_session_id = session_id;
        self.turn_stats_by_seq.clear();
        self.turns = self
            .runtime
            .load_session_turns(&self.active_session_id, 100)
            .unwrap_or_default();
        self.chat_scroll.scroll_to_bottom();
        cx.notify();
    }

    pub fn cancel_current_turn(&mut self, cx: &mut Context<Self>) {
        if let Some(ref cancel) = self.in_flight_cancel {
            cancel.cancel();
            self.status_banner = "Cancellation requested...".into();
            cx.notify();
        }
    }

    pub fn send_chat_message(&mut self, cx: &mut Context<Self>) {
        if self.in_flight_cancel.is_some() {
            return;
        }
        let msg = self.chat_input.read(cx).text();
        let trimmed = msg.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        self.chat_input.update(cx, |input, cx| input.clear(cx));

        let max_tokens = self.runtime.launch_config().max_output_tokens;
        let (cancel, rx) = self.runtime.start_turn(
            self.active_session_id.clone(),
            trimmed,
            self.allowed_scopes.clone(),
            self.is_nvsr_fiction,
            max_tokens,
        );
        self.in_flight_cancel = Some(cancel);
        self.streaming_text.clear();
        self.streaming_reasoning.clear();
        self.streaming_draft_replaced = None;
        self.turn_started_at = Some(Instant::now());
        self.first_token_at = None;
        self.stream_delta_count = 0;
        self.status_banner = "Prefilling / streaming response...".into();
        cx.notify();

        cx.spawn(async move |this, cx| {
            let mut ticks = 0u64;
            loop {
                ticks = ticks.wrapping_add(1);
                let mut done = false;
                let mut batch = Vec::new();
                while let Ok(item) = rx.try_recv() {
                    batch.push(item);
                }
                if !batch.is_empty() {
                    let _ = this.update(cx, |app, cx| {
                        for item in batch {
                            match item {
                                TurnStreamUpdate::Event(ev) => match ev.kind {
                                    SoulEventKind::TextDelta(d) => {
                                        app.first_token_at.get_or_insert_with(Instant::now);
                                        app.stream_delta_count += 1;
                                        app.streaming_text.push_str(&d);
                                    }
                                    SoulEventKind::ReasoningMeta(r) => {
                                        if !app.streaming_reasoning.is_empty() {
                                            app.streaming_reasoning.push_str(" | ");
                                        }
                                        app.streaming_reasoning.push_str(&r);
                                    }
                                    SoulEventKind::DraftReplaced(txt) => {
                                        app.streaming_draft_replaced = Some(txt.clone());
                                        app.streaming_text = txt;
                                    }
                                    SoulEventKind::Failed(err) => {
                                        app.status_banner = format!("Turn error: {err}");
                                    }
                                    _ => {}
                                },
                                TurnStreamUpdate::Finished(res) => {
                                    app.in_flight_cancel = None;
                                    app.turn_started_at = None;
                                    app.first_token_at = None;
                                    app.stream_delta_count = 0;
                                    app.streaming_text.clear();
                                    app.streaming_reasoning.clear();
                                    app.streaming_draft_replaced = None;
                                    app.sync_from_runtime();
                                    match *res {
                                        Ok(outcome) => {
                                            let stats = outcome.throughput;
                                            app.last_turn_stats = Some(stats.clone());
                                            if let Some(last_assistant) = app
                                                .turns
                                                .iter()
                                                .rev()
                                                .find(|t| t.status == TurnStatus::AcceptedAssistant)
                                            {
                                                app.turn_stats_by_seq
                                                    .insert(last_assistant.seq, stats.clone());
                                            }
                                            app.status_banner = format!(
                                                "Turn finished ({:.1} tok/s, {} tok, TTFT {:.0}ms)",
                                                stats.decode_tok_s,
                                                stats.completion_tokens,
                                                stats.ttft_ms
                                            );
                                        }
                                        Err(err) => {
                                            app.status_banner = format!("Turn failed: {err}");
                                        }
                                    }
                                    app.chat_scroll.scroll_to_bottom();
                                    done = true;
                                }
                            }
                        }
                        cx.notify();
                    });
                } else if ticks.is_multiple_of(16) {
                    let _ = this.update(cx, |app, cx| {
                        if let Some((tok_s, deltas, _)) = app.live_stream_metrics()
                            && tok_s > 0.0
                        {
                            app.status_banner =
                                format!("Streaming ({tok_s:.1} tok/s, {deltas} chunks)...");
                        }
                        cx.notify();
                    });
                }
                if done {
                    break;
                }
                cx.background_executor().timer(Duration::from_millis(16)).await;
            }
        })
        .detach();
    }

    pub fn trigger_library_scan(&mut self, cx: &mut Context<Self>) {
        let rt = Arc::clone(&self.runtime);
        self.status_banner = "Scanning library directory...".into();
        cx.notify();
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { rt.refresh_library() })
                .await;
            let _ = this.update(cx, |app, cx| {
                match res {
                    Ok(rep) => {
                        app.status_banner = format!(
                            "Library scan: ingested={}, unchanged={}, failed={}",
                            rep.ingested, rep.unchanged, rep.failed
                        );
                    }
                    Err(e) => app.status_banner = format!("Library scan failed: {e}"),
                }
                app.sync_from_runtime();
                cx.notify();
            });
        })
        .detach();
    }

    pub fn toggle_daemon(&mut self, cx: &mut Context<Self>) {
        if self.daemon_status.running {
            self.daemon_status = self.runtime.stop_daemon();
            self.status_banner = "LibraryDaemon stopped".into();
        } else {
            match self.runtime.start_daemon() {
                Ok(st) => {
                    self.daemon_status = st;
                    self.status_banner = "LibraryDaemon started & reconciling".into();
                }
                Err(e) => self.status_banner = format!("Daemon error: {e}"),
            }
        }
        self.sync_from_runtime();
        cx.notify();
    }

    pub fn run_memory_search(&mut self, cx: &mut Context<Self>) {
        let query = self.memory_search_input.read(cx).text();
        if query.trim().is_empty() {
            return;
        }
        match self.runtime.search_memory(&query, self.allowed_scopes.clone()) {
            Ok(rep) => {
                self.status_banner = format!("Search returned {} results", rep.results.len());
                self.search_report = Some(rep);
            }
            Err(e) => self.status_banner = format!("Search failed: {e}"),
        }
        cx.notify();
    }

    pub fn reload_memory_tab(&mut self, cx: &mut Context<Self>) {
        self.sync_from_runtime();
        self.status_banner = "Reloaded SQLite memory items & beacons".into();
        cx.notify();
    }

    pub fn forget_memory_item(&mut self, id: String, scope: String, cx: &mut Context<Self>) {
        match self.runtime.forget_memory_item(&id, &scope) {
            Ok(()) => {
                self.sync_from_runtime();
                self.status_banner = format!("Forgot item {id} via RetentionGovernor");
            }
            Err(e) => self.status_banner = format!("Forget rejected: {e}"),
        }
        cx.notify();
    }

    pub fn trigger_diagnostics(&mut self, cx: &mut Context<Self>) {
        let rt = Arc::clone(&self.runtime);
        self.status_banner = "Running diagnostics...".into();
        cx.notify();
        cx.spawn(async move |this, cx| {
            let (diag, tools) = cx
                .background_executor()
                .spawn(async move { (rt.run_diagnostics(), detect_host_profiling_tools()) })
                .await;
            let _ = this.update(cx, |app, cx| {
                app.diagnostics = Some(diag);
                app.host_tools = tools;
                app.sync_from_runtime();
                app.status_banner = "Diagnostics complete".into();
                cx.notify();
            });
        })
        .detach();
    }

    pub fn apply_backend_settings(&mut self, cx: &mut Context<Self>) {
        let mut next = self.runtime.launch_config();
        let base_url = self.set_base_url.read(cx).text();
        let model = self.set_model_name.read(cx).text();
        let llm_dir = self.set_llm_dir.read(cx).text();
        let draft_dir = self.set_draft_dir.read(cx).text();
        let lib_dir = self.set_library_dir.read(cx).text();
        let max_tok = self.set_max_tokens.read(cx).text();

        next.base_url = (!base_url.trim().is_empty()).then(|| base_url.trim().to_string());
        if !model.trim().is_empty() {
            next.model_name = model.trim().to_string();
        }
        next.llm_dir = (!llm_dir.trim().is_empty()).then(|| PathBuf::from(llm_dir.trim()));
        next.draft_dir = (!draft_dir.trim().is_empty()).then(|| PathBuf::from(draft_dir.trim()));
        if !lib_dir.trim().is_empty() {
            next.library_dir = PathBuf::from(lib_dir.trim());
        }
        if let Ok(tok) = max_tok.trim().parse::<usize>()
            && tok > 0
        {
            next.max_output_tokens = tok;
        }

        let rt = Arc::clone(&self.runtime);
        self.status_banner = "Loading backend weights...".into();
        cx.notify();
        cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { rt.reconnect_backend(next) })
                .await;
            let _ = this.update(cx, |app, cx| {
                match res {
                    Ok(desc) => {
                        app.sync_from_runtime();
                        app.status_banner =
                            format!("Connected: {} ({})", desc.kind, desc.detail);
                    }
                    Err(e) => {
                        app.status_banner = format!("Reconnect failed (kept active): {e}");
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn reload_persona_from_disk(&mut self, cx: &mut Context<Self>) {
        match self.runtime.reload_persona() {
            Ok(snap) => {
                self.set_persona_name.update(cx, |i, cx| i.set_text(&snap.name, cx));
                self.set_persona_bio.update(cx, |i, cx| i.set_text(&snap.biography, cx));
                self.set_persona_chat.update(cx, |i, cx| i.set_text(&snap.chat_prompt, cx));
                self.set_persona_cog.update(cx, |i, cx| i.set_text(&snap.cognitive_prompt, cx));
                self.sync_from_runtime();
                self.status_banner = format!("Reloaded persona ({})", snap.name);
            }
            Err(e) => self.status_banner = format!("Persona reload failed: {e}"),
        }
        cx.notify();
    }

    pub fn save_persona_changes(&mut self, cx: &mut Context<Self>) {
        let name = self.set_persona_name.read(cx).text();
        let bio = self.set_persona_bio.read(cx).text();
        let chat = self.set_persona_chat.read(cx).text();
        let cog = self.set_persona_cog.read(cx).text();
        match self.runtime.save_persona(&name, &bio, &chat, &cog) {
            Ok(snap) => {
                self.sync_from_runtime();
                self.status_banner = format!("Saved persona rev {}", &snap.revision_hash[..12]);
            }
            Err(e) => self.status_banner = format!("Save persona failed: {e}"),
        }
        cx.notify();
    }
}
