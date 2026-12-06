use clara_soul::memory::{MemoryScope, TurnStatus};
use gpui::{div, prelude::*, px, AnyElement, Context};

use super::app::ClaraApp;
use super::theme::{
    action_button, badge, c, danger_button, panel_card, ACCENT, BG_ELEVATED, BG_SURFACE, BORDER,
    DANGER, SUCCESS, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, WARNING,
};

fn scope_chip(
    id: &'static str,
    label: &'static str,
    active: bool,
    cx: &mut Context<ClaraApp>,
    scope: MemoryScope,
) -> AnyElement {
    div()
        .id(id)
        .px_2()
        .py(px(3.0))
        .rounded_sm()
        .border_1()
        .border_color(c(if active { ACCENT } else { BORDER }))
        .bg(c(if active { ACCENT } else { BG_ELEVATED }))
        .text_xs()
        .text_color(c(TEXT_PRIMARY))
        .cursor_pointer()
        .on_click(cx.listener(move |this, _, _, cx| {
            this.toggle_scope(scope.clone(), cx);
        }))
        .child(label)
        .into_any_element()
}

pub fn render_chat_view(app: &ClaraApp, cx: &mut Context<ClaraApp>) -> AnyElement {
    let has_personal = app.allowed_scopes.contains(&MemoryScope::Personal);
    let has_operational = app.allowed_scopes.contains(&MemoryScope::Operational);
    let has_project = app
        .allowed_scopes
        .iter()
        .any(|s| matches!(s, MemoryScope::Project(_)));
    let streaming = app.in_flight_cancel.is_some();

    let speed_badge = if streaming {
        if let Some((tok_s, _, _)) = app.live_stream_metrics() {
            (
                if tok_s > 0.0 {
                    format!("{tok_s:.1} tok/s (live)")
                } else {
                    "Streaming...".into()
                },
                SUCCESS,
            )
        } else if let Some(started) = app.turn_started_at {
            (
                format!("Prefilling {:.1}s", started.elapsed().as_secs_f64()),
                ACCENT,
            )
        } else {
            ("Streaming...".into(), ACCENT)
        }
    } else if let Some(ref stats) = app.last_turn_stats {
        (format!("{:.1} tok/s", stats.decode_tok_s), SUCCESS)
    } else {
        ("— tok/s".into(), BG_ELEVATED)
    };

    let header = div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .px_4()
        .py_3()
        .border_b_1()
        .border_color(c(BORDER))
        .bg(c(BG_SURFACE))
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap_2()
                .child(badge(
                    format!("Session: {}", app.active_session_id),
                    BG_ELEVATED,
                ))
                .child(badge(
                    format!(
                        "{} (ctx {})",
                        app.backend_desc.kind, app.backend_desc.context_window
                    ),
                    BG_ELEVATED,
                ))
                .child(badge(speed_badge.0, speed_badge.1)),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap_2()
                .child(div().text_xs().text_color(c(TEXT_MUTED)).child("Scopes:"))
                .child(scope_chip(
                    "scope_personal",
                    "Personal",
                    has_personal,
                    cx,
                    MemoryScope::Personal,
                ))
                .child(scope_chip(
                    "scope_operational",
                    "Operational",
                    has_operational,
                    cx,
                    MemoryScope::Operational,
                ))
                .child(scope_chip(
                    "scope_project",
                    "Project",
                    has_project,
                    cx,
                    MemoryScope::Project("default".into()),
                ))
                .child(
                    div()
                        .id("toggle_nvsr")
                        .px_2()
                        .py(px(3.0))
                        .rounded_sm()
                        .border_1()
                        .border_color(c(if app.is_nvsr_fiction { WARNING } else { BORDER }))
                        .bg(c(if app.is_nvsr_fiction { WARNING } else { BG_ELEVATED }))
                        .text_xs()
                        .text_color(c(TEXT_PRIMARY))
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.is_nvsr_fiction = !this.is_nvsr_fiction;
                            cx.notify();
                        }))
                        .child(if app.is_nvsr_fiction {
                            "NVSR Fiction: ON"
                        } else {
                            "NVSR Fiction: OFF"
                        }),
                ),
        );

    let mut message_list = div().flex().flex_col().gap_3();
    if app.turns.is_empty() && !streaming {
        message_list = message_list.child(
            panel_card()
                .text_sm()
                .text_color(c(TEXT_SECONDARY))
                .child(format!(
                    "Connected to {} ({}). Ask Clara anything — turns persist in SQLite and verify through CoVe.",
                    app.backend_desc.kind, app.backend_desc.detail
                )),
        );
    }

    for turn in &app.turns {
        let is_user = turn.role == "user";
        let (title, accent) = match turn.status {
            TurnStatus::AcceptedUser => ("You", ACCENT),
            TurnStatus::AcceptedAssistant => (app.ui_state.active_persona.name.as_str(), SUCCESS),
            TurnStatus::InterruptedReply => ("Clara (Interrupted)", WARNING),
            TurnStatus::RejectedDraft => ("Draft (Replaced by CoVe)", DANGER),
        };
        message_list = message_list.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .p_3()
                .rounded_md()
                .border_1()
                .border_color(c(if is_user { ACCENT } else { BORDER }))
                .bg(c(if is_user { BG_ELEVATED } else { BG_SURFACE }))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .child(badge(title.to_string(), accent))
                        .child(
                            div()
                                .text_xs()
                                .text_color(c(TEXT_MUTED))
                                .child(
                                    if !is_user
                                        && app.turn_stats_by_seq.contains_key(&turn.seq)
                                    {
                                        let s = &app.turn_stats_by_seq[&turn.seq];
                                        format!(
                                            "{:.1} tok/s · {} tok · TTFT {:.0}ms · seq {}",
                                            s.decode_tok_s,
                                            s.completion_tokens,
                                            s.ttft_ms,
                                            turn.seq
                                        )
                                    } else {
                                        format!("seq {}", turn.seq)
                                    },
                                ),
                        ),
                )
                .child(
                    div()
                        .text_sm()
                        .text_color(c(TEXT_PRIMARY))
                        .child(turn.content.clone()),
                ),
        );
    }

    if streaming {
        let live_right = if let Some((tok_s, deltas, ttft_ms)) = app.live_stream_metrics() {
            if tok_s > 0.0 {
                format!("{tok_s:.1} tok/s · {deltas} chunks · TTFT {ttft_ms:.0}ms")
            } else {
                format!("{deltas} chunks · TTFT {ttft_ms:.0}ms")
            }
        } else if let Some(started) = app.turn_started_at {
            format!("Prefilling prompt ({:.1}s)...", started.elapsed().as_secs_f64())
        } else {
            "SharedScheduler + CoVe".into()
        };
        let mut live_card = panel_card().flex().flex_col().gap_2().child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .child(badge("Streaming response...".to_string(), ACCENT))
                .child(
                    div()
                        .text_xs()
                        .text_color(c(TEXT_MUTED))
                        .child(live_right),
                ),
        );
        if !app.streaming_reasoning.is_empty() {
            live_card = live_card.child(
                div()
                    .p_2()
                    .rounded_sm()
                    .bg(c(BG_ELEVATED))
                    .text_xs()
                    .text_color(c(TEXT_MUTED))
                    .child(format!("Reasoning: {}", app.streaming_reasoning)),
            );
        }
        if let Some(ref replacement) = app.streaming_draft_replaced {
            live_card = live_card.child(
                div()
                    .p_2()
                    .rounded_sm()
                    .bg(c(BG_ELEVATED))
                    .text_xs()
                    .text_color(c(WARNING))
                    .child(format!("CoVe draft replacement: {replacement}")),
            );
        }
        live_card = live_card.child(
            div()
                .text_sm()
                .text_color(c(TEXT_PRIMARY))
                .child(if app.streaming_text.is_empty() {
                    "Generating...".to_string()
                } else {
                    app.streaming_text.clone()
                }),
        );
        message_list = message_list.child(live_card);
    }

    if let Some(ref report) = app.ui_state.last_evidence_report {
        let status_bg = match report.overall_status.as_str() {
            "verified" => SUCCESS,
            "refuted" | "rejected" => DANGER,
            _ => BG_ELEVATED,
        };
        message_list = message_list.child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .px_3()
                .py_2()
                .rounded_md()
                .bg(c(BG_SURFACE))
                .border_1()
                .border_color(c(BORDER))
                .child(badge(format!("CoVe: {}", report.overall_status), status_bg))
                .child(
                    div()
                        .text_xs()
                        .text_color(c(TEXT_MUTED))
                        .child(match app.last_turn_stats {
                            Some(ref s) => format!(
                                "claims={}, elapsed={}ms, dispatches={}, {:.1} tok/s ({}→{} tok, TTFT {:.0}ms)",
                                report.claims.len(),
                                report.elapsed_ms,
                                app.ui_state.total_scheduler_dispatches,
                                s.decode_tok_s,
                                s.prompt_tokens,
                                s.completion_tokens,
                                s.ttft_ms
                            ),
                            None => format!(
                                "claims={}, elapsed={}ms, dispatches={}",
                                report.claims.len(),
                                report.elapsed_ms,
                                app.ui_state.total_scheduler_dispatches
                            ),
                        }),
                ),
        );
    }

    let mut composer = div()
        .flex()
        .flex_row()
        .items_center()
        .gap_2()
        .p_3()
        .border_t_1()
        .border_color(c(BORDER))
        .bg(c(BG_SURFACE))
        .child(div().flex_1().child(app.chat_input.clone()));
    if streaming {
        composer = composer.child(
            danger_button("stop_turn_btn", "Stop").on_click(cx.listener(|this, _, _, cx| {
                this.cancel_current_turn(cx);
            })),
        );
    } else {
        composer = composer.child(
            action_button("send_turn_btn", "Send", true).on_click(cx.listener(
                |this, _, _, cx| {
                    this.send_chat_message(cx);
                },
            )),
        );
    }

    div()
        .flex()
        .flex_col()
        .size_full()
        .child(header)
        .child(
            div()
                .id("chat_scroll_area")
                .flex_1()
                .overflow_y_scroll()
                .track_scroll(&app.chat_scroll)
                .p_4()
                .child(message_list),
        )
        .child(composer)
        .into_any_element()
}
