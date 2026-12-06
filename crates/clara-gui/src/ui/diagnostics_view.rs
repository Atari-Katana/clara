use clara_soul::diagnostics::CheckStatus;
use gpui::{div, prelude::*, px, AnyElement, Context};

use super::app::ClaraApp;
use super::theme::{
    action_button, badge, c, panel_card, section_heading, BG_ELEVATED, BORDER, DANGER, SUCCESS,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, WARNING,
};

pub fn render_diagnostics_view(app: &ClaraApp, cx: &mut Context<ClaraApp>) -> AnyElement {
    let header = panel_card()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(section_heading("System Diagnostics & Host Telemetry"))
                .child(div().text_xs().text_color(c(TEXT_SECONDARY)).child(format!(
                    "Scheduler dispatches: {} | Embedding: {:?}",
                    app.ui_state.total_scheduler_dispatches, app.ui_state.embedding_mode
                ))),
        )
        .child(action_button("diag_run_btn", "Run Diagnostics", true).on_click(
            cx.listener(|this, _, _, cx| this.trigger_diagnostics(cx)),
        ));

    let mut checks_card = panel_card()
        .flex()
        .flex_col()
        .gap_2()
        .child(section_heading("Programmatic Health Checks"));

    if let Some(ref rep) = app.diagnostics {
        checks_card = checks_card.child(
            div()
                .text_xs()
                .text_color(c(TEXT_MUTED))
                .child(format!("Engine: {}", rep.engine)),
        );
        for chk in &rep.checks {
            let (label, bg) = match chk.status {
                CheckStatus::Pass => ("PASS", SUCCESS),
                CheckStatus::Warn => ("WARN", WARNING),
                CheckStatus::Fail => ("FAIL", DANGER),
            };
            checks_card = checks_card.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .p_2()
                    .rounded_sm()
                    .bg(c(BG_ELEVATED))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .child(div().text_xs().text_color(c(TEXT_PRIMARY)).child(chk.name.clone()))
                            .child(div().text_xs().text_color(c(TEXT_MUTED)).child(chk.detail.clone())),
                    )
                    .child(badge(label, bg)),
            );
        }
    }

    let mut errors_card = panel_card()
        .flex()
        .flex_col()
        .gap_1()
        .child(section_heading("Runtime Error & Storage Status"));
    errors_card = errors_card
        .child(div().text_xs().text_color(c(TEXT_SECONDARY)).child(format!(
            "Persona last error: {}",
            app.ui_state.persona_last_error.as_deref().unwrap_or("none")
        )))
        .child(div().text_xs().text_color(c(TEXT_SECONDARY)).child(format!(
            "Storage last error: {}",
            app.ui_state.last_storage_error.as_deref().unwrap_or("none")
        )));

    let mut tools_card = panel_card()
        .flex()
        .flex_col()
        .gap_2()
        .child(section_heading("Detected Host Profiling & GPU Tools"));
    for tool in &app.host_tools {
        tools_card = tools_card.child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .py(px(4.0))
                .border_b_1()
                .border_color(c(BORDER))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .flex_1()
                        .child(div().text_xs().text_color(c(TEXT_PRIMARY)).child(tool.name.clone()))
                        .child(div().text_xs().text_color(c(TEXT_MUTED)).child(tool.detail.clone())),
                )
                .child(badge(
                    if tool.available { "available" } else { "unavailable" },
                    if tool.available { SUCCESS } else { BG_ELEVATED },
                )),
        );
    }

    div()
        .id("diag_scroll")
        .size_full()
        .overflow_y_scroll()
        .track_scroll(&app.panel_scroll)
        .p_4()
        .flex()
        .flex_col()
        .gap_3()
        .child(header)
        .child(checks_card)
        .child(errors_card)
        .child(tools_card)
        .into_any_element()
}
