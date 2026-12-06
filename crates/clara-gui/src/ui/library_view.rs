use gpui::{div, prelude::*, px, AnyElement, Context};

use super::app::ClaraApp;
use super::theme::{
    action_button, badge, c, danger_button, panel_card, section_heading, BG_ELEVATED, BORDER,
    DANGER, SUCCESS, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, WARNING,
};

pub fn render_library_view(app: &ClaraApp, cx: &mut Context<ClaraApp>) -> AnyElement {
    let lib_dir = app.runtime.launch_config().library_dir;
    let stats = &app.daemon_status.stats;
    let doc_count = app.ui_state.documents.len();

    let controls = panel_card()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(section_heading("Document Library & Live Watcher"))
                .child(
                    div()
                        .text_xs()
                        .text_color(c(TEXT_SECONDARY))
                        .child(format!("Root: {}", lib_dir.display())),
                ),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap_2()
                .child(
                    action_button("lib_scan_btn", "Scan Now", true).on_click(cx.listener(
                        |this, _, _, cx| {
                            this.trigger_library_scan(cx);
                        },
                    )),
                )
                .child(if app.daemon_status.running {
                    danger_button("lib_daemon_stop", "Stop Daemon")
                        .on_click(cx.listener(|this, _, _, cx| this.toggle_daemon(cx)))
                } else {
                    action_button("lib_daemon_start", "Start Daemon", false)
                        .on_click(cx.listener(|this, _, _, cx| this.toggle_daemon(cx)))
                }),
        );

    let daemon_card = panel_card()
        .flex()
        .flex_col()
        .gap_2()
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .child(section_heading("LibraryDaemon Telemetry"))
                .child(badge(
                    if app.daemon_status.running { "RUNNING" } else { "STOPPED" },
                    if app.daemon_status.running { SUCCESS } else { BG_ELEVATED },
                )),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .flex_wrap()
                .gap_3()
                .text_xs()
                .text_color(c(TEXT_SECONDARY))
                .child(format!("Reconcile runs: {}", stats.reconcile_runs))
                .child(format!("Watch batches: {}", stats.watch_batches))
                .child(format!("Processed: {}", stats.files_processed))
                .child(format!("Ingested: {}", stats.files_ingested))
                .child(format!("Unchanged: {}", stats.files_unchanged))
                .child(format!("Failed: {}", stats.files_failed))
                .child(format!("Missing marked: {}", stats.missing_marked)),
        );

    let mut docs_card = panel_card()
        .flex()
        .flex_col()
        .gap_2()
        .child(section_heading(format!("Indexed Documents ({doc_count})")));
    if app.ui_state.documents.is_empty() {
        docs_card = docs_card.child(
            div()
                .text_xs()
                .text_color(c(TEXT_MUTED))
                .child("No documents ingested yet. Add files to the library root and click Scan Now."),
        );
    } else {
        for doc in app.ui_state.documents.iter().take(60) {
            let status_bg = match doc.status.as_str() {
                "ok" => SUCCESS,
                "needs_ocr" => WARNING,
                _ => DANGER,
            };
            docs_card = docs_card.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .p_2()
                    .rounded_sm()
                    .bg(c(BG_ELEVATED))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(c(TEXT_PRIMARY))
                                    .child(doc.source_path.clone()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(c(TEXT_MUTED))
                                    .child(format!(
                                        "format={} | v{} | avail={}{}",
                                        doc.format,
                                        doc.current_version,
                                        doc.available_at_source,
                                        if doc.warnings.is_empty() {
                                            String::new()
                                        } else {
                                            format!(" | warn={}", doc.warnings)
                                        }
                                    )),
                            ),
                    )
                    .child(badge(doc.status.clone(), status_bg)),
            );
        }
    }

    let mut formats_card = panel_card()
        .flex()
        .flex_col()
        .gap_2()
        .child(section_heading("Format Capability Matrix"));
    for fmt in &app.formats {
        formats_card = formats_card.child(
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
                        .child(div().text_xs().text_color(c(TEXT_PRIMARY)).child(fmt.format.clone()))
                        .child(div().text_xs().text_color(c(TEXT_MUTED)).child(fmt.notes.clone())),
                )
                .child(badge(
                    if fmt.supported {
                        fmt.extractor.clone()
                    } else {
                        "unsupported".to_string()
                    },
                    if fmt.supported { SUCCESS } else { WARNING },
                )),
        );
    }

    div()
        .id("library_scroll")
        .size_full()
        .overflow_y_scroll()
        .track_scroll(&app.panel_scroll)
        .p_4()
        .flex()
        .flex_col()
        .gap_3()
        .child(controls)
        .child(daemon_card)
        .child(docs_card)
        .child(formats_card)
        .into_any_element()
}
