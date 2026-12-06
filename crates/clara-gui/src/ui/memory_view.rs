use clara_soul::verification::ClaimVerdict;
use gpui::{div, prelude::*, px, AnyElement, Context};

use super::app::ClaraApp;
use super::theme::{
    action_button, badge, c, danger_button, panel_card, section_heading, ACCENT, BG_ELEVATED,
    BORDER, DANGER, SUCCESS, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, WARNING,
};

pub fn render_memory_view(app: &ClaraApp, cx: &mut Context<ClaraApp>) -> AnyElement {
    let search_bar = panel_card()
        .flex()
        .flex_col()
        .gap_2()
        .child(section_heading("Hybrid Memory Search (FTS5 + Vector RRF)"))
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap_2()
                .child(div().flex_1().child(app.memory_search_input.clone()))
                .child(action_button("mem_search_btn", "Search", true).on_click(
                    cx.listener(|this, _, _, cx| this.run_memory_search(cx)),
                ))
                .child(action_button("mem_refresh_btn", "Reload DB", false).on_click(
                    cx.listener(|this, _, _, cx| this.reload_memory_tab(cx)),
                )),
        );

    let mut results_card = panel_card()
        .flex()
        .flex_col()
        .gap_2()
        .child(section_heading("Retrieval Results"));
    if let Some(ref rep) = app.search_report {
        results_card = results_card.child(
            div()
                .text_xs()
                .text_color(c(TEXT_MUTED))
                .child(format!(
                    "lexical_hits={}, vector_hits={}, returned={}",
                    rep.lexical_hits,
                    rep.vector_hits,
                    rep.results.len()
                )),
        );
        for ev in &rep.results {
            results_card = results_card.child(
                div()
                    .p_2()
                    .rounded_sm()
                    .bg(c(BG_ELEVATED))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(badge(
                                format!("{} ({:.3})", ev.record_kind, ev.rrf_score),
                                ACCENT,
                            ))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(c(TEXT_MUTED))
                                    .child(format!(
                                        "{} | {} | {}",
                                        ev.scope, ev.verification_status, ev.locator
                                    )),
                            ),
                    )
                    .child(div().text_xs().text_color(c(TEXT_PRIMARY)).child(ev.text.clone())),
            );
        }
    } else {
        results_card = results_card.child(
            div()
                .text_xs()
                .text_color(c(TEXT_MUTED))
                .child("Enter a query above and press Enter or click Search."),
        );
    }

    let mut items_card = panel_card()
        .flex()
        .flex_col()
        .gap_2()
        .child(section_heading(format!(
            "Long-Term Memory Items ({})",
            app.memory_items.len()
        )));
    if app.memory_items.is_empty() {
        items_card = items_card.child(
            div()
                .text_xs()
                .text_color(c(TEXT_MUTED))
                .child("No long-term memory records stored yet."),
        );
    } else {
        for (idx, item) in app.memory_items.iter().enumerate() {
            let item_id = item.id.clone();
            let item_scope = item.scope.clone();
            let is_forgotten = item.visibility == "forgotten";
            items_card = items_card.child(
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
                            .gap_1()
                            .child(div().text_xs().text_color(c(TEXT_PRIMARY)).child(item.text_content.clone()))
                            .child(div().text_xs().text_color(c(TEXT_MUTED)).child(format!(
                                "{} | scope={} | {} | vis={}",
                                item.source_kind, item.scope, item.verification_status, item.visibility
                            ))),
                    )
                    .child(if is_forgotten {
                        badge("forgotten", BG_ELEVATED).into_any_element()
                    } else {
                        danger_button(("forget_mem", idx), "Forget")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.forget_memory_item(item_id.clone(), item_scope.clone(), cx);
                            }))
                            .into_any_element()
                    }),
            );
        }
    }

    let mut beacons_card = panel_card()
        .flex()
        .flex_col()
        .gap_2()
        .child(section_heading(format!(
            "Recall Beacons ({})",
            app.beacons.len()
        )));
    if app.beacons.is_empty() {
        beacons_card = beacons_card.child(
            div()
                .text_xs()
                .text_color(c(TEXT_MUTED))
                .child("No recall beacons recorded yet."),
        );
    } else {
        for b in &app.beacons {
            beacons_card = beacons_card.child(
                div()
                    .p_2()
                    .rounded_sm()
                    .bg(c(BG_ELEVATED))
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(div().text_xs().text_color(c(TEXT_PRIMARY)).child(b.title.clone()))
                            .child(div().text_xs().text_color(c(TEXT_MUTED)).child(b.cue_text.clone())),
                    )
                    .child(badge(
                        if b.disabled {
                            "disabled".to_string()
                        } else if b.pinned {
                            "pinned".to_string()
                        } else {
                            b.verification_status.clone()
                        },
                        if b.disabled { DANGER } else { ACCENT },
                    )),
            );
        }
    }

    let mut manifest_card = panel_card()
        .flex()
        .flex_col()
        .gap_2()
        .child(section_heading("Latest Context Manifest & CoVe Verification"));
    if let Some(ref mf) = app.ui_state.last_context_manifest {
        manifest_card = manifest_card.child(div().text_xs().text_color(c(TEXT_SECONDARY)).child(
            format!(
                "Prompt tokens: {}/{} (mandatory={}, short_term={}, long_term={}, beacon={})",
                mf.total_prompt_tokens,
                mf.available_prompt_tokens,
                mf.mandatory_tokens,
                mf.short_term_tokens,
                mf.long_term_tokens,
                mf.beacon_tokens
            ),
        ));
    }
    if let Some(ref ev) = app.ui_state.last_evidence_report {
        manifest_card = manifest_card.child(div().text_xs().text_color(c(TEXT_SECONDARY)).child(
            format!(
                "CoVe status={} | mode={:?} | calls={} | repairs={} | {}ms",
                ev.overall_status, ev.mode, ev.model_calls_used, ev.repair_attempts_used, ev.elapsed_ms
            ),
        ));
        for cl in &ev.claims {
            let v_bg = match cl.verdict {
                ClaimVerdict::Supported => SUCCESS,
                ClaimVerdict::Contradicted => DANGER,
                ClaimVerdict::InsufficientEvidence | ClaimVerdict::NotChecked => WARNING,
            };
            manifest_card = manifest_card.child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .py(px(4.0))
                    .border_b_1()
                    .border_color(c(BORDER))
                    .child(div().text_xs().text_color(c(TEXT_PRIMARY)).child(cl.claim_text.clone()))
                    .child(badge(format!("{:?}", cl.verdict), v_bg)),
            );
        }
    } else if app.ui_state.last_context_manifest.is_none() {
        manifest_card = manifest_card.child(
            div()
                .text_xs()
                .text_color(c(TEXT_MUTED))
                .child("Send a chat turn to inspect live context packing and CoVe verification claims."),
        );
    }

    div()
        .id("memory_scroll")
        .size_full()
        .overflow_y_scroll()
        .track_scroll(&app.panel_scroll)
        .p_4()
        .flex()
        .flex_col()
        .gap_3()
        .child(search_bar)
        .child(results_card)
        .child(items_card)
        .child(beacons_card)
        .child(manifest_card)
        .into_any_element()
}
