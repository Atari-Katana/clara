use gpui::{div, prelude::*, AnyElement, Context, Entity};

use super::app::ClaraApp;
use super::text_input::TextInput;
use super::theme::{
    action_button, badge, c, panel_card, section_heading, BG_ELEVATED, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY,
};

fn field_row(label: &'static str, input: Entity<TextInput>) -> AnyElement {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(div().text_xs().text_color(c(TEXT_SECONDARY)).child(label))
        .child(input)
        .into_any_element()
}

pub fn render_settings_view(app: &ClaraApp, cx: &mut Context<ClaraApp>) -> AnyElement {
    let persona = &app.ui_state.active_persona;

    let backend_card = panel_card()
        .flex()
        .flex_col()
        .gap_3()
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .child(section_heading("Inference Backend & Directories"))
                .child(badge(
                    format!("Active: {}", app.backend_desc.kind),
                    BG_ELEVATED,
                )),
        )
        .child(
            div()
                .text_xs()
                .text_color(c(TEXT_MUTED))
                .child(format!(
                    "Current target: {} | Context window: {} | DB: {}",
                    app.backend_desc.detail,
                    app.backend_desc.context_window,
                    app.runtime.launch_config().db_path.display()
                )),
        )
        .child(field_row(
            "OpenAI / Ollama Base URL (leave empty to use local Dreadnought)",
            app.set_base_url.clone(),
        ))
        .child(field_row("Model Name (for OpenAI/Ollama SSE)", app.set_model_name.clone()))
        .child(field_row(
            "Local Hugging Face LLM Directory (optional)",
            app.set_llm_dir.clone(),
        ))
        .child(field_row(
            "Local EAGLE-3 Draft Directory (optional)",
            app.set_draft_dir.clone(),
        ))
        .child(field_row("Library Directory", app.set_library_dir.clone()))
        .child(field_row("Max Output Tokens", app.set_max_tokens.clone()))
        .child(
            div()
                .flex()
                .flex_row()
                .justify_end()
                .child(
                    action_button("apply_backend_btn", "Apply & Reconnect", true).on_click(
                        cx.listener(|this, _, _, cx| this.apply_backend_settings(cx)),
                    ),
                ),
        );

    let persona_card = panel_card()
        .flex()
        .flex_col()
        .gap_3()
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_between()
                .child(section_heading("Personality Configuration (personality.toml)"))
                .child(badge(
                    format!("rev {}", &persona.revision_hash[..12.min(persona.revision_hash.len())]),
                    BG_ELEVATED,
                )),
        )
        .child(
            div()
                .text_xs()
                .text_color(c(TEXT_MUTED))
                .child(format!(
                    "Source: {} | Style: warmth={}, humor={}, verbosity={}",
                    persona.source_label,
                    persona.style.warmth,
                    persona.style.humor,
                    persona.style.verbosity
                )),
        )
        .child(field_row("Persona Name", app.set_persona_name.clone()))
        .child(field_row("Biography", app.set_persona_bio.clone()))
        .child(field_row("Chat Prompt", app.set_persona_chat.clone()))
        .child(field_row("Cognitive Prompt", app.set_persona_cog.clone()))
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .justify_end()
                .gap_2()
                .child(
                    action_button("reload_persona_btn", "Reload from Disk", false).on_click(
                        cx.listener(|this, _, _, cx| this.reload_persona_from_disk(cx)),
                    ),
                )
                .child(
                    action_button("save_persona_btn", "Save Persona", true).on_click(
                        cx.listener(|this, _, _, cx| this.save_persona_changes(cx)),
                    ),
                ),
        );

    div()
        .id("settings_scroll")
        .size_full()
        .overflow_y_scroll()
        .track_scroll(&app.panel_scroll)
        .p_4()
        .flex()
        .flex_col()
        .gap_3()
        .child(backend_card)
        .child(persona_card)
        .child(
            div()
                .text_xs()
                .text_color(c(TEXT_PRIMARY))
                .child(format!("Last status: {}", app.status_banner)),
        )
        .into_any_element()
}
