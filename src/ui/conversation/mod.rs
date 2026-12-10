use crate::core::conversation::MessageRole;
use crate::ui::bridge::{UiBridge, UiCommand, UiSharedState};
use egui::{Color32, RichText};

#[derive(Default)]
pub struct ConversationViewState {
    pub input_draft: String,
}

pub fn render(
    ui: &mut egui::Ui,
    bridge: &UiBridge,
    st: &UiSharedState,
    local: &mut ConversationViewState,
) {
    ui.horizontal(|ui| {
        ui.heading("Conversation");
        ui.separator();
        if let Some(active) = &st.active_persona {
            ui.label(
                RichText::new(format!(
                    "Active: {} [{}] | Voice: {}",
                    active.display_name, active.avatar, active.voice_config.tts_voice
                ))
                .strong(),
            );
            if let Some(insp) = &st.inspector
                && insp.persona.id == active.id {
                    ui.separator();
                    ui.colored_label(
                        Color32::from_rgb(130, 210, 255),
                        format!(
                            "Bhava Mood: {} ({:.2})",
                            insp.bhava.mood_state, insp.bhava.intensity
                        ),
                    );
                }
        } else {
            ui.colored_label(
                Color32::from_rgb(240, 180, 90),
                "No persona active — select one below or in Persona Manager",
            );
        }
    });

    ui.separator();

    // Quick Persona Selector bar
    ui.horizontal_wrapped(|ui| {
        ui.label("Personas:");
        for p in &st.personas {
            let is_active = st.active_persona.as_ref().is_some_and(|a| a.id == p.id);
            let label = format!("{} ({})", p.display_name, p.voice_config.tts_voice);
            if ui.selectable_label(is_active, label).clicked() && !is_active {
                bridge.send(UiCommand::SelectAndActivatePersona(p.id));
            }
        }
        if let Some(active) = &st.active_persona
            && ui.button("Deactivate & Save Diary").clicked() {
                bridge.send(UiCommand::DeactivatePersona(active.id));
            }
    });

    ui.separator();

    // Message history scroll region
    let avail_h = (ui.available_height() - 125.0).max(160.0);
    egui::ScrollArea::vertical()
        .id_salt("conv_scroll")
        .max_height(avail_h)
        .stick_to_bottom(true)
        .show(ui, |ui| {
            if st.messages.is_empty() && st.streaming_reply.is_empty() {
                ui.label(
                    RichText::new("No messages in this session yet. Send a message or use the microphone.")
                        .italics()
                        .color(Color32::GRAY),
                );
            }
            for msg in &st.messages {
                let is_user = msg.role == MessageRole::User;
                let frame_fill = if is_user {
                    Color32::from_rgb(35, 48, 66)
                } else {
                    Color32::from_rgb(42, 42, 52)
                };
                egui::Frame::new()
                    .fill(frame_fill)
                    .corner_radius(6.0)
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let speaker = if is_user {
                                "You".to_string()
                            } else {
                                st.active_persona
                                    .as_ref()
                                    .map(|p| p.display_name.clone())
                                    .unwrap_or_else(|| "Assistant".to_string())
                            };
                            ui.label(RichText::new(speaker).strong());
                            ui.label(
                                RichText::new(msg.created_at.format("%H:%M:%S").to_string())
                                    .small()
                                    .color(Color32::GRAY),
                            );
                            if let Some(pr) = &msg.palace_ref {
                                ui.label(
                                    RichText::new(format!("[Palace: {pr}]"))
                                        .small()
                                        .color(Color32::from_rgb(130, 195, 145)),
                                );
                            }
                            if !is_user
                                && let Some(active) = &st.active_persona
                                    && active.voice_config.tts_enabled && ui.small_button("Speak").clicked() {
                                        bridge.send(UiCommand::SpeakText {
                                            text: msg.content.clone(),
                                            voice: active.voice_config.clone(),
                                        });
                                    }
                        });
                        ui.label(&msg.content);
                    });
                ui.add_space(4.0);
            }

            if st.is_generating || !st.streaming_reply.is_empty() {
                egui::Frame::new()
                    .fill(Color32::from_rgb(48, 46, 62))
                    .corner_radius(6.0)
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new("Generating response...").strong());
                        ui.label(&st.streaming_reply);
                    });
            }
        });

    ui.separator();

    // Audio & Input Controls
    ui.horizontal(|ui| {
        if st.is_recording {
            if ui.button("Cancel Mic").clicked() {
                bridge.send(UiCommand::CancelMicRecording);
            }
            ui.add(
                egui::ProgressBar::new((st.live_rms * 8.0).clamp(0.0, 1.0))
                    .desired_width(120.0)
                    .text(format!("RMS {:.3}", st.live_rms)),
            );
        } else if ui
            .add_enabled(!st.is_generating, egui::Button::new("Record Mic (Parakeet)"))
            .clicked()
        {
            bridge.send(UiCommand::StartMicRecording);
        }

        if st.is_speaking && ui.button("Stop TTS").clicked() {
            bridge.send(UiCommand::StopSpeaking);
        }

        let mut auto_speak = st.auto_speak;
        if ui.checkbox(&mut auto_speak, "Auto-speak (Kokoro)").changed()
            && let Ok(mut w) = bridge.state.write() {
                w.auto_speak = auto_speak;
            }
    });

    ui.horizontal(|ui| {
        let resp = ui.add(
            egui::TextEdit::multiline(&mut local.input_draft)
                .desired_rows(3)
                .desired_width((ui.available_width() - 100.0).max(200.0))
                .hint_text("Type a message to your active persona..."),
        );
        let send_shortcut =
            resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter) && i.modifiers.ctrl);
        let can_send = !st.is_generating && !local.input_draft.trim().is_empty();
        if ui.add_enabled(can_send, egui::Button::new("Send")).clicked()
            || (can_send && send_shortcut)
        {
            let text = local.input_draft.trim().to_string();
            local.input_draft.clear();
            bridge.send(UiCommand::SendUserMessage(text));
        }
    });
}
