use crate::core::persona::Persona;
use crate::persistence::PersonaDeletePolicy;
use crate::ui::bridge::{UiBridge, UiCommand, UiSharedState};
use bhava::presets::list_presets;
use egui::{Color32, RichText};
use uuid::Uuid;

pub struct PersonaManagerState {
    pub new_name: String,
    pub selected_preset: String,
    pub import_json_buf: String,
    pub exported_json_preview: String,
    pub confirm_delete_id: Option<Uuid>,
    pub purge_external_memories: bool,
}

impl Default for PersonaManagerState {
    fn default() -> Self {
        Self {
            new_name: String::new(),
            selected_preset: "custom".to_string(),
            import_json_buf: String::new(),
            exported_json_preview: String::new(),
            confirm_delete_id: None,
            purge_external_memories: true,
        }
    }
}

pub fn render(
    ui: &mut egui::Ui,
    bridge: &UiBridge,
    st: &UiSharedState,
    local: &mut PersonaManagerState,
    open_customization_for: &mut Option<Uuid>,
) {
    ui.heading("Persona Manager");
    ui.label("Create, activate, duplicate, export, import, customize, or delete independent stateful personas.");
    ui.separator();

    // Create new persona bar
    ui.horizontal(|ui| {
        ui.label("New Persona Name:");
        ui.text_edit_singleline(&mut local.new_name);
        ui.label("Template:");
        egui::ComboBox::from_id_salt("preset_combo")
            .selected_text(&local.selected_preset)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut local.selected_preset, "custom".to_string(), "custom");
                for &preset_id in list_presets() {
                    ui.selectable_value(
                        &mut local.selected_preset,
                        preset_id.to_string(),
                        preset_id,
                    );
                }
            });
        if ui
            .add_enabled(!local.new_name.trim().is_empty(), egui::Button::new("Create Persona"))
            .clicked()
        {
            let name = local.new_name.trim().to_string();
            let p = if local.selected_preset != "custom" {
                Persona::from_bhava_preset(&local.selected_preset, Some(&name))
                    .unwrap_or_else(|| Persona::new(name))
            } else {
                Persona::new(name)
            };
            local.new_name.clear();
            bridge.send(UiCommand::CreatePersona(p));
        }
    });

    ui.separator();

    egui::ScrollArea::vertical().id_salt("persona_list_scroll").show(ui, |ui| {
        for p in &st.personas {
            let is_active = st.active_persona.as_ref().is_some_and(|a| a.id == p.id);
            egui::Frame::new()
                .fill(if is_active {
                    Color32::from_rgb(35, 58, 52)
                } else {
                    Color32::from_rgb(36, 36, 44)
                })
                .corner_radius(6.0)
                .inner_margin(10.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("[{}] {}", p.avatar, p.display_name)).strong().size(16.0));
                        if is_active {
                            ui.colored_label(Color32::from_rgb(100, 230, 160), "ACTIVE");
                        }
                        ui.label(RichText::new(format!("UUID: {}", p.id)).small().color(Color32::GRAY));
                    });
                    ui.label(&p.description);
                    ui.label(
                        RichText::new(format!(
                            "Voice: {} ({:.2}x) | Palace NS: {} | Memoria NS: {} | Config v{}",
                            p.voice_config.tts_voice,
                            p.voice_config.speech_rate,
                            p.palace_namespace,
                            p.memoria_namespace,
                            p.config_version
                        ))
                        .small()
                        .color(Color32::LIGHT_GRAY),
                    );
                    ui.horizontal(|ui| {
                        if is_active {
                            if ui.button("Deactivate").clicked() {
                                bridge.send(UiCommand::DeactivatePersona(p.id));
                            }
                        } else if ui.button("Activate").clicked() {
                            bridge.send(UiCommand::SelectAndActivatePersona(p.id));
                        }
                        if ui.button("Customize").clicked() {
                            *open_customization_for = Some(p.id);
                        }
                        if ui.button("Inspect State").clicked() {
                            bridge.send(UiCommand::RefreshInspector {
                                persona_id: p.id,
                                range: st.inspector_range,
                            });
                        }
                        if ui.button("Duplicate").clicked() {
                            bridge.send(UiCommand::DuplicatePersona(p.id));
                        }
                        if ui.button("Export JSON").clicked() {
                            match p.export_json() {
                                Ok(j) => local.exported_json_preview = j,
                                Err(e) => local.exported_json_preview = format!("Export error: {e}"),
                            }
                        }
                        if ui.button("Delete").clicked() {
                            local.confirm_delete_id = Some(p.id);
                        }
                    });

                    if local.confirm_delete_id == Some(p.id) {
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.colored_label(Color32::from_rgb(255, 120, 120), "Confirm deletion?");
                            ui.checkbox(
                                &mut local.purge_external_memories,
                                "Purge Palace & Memoria namespaces",
                            );
                            if ui.button("Confirm Delete").clicked() {
                                let policy = if local.purge_external_memories {
                                    PersonaDeletePolicy::PurgeAll
                                } else {
                                    PersonaDeletePolicy::KeepExternalMemories
                                };
                                bridge.send(UiCommand::DeletePersona(p.id, policy));
                                local.confirm_delete_id = None;
                            }
                            if ui.button("Cancel").clicked() {
                                local.confirm_delete_id = None;
                            }
                        });
                    }
                });
            ui.add_space(6.0);
        }

        ui.separator();
        ui.collapsing("Import / Export Persona Configuration JSON", |ui| {
            if !local.exported_json_preview.is_empty() {
                ui.label("Exported Persona Bundle (copyable):");
                ui.add(
                    egui::TextEdit::multiline(&mut local.exported_json_preview)
                        .desired_rows(6)
                        .desired_width(f32::INFINITY),
                );
            }
            ui.label("Paste Persona Bundle JSON to Import (validated & assigned fresh isolated UUID):");
            ui.add(
                egui::TextEdit::multiline(&mut local.import_json_buf)
                    .desired_rows(6)
                    .desired_width(f32::INFINITY),
            );
            if ui
                .add_enabled(
                    !local.import_json_buf.trim().is_empty(),
                    egui::Button::new("Validate & Import Persona"),
                )
                .clicked()
            {
                bridge.send(UiCommand::ImportPersonaJson(local.import_json_buf.clone()));
                local.import_json_buf.clear();
            }
        });
    });
}
