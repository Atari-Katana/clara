use crate::ui::bridge::{UiBridge, UiCommand, UiSharedState};
use egui::RichText;

#[derive(Default)]
pub struct MemoryViewState {
    pub query: String,
    pub room_filter: String,
    pub kg_entity: String,
    pub branch_name: String,
    pub from_snapshot: String,
}

pub fn render(
    ui: &mut egui::Ui,
    bridge: &UiBridge,
    st: &UiSharedState,
    local: &mut MemoryViewState,
) {
    ui.heading("Memory Management (Palace + Memoria)");
    let target_pid = st
        .inspector_persona_id
        .or_else(|| st.active_persona.as_ref().map(|p| p.id));
    let Some(pid) = target_pid else {
        ui.label("Select or activate a persona to browse its isolated Palace and Memoria namespaces.");
        return;
    };

    ui.separator();
    egui::ScrollArea::vertical().id_salt("mem_mgmt_scroll").show(ui, |ui| {
        ui.label(RichText::new("Palace-rs Verbatim Memory Search (Persona-Isolated)").strong());
        ui.horizontal(|ui| {
            ui.label("Query:");
            ui.text_edit_singleline(&mut local.query);
            ui.label("Room (optional):");
            ui.text_edit_singleline(&mut local.room_filter);
            if ui.button("Search Palace").clicked() {
                let room = if local.room_filter.trim().is_empty() {
                    None
                } else {
                    Some(local.room_filter.trim().to_string())
                };
                bridge.send(UiCommand::SearchPalace {
                    persona_id: pid,
                    query: local.query.clone(),
                    room,
                });
            }
            if ui.button("Load Diaries").clicked() {
                bridge.send(UiCommand::LoadDiaries { persona_id: pid });
            }
        });

        for hit in &st.palace_hits {
            egui::Frame::new()
                .fill(egui::Color32::from_rgb(38, 40, 48))
                .inner_margin(6.0)
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(format!(
                            "{} | room={} | sim={:.3} | mode={}",
                            hit.drawer_id, hit.room, hit.similarity, hit.retrieval_mode
                        ))
                        .small(),
                    );
                    ui.label(&hit.verbatim_content);
                });
            ui.add_space(4.0);
        }

        if !st.palace_diaries.is_empty() {
            ui.separator();
            ui.label(RichText::new("Session Diaries").strong());
            for d in &st.palace_diaries {
                ui.label(format!("[{}] {}", d.filed_at, d.content));
            }
        }

        ui.separator();
        ui.label(RichText::new("Temporal Knowledge Graph").strong());
        ui.horizontal(|ui| {
            ui.label("Entity:");
            ui.text_edit_singleline(&mut local.kg_entity);
            if ui.button("Query Triples").clicked() {
                bridge.send(UiCommand::QueryKnowledgeGraph {
                    persona_id: pid,
                    entity: local.kg_entity.clone(),
                });
            }
        });
        for t in &st.palace_kg_triples {
            ui.label(format!(
                "{} --[{}]--> {} (valid_from={:?}, conf={:.2})",
                t.subject, t.predicate, t.object, t.valid_from, t.confidence
            ));
        }

        ui.separator();
        ui.label(RichText::new("Memoria Branches, Governance & Outbox Sync").strong());
        ui.horizontal(|ui| {
            ui.label("Branch Name:");
            ui.text_edit_singleline(&mut local.branch_name);
            ui.label("From Snapshot:");
            ui.text_edit_singleline(&mut local.from_snapshot);
            if ui
                .add_enabled(!local.branch_name.trim().is_empty(), egui::Button::new("Create Branch"))
                .clicked()
            {
                let snap = if local.from_snapshot.trim().is_empty() {
                    None
                } else {
                    Some(local.from_snapshot.trim().to_string())
                };
                bridge.send(UiCommand::CreateMemoriaBranch {
                    persona_id: pid,
                    name: local.branch_name.trim().to_string(),
                    from_snapshot: snap,
                });
            }
            if ui
                .add_enabled(!local.branch_name.trim().is_empty(), egui::Button::new("Diff Branch"))
                .clicked()
            {
                bridge.send(UiCommand::DiffMemoriaBranch {
                    persona_id: pid,
                    name: local.branch_name.trim().to_string(),
                });
            }
            if ui
                .add_enabled(!local.branch_name.trim().is_empty(), egui::Button::new("Merge Branch"))
                .clicked()
            {
                bridge.send(UiCommand::MergeMemoriaBranch {
                    persona_id: pid,
                    name: local.branch_name.trim().to_string(),
                });
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Run Memoria Governance").clicked() {
                bridge.send(UiCommand::RunGovernance(pid));
            }
            if ui.button("Synchronize Outbox").clicked() {
                bridge.send(UiCommand::SyncOutbox(Some(pid)));
            }
        });
        if let Some(diff) = &st.last_branch_diff {
            ui.label(format!(
                "Branch Diff ({} -> {}): +{} / -{} / ~{}",
                diff.base, diff.target, diff.added_count, diff.removed_count, diff.modified_count
            ));
        }
    });
}
