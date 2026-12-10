use crate::core::state::{HealthStatus, SubsystemHealth};
use crate::diagnostics::{
    export_persona_state_report_json, export_persona_state_report_markdown,
};
use crate::memory::orchestrator::HistoryRange;
use crate::personality::bhava::EmotionalEventProposal;
use crate::ui::bridge::{UiBridge, UiCommand, UiSharedState};
use bhava::traits::TraitKind;
use egui::{Color32, RichText};
use egui_plot::{Bar, BarChart, Legend, Line, Plot, PlotPoints};

pub struct StateInspectorUiState {
    pub manual_event_desc: String,
    pub manual_classification: String,
    pub manual_desirability: f32,
    pub manual_praise: f32,
    pub snapshot_name: String,
    pub snapshot_desc: String,
    pub rollback_reason: String,
    pub exported_report: String,
}

impl Default for StateInspectorUiState {
    fn default() -> Self {
        Self {
            manual_event_desc: String::new(),
            manual_classification: "operator_appraisal".to_string(),
            manual_desirability: 0.3,
            manual_praise: 0.2,
            snapshot_name: String::new(),
            snapshot_desc: String::new(),
            rollback_reason: String::new(),
            exported_report: String::new(),
        }
    }
}

pub fn render(
    ui: &mut egui::Ui,
    bridge: &UiBridge,
    st: &UiSharedState,
    local: &mut StateInspectorUiState,
) {
    ui.horizontal_wrapped(|ui| {
        ui.heading("Persona State Inspector");
        ui.separator();

        let sel_name = st
            .inspector_persona_id
            .and_then(|id| st.personas.iter().find(|p| p.id == id))
            .map(|p| p.display_name.clone())
            .unwrap_or_else(|| "Select Persona".to_string());
        egui::ComboBox::from_id_salt("insp_persona_combo")
            .selected_text(sel_name)
            .show_ui(ui, |ui| {
                for p in &st.personas {
                    let selected = st.inspector_persona_id == Some(p.id);
                    if ui.selectable_label(selected, &p.display_name).clicked() {
                        bridge.send(UiCommand::RefreshInspector {
                            persona_id: p.id,
                            range: st.inspector_range,
                        });
                    }
                }
            });

        if let Some(pid) = st.inspector_persona_id {
            if ui.button("Refresh").clicked() {
                bridge.send(UiCommand::RefreshInspector {
                    persona_id: pid,
                    range: st.inspector_range,
                });
            }
            if ui.button("Sync Outbox Now").clicked() {
                bridge.send(UiCommand::SyncOutbox(Some(pid)));
            }
        }
    });

    let Some(snap) = &st.inspector else {
        ui.separator();
        ui.label("No persona state loaded yet. Select a persona or click Refresh.");
        return;
    };

    let pid = snap.persona.id;
    ui.separator();

    egui::ScrollArea::vertical().id_salt("inspector_scroll").show(ui, |ui| {
        // Section A: Identity
        ui.collapsing("A. Identity [Source: Persona Configuration]", |ui| {
            let p = &snap.persona;
            egui::Grid::new("insp_ident_grid").striped(true).show(ui, |ui| {
                ui.label("Name:"); ui.label(RichText::new(&p.display_name).strong()); ui.end_row();
                ui.label("UUID:"); ui.monospace(p.id.to_string()); ui.end_row();
                ui.label("Avatar:"); ui.label(&p.avatar); ui.end_row();
                ui.label("Description:"); ui.label(&p.description); ui.end_row();
                ui.label("Active Status:");
                if p.is_active {
                    ui.colored_label(Color32::from_rgb(100, 230, 160), "Active");
                } else {
                    ui.label("Inactive");
                }
                ui.end_row();
                ui.label("Created:"); ui.label(p.created_at.to_rfc3339()); ui.end_row();
                ui.label("Last Activation:");
                ui.label(p.last_activated_at.map(|t| t.to_rfc3339()).unwrap_or_else(|| "Never".into()));
                ui.end_row();
                ui.label("Config Version:"); ui.label(format!("v{}", p.config_version)); ui.end_row();
            });
        });

        ui.add_space(4.0);

        // Section B: Enduring Personality
        ui.collapsing("B. Enduring Personality [Source: Bhava Canonical + Memoria Development History]", |ui| {
            ui.label(RichText::new(format!("Archetype: {} (Enduring traits — distinct from temporary mood)", snap.bhava.archetype)).strong());
            egui::Grid::new("insp_traits_grid").striped(true).show(ui, |ui| {
                ui.label(RichText::new("Trait").strong());
                ui.label(RichText::new("Group").strong());
                ui.label(RichText::new("Original Baseline").strong());
                ui.label(RichText::new("Current Bhava").strong());
                ui.label(RichText::new("Shift").strong());
                ui.end_row();
                for &kind in TraitKind::ALL {
                    let base = snap.bhava.baseline_profile.get_trait(kind);
                    let curr = snap.bhava.current_profile.get_trait(kind);
                    let delta = curr.numeric() - base.numeric();
                    ui.label(format!("{kind:?}"));
                    ui.label(format!("{:?}", kind.group()));
                    ui.label(format!("{base:?} ({:+})", base.numeric()));
                    ui.label(format!("{curr:?} ({:+})", curr.numeric()));
                    if delta != 0 {
                        ui.colored_label(Color32::from_rgb(245, 205, 110), format!("{delta:+}"));
                    } else {
                        ui.label("0");
                    }
                    ui.end_row();
                }
            });
            ui.add_space(4.0);
            ui.label(format!(
                "Memoria recorded personality development events: {}",
                snap.history.personality_development.len()
            ));
            for rec in snap.history.personality_development.iter().take(5) {
                ui.label(RichText::new(format!("  - {}", rec.content)).small());
            }
        });

        ui.add_space(4.0);

        // Section C: Current Emotional Condition + Visualizations
        egui::CollapsingHeader::new("C. Current Emotional Condition [Bhava Canonical vs Memoria Trajectory]")
            .default_open(true)
            .show(ui, |ui| {
                let m = &snap.bhava.emotional_state.mood;
                let base = &snap.bhava.emotional_state.baseline;

                ui.colored_label(
                    Color32::from_rgb(130, 210, 255),
                    format!(
                        "[Source: Bhava Canonical] Mood: {} | Intensity: {:.3} | Deviation from baseline: {:.3} | Tendency: {} | Last Updated: {}",
                        snap.bhava.mood_state,
                        snap.bhava.intensity,
                        snap.bhava.deviation_from_baseline,
                        snap.bhava.action_tendency,
                        snap.bhava.emotional_state.last_updated.to_rfc3339()
                    ),
                );

                ui.horizontal(|ui| {
                    // 1 & 3: Current Emotional Vector vs Baseline BarChart
                    let curr_bars = vec![
                        Bar::new(0.0, m.joy as f64).name("Joy"),
                        Bar::new(1.0, m.arousal as f64).name("Arousal"),
                        Bar::new(2.0, m.dominance as f64).name("Dominance"),
                        Bar::new(3.0, m.trust as f64).name("Trust"),
                        Bar::new(4.0, m.interest as f64).name("Interest"),
                        Bar::new(5.0, m.frustration as f64).name("Frustration"),
                    ];
                    let base_bars = vec![
                        Bar::new(0.35, base.joy as f64).name("Base Joy"),
                        Bar::new(1.35, base.arousal as f64).name("Base Arousal"),
                        Bar::new(2.35, base.dominance as f64).name("Base Dominance"),
                        Bar::new(3.35, base.trust as f64).name("Base Trust"),
                        Bar::new(4.35, base.interest as f64).name("Base Interest"),
                        Bar::new(5.35, base.frustration as f64).name("Base Frustration"),
                    ];
                    let curr_chart = BarChart::new("Current Bhava", curr_bars).width(0.32);
                    let base_chart = BarChart::new("Baseline", base_bars).width(0.32);
                    Plot::new("insp_emo_vec_plot")
                        .height(210.0)
                        .width((ui.available_width() * 0.48).max(260.0))
                        .include_y(-1.1)
                        .include_y(1.1)
                        .legend(Legend::default())
                        .show(ui, |plot_ui| {
                            plot_ui.bar_chart(curr_chart);
                            plot_ui.bar_chart(base_chart);
                        });

                    // 2: Historical Emotional Trajectory Line Plot
                    ui.vertical(|ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.label("[Source: Memoria History] Range:");
                            for r in [
                                HistoryRange::CurrentSession,
                                HistoryRange::Last24Hours,
                                HistoryRange::Last7Days,
                                HistoryRange::Last30Days,
                                HistoryRange::AllAvailable,
                            ] {
                                if ui
                                    .selectable_label(st.inspector_range == r, r.label())
                                    .clicked()
                                {
                                    bridge.send(UiCommand::RefreshInspector {
                                        persona_id: pid,
                                        range: r,
                                    });
                                }
                            }
                        });

                        if snap.history.emotional_trajectory.is_empty() {
                            ui.label(
                                RichText::new("No historical emotional trajectory recorded in this range.")
                                    .italics()
                                    .color(Color32::GRAY),
                            );
                        } else {
                            let joy_pts: PlotPoints<'_> = snap
                                .history
                                .emotional_trajectory
                                .iter()
                                .enumerate()
                                .map(|(i, p)| [i as f64, p.joy as f64])
                                .collect();
                            let int_pts: PlotPoints<'_> = snap
                                .history
                                .emotional_trajectory
                                .iter()
                                .enumerate()
                                .map(|(i, p)| [i as f64, p.intensity as f64])
                                .collect();
                            let frust_pts: PlotPoints<'_> = snap
                                .history
                                .emotional_trajectory
                                .iter()
                                .enumerate()
                                .map(|(i, p)| [i as f64, p.frustration as f64])
                                .collect();
                            Plot::new("insp_emo_traj_plot")
                                .height(180.0)
                                .include_y(-1.1)
                                .include_y(1.6)
                                .legend(Legend::default())
                                .show(ui, |plot_ui| {
                                    plot_ui.line(Line::new("Joy", joy_pts));
                                    plot_ui.line(Line::new("Intensity", int_pts));
                                    plot_ui.line(Line::new("Frustration", frust_pts));
                                });
                        }
                    });
                });

                for note in &snap.history.missing_data_notes {
                    ui.colored_label(Color32::from_rgb(235, 185, 95), format!("Note: {note}"));
                }

                // 4. Recent Emotional Transitions Table
                ui.collapsing("Recent Emotional Transitions (Explicit Source Attribution)", |ui| {
                    for pt in snap.history.emotional_trajectory.iter().rev().take(12) {
                        ui.label(
                            RichText::new(format!(
                                "{} | [{}] mood={} int={:.2} joy={:.2} frust={:.2} | {}",
                                pt.timestamp.format("%Y-%m-%d %H:%M:%S"),
                                pt.source,
                                pt.mood_label,
                                pt.intensity,
                                pt.joy,
                                pt.frustration,
                                pt.trigger
                            ))
                            .small(),
                        );
                    }
                });

                // Validated Manual Emotional Appraisal (never overwrites raw state numbers)
                ui.collapsing("Submit Validated Emotional Appraisal (Processed via Bhava)", |ui| {
                    ui.label("Canonical state cannot be edited directly; proposals are appraised and calculated by Bhava.");
                    ui.horizontal(|ui| {
                        ui.label("Event Description:");
                        ui.text_edit_singleline(&mut local.manual_event_desc);
                    });
                    ui.horizontal(|ui| {
                        ui.add(egui::Slider::new(&mut local.manual_desirability, -1.0..=1.0).text("Desirability"));
                        ui.add(egui::Slider::new(&mut local.manual_praise, -1.0..=1.0).text("Praiseworthiness"));
                    });
                    if ui
                        .add_enabled(
                            !local.manual_event_desc.trim().is_empty(),
                            egui::Button::new("Appraise via Bhava"),
                        )
                        .clicked()
                    {
                        let proposal = EmotionalEventProposal {
                            description: local.manual_event_desc.trim().to_string(),
                            classification: local.manual_classification.clone(),
                            desirability: local.manual_desirability,
                            praiseworthiness: local.manual_praise,
                            likelihood: 1.0,
                            caused_by_user: true,
                            affinity_delta: local.manual_desirability * 0.05,
                            trust_delta: local.manual_praise * 0.03,
                            confidence: 0.9,
                            source: "inspector_validated_appraisal".to_string(),
                            keyword_nudges: Vec::new(),
                        };
                        local.manual_event_desc.clear();
                        bridge.send(UiCommand::SubmitEmotionalEvent {
                            persona_id: pid,
                            proposal,
                        });
                    }
                });
            });

        ui.add_space(4.0);

        // Section D: Relationship Development
        ui.collapsing("D. Relationship Development [Source: Bhava Live + Memoria History]", |ui| {
            let rel = &snap.bhava.relationship;
            ui.label(format!(
                "[Source: Bhava Live] Target: {} | Type: {} | Affinity: {:.3} (baseline {:.2}) | Trust: {:.3} (baseline {:.2}) | Interactions: {}",
                rel.target,
                rel.rel_type,
                rel.affinity,
                snap.persona.relationship_config.baseline_affinity,
                rel.trust,
                snap.persona.relationship_config.baseline_trust,
                rel.interaction_count
            ));
            ui.label(format!(
                "[Source: Memoria History] Milestones recorded: {}",
                snap.history.relationship_history.len()
            ));
            for rec in snap.history.relationship_history.iter().take(8) {
                ui.label(RichText::new(format!("  - {}", rec.content)).small());
            }
        });

        ui.add_space(4.0);

        // Section E: Significant Experiences
        ui.collapsing("E. Significant Experiences Chronological Timeline", |ui| {
            if snap.history.significant_experiences.is_empty() {
                ui.label("No significant experiences recorded yet.");
            } else {
                for exp in &snap.history.significant_experiences {
                    ui.horizontal(|ui| {
                        if ui.button("Open Original Record").clicked() {
                            bridge.send(UiCommand::InspectExperienceDetail {
                                persona_id: pid,
                                experience_id: exp.experience_id,
                            });
                        }
                        ui.label(format!(
                            "[{}] {} ({}) rel={:.2} | Palace={} | Memoria={}",
                            exp.occurred_at.format("%Y-%m-%d %H:%M"),
                            exp.title,
                            exp.category,
                            exp.emotional_relevance,
                            exp.palace_ref,
                            exp.memoria_ref.as_deref().unwrap_or("pending_sync")
                        ));
                    });
                }
            }
            if let Some(detail) = &st.experience_detail {
                ui.separator();
                egui::Frame::new()
                    .fill(Color32::from_rgb(35, 42, 56))
                    .inner_margin(8.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new(format!("Original Record: {}", detail.summary.title)).strong());
                        ui.label(format!("Description: {}", detail.summary.description));
                        ui.label(format!("Provenance: {}", detail.summary.provenance_json));
                        if let Some(drawer) = &detail.palace_drawer {
                            ui.label(RichText::new("Palace Verbatim Source:").strong());
                            ui.monospace(&drawer.content);
                        } else {
                            ui.label("Palace verbatim drawer not loaded or pending sync.");
                        }
                    });
            }
        });

        ui.add_space(4.0);

        // Section F: Memory Activity
        ui.collapsing("F. Memory Activity & Synchronization Log", |ui| {
            for act in snap.activity_log.iter().take(20) {
                ui.label(
                    RichText::new(format!(
                        "{} | [{}] {} -> {} ({}) | {}",
                        act.created_at.format("%H:%M:%S"),
                        act.subsystem,
                        act.action,
                        act.status,
                        act.source_ref,
                        act.detail
                    ))
                    .small(),
                );
            }
        });

        ui.add_space(4.0);

        // Section G: State Integrity & Version Control Actions
        egui::CollapsingHeader::new("G. State Integrity, Snapshots & Export")
            .default_open(true)
            .show(ui, |ui| {
                render_health_row(ui, "Bhava Authority", &snap.bhava_health);
                render_health_row(ui, "Palace Experience Store", &snap.palace_health);
                render_health_row(ui, "Memoria Versioned History", &snap.memoria_health);

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Snapshot Name:");
                    ui.text_edit_singleline(&mut local.snapshot_name);
                    ui.label("Description:");
                    ui.text_edit_singleline(&mut local.snapshot_desc);
                    if ui
                        .add_enabled(
                            !local.snapshot_name.trim().is_empty(),
                            egui::Button::new("Create Snapshot"),
                        )
                        .clicked()
                    {
                        bridge.send(UiCommand::CreateMemoriaSnapshot {
                            persona_id: pid,
                            name: local.snapshot_name.trim().to_string(),
                            description: local.snapshot_desc.trim().to_string(),
                        });
                    }
                    if ui
                        .add_enabled(
                            !local.snapshot_name.trim().is_empty(),
                            egui::Button::new("Compare vs HEAD"),
                        )
                        .clicked()
                    {
                        bridge.send(UiCommand::CompareMemoriaSnapshot {
                            persona_id: pid,
                            name: local.snapshot_name.trim().to_string(),
                        });
                    }
                });

                ui.horizontal(|ui| {
                    ui.label("Rollback Reason:");
                    ui.text_edit_singleline(&mut local.rollback_reason);
                    if ui
                        .add_enabled(
                            !local.snapshot_name.trim().is_empty()
                                && !local.rollback_reason.trim().is_empty(),
                            egui::Button::new("Validated Memoria Rollback"),
                        )
                        .clicked()
                    {
                        bridge.send(UiCommand::ValidatedRollback {
                            persona_id: pid,
                            snapshot_name: local.snapshot_name.trim().to_string(),
                            reason: local.rollback_reason.trim().to_string(),
                        });
                    }
                });

                if let Some(cmp) = &st.last_snapshot_diff {
                    ui.label(format!(
                        "Diff for '{}': +{} / -{} / ~{} memories",
                        cmp.snapshot_name,
                        cmp.diff.added_count,
                        cmp.diff.removed_count,
                        cmp.diff.modified_count
                    ));
                }

                ui.horizontal(|ui| {
                    if ui.button("Export Report (Markdown)").clicked() {
                        local.exported_report = export_persona_state_report_markdown(snap);
                    }
                    if ui.button("Export Report (JSON)").clicked() {
                        local.exported_report = export_persona_state_report_json(snap)
                            .unwrap_or_else(|e| format!("Export error: {e}"));
                    }
                });

                if !local.exported_report.is_empty() {
                    ui.add(
                        egui::TextEdit::multiline(&mut local.exported_report)
                            .desired_rows(8)
                            .desired_width(f32::INFINITY),
                    );
                }
            });
    });
}

pub fn render_health_row(ui: &mut egui::Ui, label: &str, h: &SubsystemHealth) {
    let color = match h.status {
        HealthStatus::Healthy => Color32::from_rgb(100, 225, 150),
        HealthStatus::Degraded => Color32::from_rgb(245, 195, 90),
        HealthStatus::Unavailable => Color32::from_rgb(245, 105, 105),
        HealthStatus::Unverified => Color32::GRAY,
    };
    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("{label}:")).strong());
        ui.colored_label(color, format!("{:?}", h.status));
        ui.label(&h.detail);
        if let Some(ns) = &h.active_namespace {
            ui.label(RichText::new(format!("[ns={ns}]")).small().color(Color32::GRAY));
        }
        if h.pending_ops_count > 0 {
            ui.colored_label(
                Color32::from_rgb(245, 195, 90),
                format!("(pending_ops={})", h.pending_ops_count),
            );
        }
    });
}
