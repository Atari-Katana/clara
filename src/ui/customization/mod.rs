use crate::audio::DEFAULT_VOICE_PRESETS;
use crate::core::persona::Persona;
use crate::ui::bridge::{UiBridge, UiCommand, UiSharedState};
use bhava::archetype::{CosmicArchetype, IdentityLayer};
use bhava::presets::{get_preset, list_presets};
use bhava::regulation::RegulationStrategy;
use bhava::relationship::RelationshipType;
use bhava::traits::{TraitKind, TraitLevel};
use egui::{Color32, RichText};
use egui_plot::{Bar, BarChart, Plot};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CustomizationSection {
    Identity,
    Prompts,
    Personality,
    Emotional,
    Relationship,
    Memory,
    Voice,
}

pub struct CustomizationState {
    pub editing: Option<Persona>,
    pub loaded_version: u64,
    pub section: CustomizationSection,
    pub memory_query: String,
    pub kg_entity_query: String,
    pub selected_preset: String,
}

impl Default for CustomizationState {
    fn default() -> Self {
        Self {
            editing: None,
            loaded_version: 0,
            section: CustomizationSection::Identity,
            memory_query: String::new(),
            kg_entity_query: String::new(),
            selected_preset: "agnos".to_string(),
        }
    }
}

impl CustomizationState {
    pub fn load_persona(&mut self, p: &Persona) {
        self.editing = Some(p.clone());
        self.loaded_version = p.config_version;
    }
}

pub fn render(
    ui: &mut egui::Ui,
    bridge: &UiBridge,
    st: &UiSharedState,
    local: &mut CustomizationState,
    requested_persona_id: &mut Option<Uuid>,
) {
    if let Some(pid) = requested_persona_id.take()
        && let Some(p) = st.personas.iter().find(|x| x.id == pid) {
            local.load_persona(p);
        }
    if local.editing.is_none()
        && let Some(p) = st.active_persona.as_ref().or_else(|| st.personas.first()) {
            local.load_persona(p);
        }

    ui.horizontal(|ui| {
        ui.heading("Persona Customization");
        ui.separator();
        let current_name = local
            .editing
            .as_ref()
            .map(|p| p.display_name.clone())
            .unwrap_or_else(|| "Select Persona".to_string());
        egui::ComboBox::from_id_salt("cust_persona_select")
            .selected_text(current_name)
            .show_ui(ui, |ui| {
                for p in &st.personas {
                    let sel = local.editing.as_ref().is_some_and(|e| e.id == p.id);
                    if ui.selectable_label(sel, &p.display_name).clicked() {
                        local.load_persona(p);
                    }
                }
            });
        if let Some(p) = &local.editing {
            if ui.button("Save Changes").clicked() {
                bridge.send(UiCommand::SavePersona(p.clone()));
            }
            if ui.button("Reload Saved").clicked()
                && let Some(saved) = st.personas.iter().find(|x| x.id == p.id) {
                    local.load_persona(saved);
                }
        }
    });

    let Some(persona) = local.editing.as_mut() else {
        ui.label("Create a persona first in Persona Manager.");
        return;
    };

    ui.separator();
    ui.horizontal_wrapped(|ui| {
        for (sec, label) in [
            (CustomizationSection::Identity, "Identity"),
            (CustomizationSection::Prompts, "Prompts (3-Part)"),
            (CustomizationSection::Personality, "Personality (Bhava)"),
            (CustomizationSection::Emotional, "Emotional Config"),
            (CustomizationSection::Relationship, "Relationship"),
            (CustomizationSection::Memory, "Memory & Graphs"),
            (CustomizationSection::Voice, "Voice & STT"),
        ] {
            ui.selectable_value(&mut local.section, sec, label);
        }
    });
    ui.separator();

    egui::ScrollArea::vertical().id_salt("cust_scroll").show(ui, |ui| {
        match local.section {
            CustomizationSection::Identity => {
                ui.label("Immutable UUID:");
                ui.monospace(persona.id.to_string());
                ui.label("Display Name:");
                ui.text_edit_singleline(&mut persona.display_name);
                ui.label("Avatar Badge:");
                ui.text_edit_singleline(&mut persona.avatar);
                ui.label("Description:");
                ui.text_edit_multiline(&mut persona.description);
                ui.label("Background:");
                ui.add(
                    egui::TextEdit::multiline(&mut persona.background)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY),
                );
            }
            CustomizationSection::Prompts => {
                ui.label(RichText::new("Precedence: App Safety -> Restrictions -> System -> Persona -> Bhava Conditioning -> Palace -> Memoria").small().color(Color32::GRAY));
                ui.add_space(6.0);
                ui.label(RichText::new("A. System Prompt").strong());
                ui.add(
                    egui::TextEdit::multiline(&mut persona.system_prompt)
                        .desired_rows(5)
                        .desired_width(f32::INFINITY),
                );
                ui.label(RichText::new("B. Persona Prompt").strong());
                ui.add(
                    egui::TextEdit::multiline(&mut persona.persona_prompt)
                        .desired_rows(5)
                        .desired_width(f32::INFINITY),
                );
                ui.label(RichText::new("C. Restrictions Prompt").strong());
                ui.add(
                    egui::TextEdit::multiline(&mut persona.restrictions_prompt)
                        .desired_rows(4)
                        .desired_width(f32::INFINITY),
                );
            }
            CustomizationSection::Personality => {
                ui.horizontal(|ui| {
                    ui.label("Cosmic Archetype:");
                    for arch in [
                        CosmicArchetype::NoThingNess,
                        CosmicArchetype::TheOne,
                        CosmicArchetype::ThePlurality,
                    ] {
                        ui.selectable_value(
                            &mut persona.bhava_config.archetype,
                            arch,
                            format!("{arch}"),
                        );
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Apply Bhava Preset:");
                    egui::ComboBox::from_id_salt("bhava_preset_combo")
                        .selected_text(&local.selected_preset)
                        .show_ui(ui, |ui| {
                            for &id in list_presets() {
                                ui.selectable_value(&mut local.selected_preset, id.to_string(), id);
                            }
                        });
                    if ui.button("Load Preset Traits").clicked()
                        && let Some(preset) = get_preset(&local.selected_preset) {
                            persona.bhava_config.profile = preset.profile;
                            persona.bhava_config.identity = preset.identity;
                            persona.bhava_config.preset_id = Some(preset.id.to_string());
                        }
                });
                ui.separator();

                // 15 Bhava traits grouped
                for (idx, &kind) in TraitKind::ALL.iter().enumerate() {
                    let mut lvl = persona.bhava_config.profile.get_trait(kind);
                    ui.horizontal(|ui| {
                        ui.label(format!("{:?} ({:?}):", kind, kind.group()));
                        for candidate in [
                            TraitLevel::Lowest,
                            TraitLevel::Low,
                            TraitLevel::Balanced,
                            TraitLevel::High,
                            TraitLevel::Highest,
                        ] {
                            if ui.selectable_label(lvl == candidate, format!("{candidate:?}")).clicked() {
                                lvl = candidate;
                                persona.bhava_config.profile.set_trait(kind, lvl);
                            }
                        }
                    });
                    let _ = idx;
                }

                ui.separator();
                ui.label(RichText::new("Personality Trait Spectrum Visualization").strong());
                let bars: Vec<Bar> = TraitKind::ALL
                    .iter()
                    .enumerate()
                    .map(|(i, &k)| {
                        Bar::new(i as f64, persona.bhava_config.profile.get_trait(k).numeric() as f64)
                            .name(format!("{k:?}"))
                    })
                    .collect();
                let chart = BarChart::new("Traits (-2..+2)", bars);
                Plot::new("cust_traits_plot")
                    .height(180.0)
                    .include_y(-2.5)
                    .include_y(2.5)
                    .show(ui, |plot_ui| {
                        plot_ui.bar_chart(chart);
                    });

                ui.separator();
                ui.label(RichText::new("Bhava Identity Layers").strong());
                for layer in [
                    IdentityLayer::Soul,
                    IdentityLayer::Spirit,
                    IdentityLayer::Brain,
                    IdentityLayer::Body,
                    IdentityLayer::Heart,
                ] {
                    let mut val = persona
                        .bhava_config
                        .identity
                        .get(layer)
                        .unwrap_or("")
                        .to_string();
                    ui.label(format!("{layer:?}:"));
                    if ui.text_edit_singleline(&mut val).changed() {
                        if val.trim().is_empty() {
                            persona.bhava_config.identity.clear(layer);
                        } else {
                            persona.bhava_config.identity.set(layer, val);
                        }
                    }
                }
            }
            CustomizationSection::Emotional => {
                ui.label(RichText::new("Emotional Baseline MoodVector (-1.0..=1.0)").strong());
                ui.add(egui::Slider::new(&mut persona.emotional_config.baseline.joy, -1.0..=1.0).text("Joy (Pleasure)"));
                ui.add(egui::Slider::new(&mut persona.emotional_config.baseline.arousal, -1.0..=1.0).text("Arousal"));
                ui.add(egui::Slider::new(&mut persona.emotional_config.baseline.dominance, -1.0..=1.0).text("Dominance"));
                ui.add(egui::Slider::new(&mut persona.emotional_config.baseline.trust, -1.0..=1.0).text("Trust"));
                ui.add(egui::Slider::new(&mut persona.emotional_config.baseline.interest, -1.0..=1.0).text("Interest"));
                ui.add(egui::Slider::new(&mut persona.emotional_config.baseline.frustration, -1.0..=1.0).text("Frustration"));

                ui.separator();
                ui.add(egui::Slider::new(&mut persona.emotional_config.mood_sensitivity, 0.1..=3.0).text("Mood Sensitivity"));
                ui.add(egui::Slider::new(&mut persona.emotional_config.decay_half_life_secs, 10.0..=3600.0).text("Decay Half-Life (secs)"));
                ui.add(egui::Slider::new(&mut persona.emotional_config.regulation_effectiveness, 0.0..=1.0).text("Regulation Effectiveness"));
                ui.horizontal(|ui| {
                    ui.label("Regulation Strategy:");
                    let is_accept = matches!(persona.emotional_config.regulation_strategy, RegulationStrategy::Accept);
                    if ui.selectable_label(is_accept, "Accept").clicked() {
                        persona.emotional_config.regulation_strategy = RegulationStrategy::Accept;
                    }
                    let is_suppress = matches!(persona.emotional_config.regulation_strategy, RegulationStrategy::Suppress { .. });
                    if ui.selectable_label(is_suppress, "Suppress Arousal").clicked() {
                        persona.emotional_config.regulation_strategy = RegulationStrategy::Suppress {
                            target: bhava::mood::Emotion::Arousal,
                            strength: 0.5,
                        };
                    }
                    let is_reappraise = matches!(persona.emotional_config.regulation_strategy, RegulationStrategy::Reappraise { .. });
                    if ui.selectable_label(is_reappraise, "Reappraise Frustration").clicked() {
                        persona.emotional_config.regulation_strategy = RegulationStrategy::Reappraise {
                            target: bhava::mood::Emotion::Frustration,
                            reduction: 0.4,
                        };
                    }
                });
            }
            CustomizationSection::Relationship => {
                ui.label("Target ID:");
                ui.text_edit_singleline(&mut persona.relationship_config.target_id);
                ui.horizontal(|ui| {
                    ui.label("Relationship Type:");
                    for rt in [
                        RelationshipType::Neutral,
                        RelationshipType::Ally,
                        RelationshipType::Mentor,
                        RelationshipType::Student,
                        RelationshipType::Rival,
                    ] {
                        ui.selectable_value(&mut persona.relationship_config.initial_type, rt, format!("{rt}"));
                    }
                });
                ui.add(egui::Slider::new(&mut persona.relationship_config.baseline_affinity, -1.0..=1.0).text("Baseline Affinity"));
                ui.add(egui::Slider::new(&mut persona.relationship_config.baseline_trust, 0.0..=1.0).text("Baseline Trust"));
                ui.add(egui::Slider::new(&mut persona.relationship_config.decay_rate, 0.0..=0.2).text("Relationship Decay Rate"));
            }
            CustomizationSection::Memory => {
                ui.label(format!("Palace Namespace (Wing): {}", persona.palace_namespace));
                ui.label(format!("Memoria Namespace (X-User-Id): {}", persona.memoria_namespace));
                ui.add(egui::Slider::new(&mut persona.memory_policy.retrieval_limit, 1..=30).text("Retrieval Limit"));
                ui.add(egui::Slider::new(&mut persona.memory_policy.importance_threshold, 0.5..=5.0).text("Importance Threshold"));
                ui.add(egui::Slider::new(&mut persona.memory_policy.auto_snapshot_interval_turns, 0..=100).text("Auto-Snapshot Interval (turns, 0=off)"));
                ui.checkbox(&mut persona.memory_policy.allow_shared_user_context, "Allow explicit shared user-info namespace");

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Search Persona Palace:");
                    ui.text_edit_singleline(&mut local.memory_query);
                    if ui.button("Search").clicked() {
                        bridge.send(UiCommand::SearchPalace {
                            persona_id: persona.id,
                            query: local.memory_query.clone(),
                            room: None,
                        });
                    }
                    if ui.button("Load Diaries").clicked() {
                        bridge.send(UiCommand::LoadDiaries { persona_id: persona.id });
                    }
                });
                for h in &st.palace_hits {
                    ui.label(format!("[{} | {}] {} ({})", h.room, h.retrieval_mode, h.verbatim_content, h.drawer_id));
                }
                for d in &st.palace_diaries {
                    ui.label(format!("[Diary {}] {}", d.filed_at, d.content));
                }

                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Knowledge Graph Entity:");
                    ui.text_edit_singleline(&mut local.kg_entity_query);
                    if ui.button("Query KG").clicked() {
                        bridge.send(UiCommand::QueryKnowledgeGraph {
                            persona_id: persona.id,
                            entity: local.kg_entity_query.clone(),
                        });
                    }
                });
                for t in &st.palace_kg_triples {
                    ui.label(format!("{} --[{}]--> {} (conf={:.2})", t.subject, t.predicate, t.object, t.confidence));
                }
            }
            CustomizationSection::Voice => {
                ui.checkbox(&mut persona.voice_config.tts_enabled, "Enable Kokoro TTS for this persona");
                ui.horizontal(|ui| {
                    ui.label("Voice Preset:");
                    for preset in DEFAULT_VOICE_PRESETS {
                        if ui
                            .selectable_label(persona.voice_config.tts_preset == preset.name, preset.name)
                            .clicked()
                        {
                            persona.voice_config.tts_preset = preset.name.to_string();
                            persona.voice_config.tts_voice = preset.voice_id.to_string();
                            persona.voice_config.speech_rate = preset.rate;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Kokoro Voice ID:");
                    egui::ComboBox::from_id_salt("cust_voice_combo")
                        .selected_text(&persona.voice_config.tts_voice)
                        .show_ui(ui, |ui| {
                            for v in &st.kokoro_voices {
                                ui.selectable_value(&mut persona.voice_config.tts_voice, v.clone(), v);
                            }
                        });
                });
                ui.add(egui::Slider::new(&mut persona.voice_config.speech_rate, 0.5..=2.0).text("Speech Rate"));
                ui.add(egui::Slider::new(&mut persona.voice_config.volume, 0.0..=2.0).text("Volume"));
                if ui.button("Test Voice (Kokoro)").clicked() {
                    bridge.send(UiCommand::SpeakText {
                        text: format!("Hello, I am {}. My voice configuration is active.", persona.display_name),
                        voice: persona.voice_config.clone(),
                    });
                }
                ui.separator();
                ui.checkbox(&mut persona.voice_config.stt_enabled, "Enable Parakeet STT input");
                ui.horizontal(|ui| {
                    ui.label("STT Language:");
                    ui.text_edit_singleline(&mut persona.voice_config.stt_language);
                });
            }
        }
    });
}
