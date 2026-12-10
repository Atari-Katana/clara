use crate::core::state::{StateIntegrityReport, SubsystemHealth, SubsystemKind};
use crate::memory::orchestrator::PersonaInspectorSnapshot;
use bhava::traits::TraitKind;
use chrono::Utc;

pub fn export_persona_state_report_json(
    snapshot: &PersonaInspectorSnapshot,
) -> Result<String, serde_json::Error> {
    serde_json::to_string_pretty(snapshot)
}

pub fn export_persona_state_report_markdown(snapshot: &PersonaInspectorSnapshot) -> String {
    let p = &snapshot.persona;
    let b = &snapshot.bhava;
    let m = &b.emotional_state.mood;
    let base = &b.emotional_state.baseline;

    let mut out = String::new();
    out.push_str(&format!("# Persona State Report: {}\n\n", p.display_name));
    out.push_str(&format!("- **UUID:** `{}`\n", p.id));
    out.push_str(&format!("- **Active:** {}\n", p.is_active));
    out.push_str(&format!("- **Config Version:** {}\n", p.config_version));
    out.push_str(&format!("- **Created:** {}\n", p.created_at.to_rfc3339()));
    out.push_str(&format!(
        "- **Last Activated:** {}\n",
        p.last_activated_at
            .map(|t| t.to_rfc3339())
            .unwrap_or_else(|| "Never".to_string())
    ));
    out.push_str(&format!(
        "- **Report Generated:** {}\n\n",
        snapshot.refreshed_at.to_rfc3339()
    ));

    out.push_str("## Enduring Personality [Source: Bhava Canonical]\n\n");
    out.push_str(&format!("- **Archetype:** {}\n", b.archetype));
    out.push_str("| Trait | Group | Baseline | Current |\n|---|---|---|---|\n");
    for &kind in TraitKind::ALL {
        let base_lvl = b.baseline_profile.get_trait(kind);
        let curr_lvl = b.current_profile.get_trait(kind);
        out.push_str(&format!(
            "| {:?} | {:?} | {:?} | {:?} |\n",
            kind,
            kind.group(),
            base_lvl,
            curr_lvl
        ));
    }

    out.push_str("\n## Current Emotional Condition [Source: Bhava Canonical]\n\n");
    out.push_str(&format!("- **Mood State:** {}\n", b.mood_state));
    out.push_str(&format!("- **Intensity:** {:.3}\n", b.intensity));
    out.push_str(&format!(
        "- **Deviation from Baseline:** {:.3}\n",
        b.deviation_from_baseline
    ));
    out.push_str(&format!("- **Action Tendency:** {}\n", b.action_tendency));
    out.push_str(&format!(
        "- **Current MoodVector:** Joy={:.2}, Arousal={:.2}, Dominance={:.2}, Trust={:.2}, Interest={:.2}, Frustration={:.2}\n",
        m.joy, m.arousal, m.dominance, m.trust, m.interest, m.frustration
    ));
    out.push_str(&format!(
        "- **Baseline MoodVector:** Joy={:.2}, Arousal={:.2}, Dominance={:.2}, Trust={:.2}, Interest={:.2}, Frustration={:.2}\n\n",
        base.joy, base.arousal, base.dominance, base.trust, base.interest, base.frustration
    ));

    out.push_str("## Relationship Development [Source: Bhava Live + Memoria History]\n\n");
    out.push_str(&format!("- **Type:** {}\n", b.relationship.rel_type));
    out.push_str(&format!("- **Affinity:** {:.3}\n", b.relationship.affinity));
    out.push_str(&format!("- **Trust:** {:.3}\n", b.relationship.trust));
    out.push_str(&format!(
        "- **Interactions:** {}\n",
        b.relationship.interaction_count
    ));
    out.push_str(&format!(
        "- **Memoria Relationship Records:** {}\n\n",
        snapshot.history.relationship_history.len()
    ));

    out.push_str("## Emotional Trajectory [Source: Memoria History / Local Audit]\n\n");
    out.push_str(&format!(
        "- **Range:** {} ({} points)\n",
        snapshot.history.range.label(),
        snapshot.history.emotional_trajectory.len()
    ));
    for pt in snapshot.history.emotional_trajectory.iter().rev().take(15) {
        out.push_str(&format!(
            "- `{}` [{}] mood={} intensity={:.2} — {}\n",
            pt.timestamp.to_rfc3339(),
            pt.source,
            pt.mood_label,
            pt.intensity,
            pt.trigger
        ));
    }

    out.push_str("\n## Significant Experiences\n\n");
    if snapshot.history.significant_experiences.is_empty() {
        out.push_str("No significant experiences recorded.\n");
    } else {
        for exp in &snapshot.history.significant_experiences {
            out.push_str(&format!(
                "- **{}** ({}) — {} [Palace: `{}` | Memoria: `{}`]\n",
                exp.title,
                exp.category,
                exp.description,
                exp.palace_ref,
                exp.memoria_ref.as_deref().unwrap_or("pending")
            ));
        }
    }

    out.push_str("\n## State Integrity\n\n");
    for h in [
        &snapshot.bhava_health,
        &snapshot.palace_health,
        &snapshot.memoria_health,
    ] {
        out.push_str(&format!(
            "- **{:?}**: {:?} — {} (pending_ops={})\n",
            h.subsystem, h.status, h.detail, h.pending_ops_count
        ));
    }

    out
}

pub fn build_integrity_report(
    persona_id: Option<uuid::Uuid>,
    bhava: SubsystemHealth,
    palace: SubsystemHealth,
    memoria: SubsystemHealth,
    llm: SubsystemHealth,
    stt: SubsystemHealth,
    tts: SubsystemHealth,
) -> StateIntegrityReport {
    StateIntegrityReport {
        persona_id,
        bhava,
        palace,
        memoria,
        llm,
        stt,
        tts,
        generated_at: Utc::now(),
    }
}

pub fn placeholder_unverified(kind: SubsystemKind, detail: &str) -> SubsystemHealth {
    SubsystemHealth::unverified(kind, detail)
}
