use crate::core::persona::Persona;
use crate::core::state::{MemoryActivityEntry, SubsystemHealth};
use crate::memory::memoria::{
    HistoricalEmotionalRecord, MemoriaBranchInfo, MemoriaDiffResult, MemoriaMemoryRecord,
    MemoriaSnapshotInfo,
};
use crate::memory::palace::{PalaceDiaryEntry, PalaceDrawerRecord, PalaceRetrievalHit};
use crate::persistence::{LocalExperienceRow, PendingSyncOp};
use crate::personality::bhava::CanonicalBhavaSnapshot;
use bhava::mood::{EmotionalState, MoodState};
use bhava::relationship::Relationship;
use bhava::traits::PersonalityProfile;
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryRange {
    CurrentSession,
    Last24Hours,
    Last7Days,
    Last30Days,
    AllAvailable,
}

impl HistoryRange {
    pub fn cutoff(&self, session_start: Option<DateTime<Utc>>) -> Option<DateTime<Utc>> {
        let now = Utc::now();
        match self {
            Self::CurrentSession => session_start.or_else(|| Some(now - Duration::hours(2))),
            Self::Last24Hours => Some(now - Duration::hours(24)),
            Self::Last7Days => Some(now - Duration::days(7)),
            Self::Last30Days => Some(now - Duration::days(30)),
            Self::AllAvailable => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::CurrentSession => "Current Session",
            Self::Last24Hours => "Last 24 Hours",
            Self::Last7Days => "Last 7 Days",
            Self::Last30Days => "Last 30 Days",
            Self::AllAvailable => "All Available History",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalProvenanceEntry {
    pub source_system: String,
    pub reference_id: String,
    pub mode: String,
    pub similarity: f64,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryPoint {
    pub timestamp: DateTime<Utc>,
    pub mood_label: String,
    pub joy: f32,
    pub arousal: f32,
    pub dominance: f32,
    pub trust: f32,
    pub interest: f32,
    pub frustration: f32,
    pub intensity: f32,
    pub trigger: String,
    pub source: String, // "Memoria" or "LocalAuditPendingSync"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperienceTimelineItem {
    pub experience_id: Uuid,
    pub title: String,
    pub occurred_at: DateTime<Utc>,
    pub category: String,
    pub description: String,
    pub emotional_relevance: f32,
    pub palace_ref: String,
    pub memoria_ref: Option<String>,
    pub provenance: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaMemoryContext {
    pub persona_id: Uuid,
    pub conversation_id: Uuid,
    pub session_id: String,
    pub personality_profile: PersonalityProfile,
    pub canonical_emotional_state: EmotionalState,
    pub mood_state: MoodState,
    pub emotional_intensity: f32,
    pub bhava_conditioning_prompt: String,
    pub emotional_trajectory: Vec<TrajectoryPoint>,
    pub relationship_state: Relationship,
    pub relationship_history: Vec<MemoriaMemoryRecord>,
    pub significant_experiences: Vec<ExperienceTimelineItem>,
    pub relevant_memories: Vec<PalaceRetrievalHit>,
    pub recent_diary_entries: Vec<PalaceDiaryEntry>,
    pub beliefs: Vec<String>,
    pub preferences: Vec<PalaceRetrievalHit>,
    pub retrieval_provenance: Vec<RetrievalProvenanceEntry>,
    pub memoria_available: bool,
    pub palace_available: bool,
    pub context_timestamp: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaHistoryReport {
    pub persona_id: Uuid,
    pub range: HistoryRange,
    pub memoria_reachable: bool,
    pub emotional_trajectory: Vec<TrajectoryPoint>,
    pub personality_development: Vec<MemoriaMemoryRecord>,
    pub relationship_history: Vec<MemoriaMemoryRecord>,
    pub significant_experiences: Vec<ExperienceTimelineItem>,
    pub snapshots: Vec<MemoriaSnapshotInfo>,
    pub branches: Vec<MemoriaBranchInfo>,
    pub missing_data_notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperienceDetailView {
    pub summary: LocalExperienceRow,
    pub palace_drawer: Option<PalaceDrawerRecord>,
    pub memoria_records: Vec<MemoriaMemoryRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaInspectorSnapshot {
    pub persona: Persona,
    pub bhava: CanonicalBhavaSnapshot,
    pub history: PersonaHistoryReport,
    pub activity_log: Vec<MemoryActivityEntry>,
    pub pending_sync_ops: Vec<PendingSyncOp>,
    pub bhava_health: SubsystemHealth,
    pub palace_health: SubsystemHealth,
    pub memoria_health: SubsystemHealth,
    pub refreshed_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotComparison {
    pub snapshot_name: String,
    pub diff: MemoriaDiffResult,
}

pub fn trajectory_point_from_memoria(rec: &MemoriaMemoryRecord) -> Option<TrajectoryPoint> {
    if let Some(raw_rec) = rec.extra_metadata.get("record")
        && let Ok(parsed) = serde_json::from_value::<HistoricalEmotionalRecord>(raw_rec.clone()) {
            let m = &parsed.resulting_state.mood;
            return Some(TrajectoryPoint {
                timestamp: parsed.timestamp,
                mood_label: parsed.mood_label.to_string(),
                joy: m.joy,
                arousal: m.arousal,
                dominance: m.dominance,
                trust: m.trust,
                interest: m.interest,
                frustration: m.frustration,
                intensity: parsed.intensity,
                trigger: parsed.triggering_event,
                source: "Memoria".to_string(),
            });
        }
    None
}
