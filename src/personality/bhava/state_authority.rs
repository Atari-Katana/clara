use crate::core::persona::Persona;
use crate::personality::bhava::event_interpreter::ValidatedEmotionalProposal;
use bhava::archetype::{CosmicArchetype, IdentityContent};
use bhava::growth::GrowthLedger;
use bhava::mood::{EmotionalState, MoodSnapshot, MoodState, MoodVector};
use bhava::relationship::{Relationship, RelationshipType};
use bhava::traits::{PersonalityProfile, TraitKind, TraitLevel};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum BhavaAuthorityError {
    #[error("bhava storage error: {0}")]
    Storage(String),
    #[error("persona bhava state not initialized for {0}")]
    NotInitialized(Uuid),
    #[error("historical rollback validation failed: {0}")]
    InvalidRollback(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalBhavaSnapshot {
    pub persona_id: Uuid,
    pub baseline_profile: PersonalityProfile,
    pub current_profile: PersonalityProfile,
    pub archetype: CosmicArchetype,
    pub identity: IdentityContent,
    pub emotional_state: EmotionalState,
    pub mood_state: MoodState,
    pub intensity: f32,
    pub deviation_from_baseline: f32,
    pub action_tendency: String,
    pub relationship: Relationship,
    pub growth_ledger: GrowthLedger,
    pub recent_snapshots: Vec<MoodSnapshot>,
    pub bhava_version: String,
    pub captured_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraitShiftEvent {
    pub trait_kind: TraitKind,
    pub previous_level: TraitLevel,
    pub new_level: TraitLevel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionalTransitionOutput {
    pub previous_state_ref: String,
    pub resulting_state: EmotionalState,
    pub mood_label: MoodState,
    pub intensity: f32,
    pub expressed_mood: MoodVector,
    pub suppression_gap: f32,
    pub resulting_relationship: Relationship,
    pub trait_shifts: Vec<TraitShiftEvent>,
    pub bhava_version: String,
}

pub trait BhavaAuthority: Send + Sync {
    fn initialize_persona(&self, persona: &Persona) -> Result<CanonicalBhavaSnapshot, BhavaAuthorityError>;

    fn load_or_restore_persona(
        &self,
        persona: &Persona,
    ) -> Result<CanonicalBhavaSnapshot, BhavaAuthorityError>;

    fn apply_time_decay(&self, persona: &Persona) -> Result<CanonicalBhavaSnapshot, BhavaAuthorityError>;

    fn process_validated_proposal(
        &self,
        persona: &Persona,
        proposal: &ValidatedEmotionalProposal,
    ) -> Result<EmotionalTransitionOutput, BhavaAuthorityError>;

    fn update_relationship(
        &self,
        persona: &Persona,
        affinity_delta: f32,
        trust_delta: f32,
        rel_type: Option<RelationshipType>,
    ) -> Result<Relationship, BhavaAuthorityError>;

    fn update_personality_profile(
        &self,
        persona: &Persona,
        new_profile: PersonalityProfile,
        archetype: CosmicArchetype,
        identity: IdentityContent,
    ) -> Result<Vec<TraitShiftEvent>, BhavaAuthorityError>;

    fn apply_validated_historical_rollback(
        &self,
        persona: &Persona,
        restored_state: EmotionalState,
        restored_profile: Option<PersonalityProfile>,
        reason: &str,
    ) -> Result<CanonicalBhavaSnapshot, BhavaAuthorityError>;

    fn generate_conditioning_prompt(
        &self,
        persona: &Persona,
    ) -> Result<String, BhavaAuthorityError>;

    fn canonical_snapshot(
        &self,
        persona: &Persona,
    ) -> Result<CanonicalBhavaSnapshot, BhavaAuthorityError>;

    fn flush_persistence(&self, persona_id: Uuid) -> Result<(), BhavaAuthorityError>;
}
