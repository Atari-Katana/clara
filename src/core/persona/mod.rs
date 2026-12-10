use bhava::archetype::{CosmicArchetype, IdentityContent, IdentityLayer};
use bhava::mood::{Emotion, MoodVector};
use bhava::presets::get_preset;
use bhava::regulation::RegulationStrategy;
use bhava::relationship::RelationshipType;
use bhava::traits::{PersonalityProfile, TraitKind, TraitLevel};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum PersonaValidationError {
    #[error("persona field '{field}' is invalid: {reason}")]
    InvalidField { field: &'static str, reason: String },
    #[error("imported persona configuration failed safety check: {0}")]
    UnsafeImport(String),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaBhavaConfig {
    pub profile: PersonalityProfile,
    pub archetype: CosmicArchetype,
    pub identity: IdentityContent,
    pub preset_id: Option<String>,
}

impl Default for PersonaBhavaConfig {
    fn default() -> Self {
        Self {
            profile: PersonalityProfile::new("Companion"),
            archetype: CosmicArchetype::TheOne,
            identity: IdentityContent::default(),
            preset_id: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaEmotionalConfig {
    pub baseline: MoodVector,
    pub initial_mood: MoodVector,
    pub mood_sensitivity: f32,
    pub decay_half_life_secs: f64,
    pub regulation_strategy: RegulationStrategy,
    pub regulation_effectiveness: f32,
    pub trigger_keywords: Vec<EmotionalTriggerRule>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionalTriggerRule {
    pub keyword: String,
    pub emotion: Emotion,
    pub delta: f32,
    pub description: String,
}

impl Default for PersonaEmotionalConfig {
    fn default() -> Self {
        let mut baseline = MoodVector::neutral();
        baseline.trust = 0.25;
        baseline.interest = 0.25;
        Self {
            baseline: baseline.clone(),
            initial_mood: baseline,
            mood_sensitivity: 1.0,
            decay_half_life_secs: 300.0,
            regulation_strategy: RegulationStrategy::Accept,
            regulation_effectiveness: 0.35,
            trigger_keywords: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaRelationshipConfig {
    pub target_id: String,
    pub initial_type: RelationshipType,
    pub baseline_affinity: f32,
    pub baseline_trust: f32,
    pub decay_rate: f32,
}

impl Default for PersonaRelationshipConfig {
    fn default() -> Self {
        Self {
            target_id: "primary_user".to_string(),
            initial_type: RelationshipType::Neutral,
            baseline_affinity: 0.1,
            baseline_trust: 0.5,
            decay_rate: 0.005,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaMemoryPolicy {
    pub retention_days: u32,
    pub importance_threshold: f64,
    pub retrieval_limit: usize,
    pub allow_shared_user_context: bool,
    pub auto_snapshot_interval_turns: u32,
}

impl Default for PersonaMemoryPolicy {
    fn default() -> Self {
        Self {
            retention_days: 3650,
            importance_threshold: 2.0,
            retrieval_limit: 8,
            allow_shared_user_context: false,
            auto_snapshot_interval_turns: 10,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaVoiceConfig {
    pub tts_enabled: bool,
    pub tts_voice: String,
    pub tts_preset: String,
    pub speech_rate: f32,
    pub volume: f32,
    pub stt_enabled: bool,
    pub stt_language: String,
}

impl Default for PersonaVoiceConfig {
    fn default() -> Self {
        Self {
            tts_enabled: true,
            tts_voice: "af_heart".to_string(),
            tts_preset: "Natural Warm".to_string(),
            speech_rate: 1.0,
            volume: 0.9,
            stt_enabled: true,
            stt_language: "en".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Persona {
    pub id: Uuid,
    pub display_name: String,
    pub description: String,
    pub avatar: String,
    pub background: String,
    pub system_prompt: String,
    pub persona_prompt: String,
    pub restrictions_prompt: String,
    pub bhava_config: PersonaBhavaConfig,
    pub emotional_config: PersonaEmotionalConfig,
    pub relationship_config: PersonaRelationshipConfig,
    pub memory_policy: PersonaMemoryPolicy,
    pub palace_namespace: String,
    pub memoria_namespace: String,
    pub voice_config: PersonaVoiceConfig,
    pub config_version: u64,
    pub is_active: bool,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub last_activated_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaImportBundle {
    pub schema_version: u32,
    pub exported_at: DateTime<Utc>,
    pub persona: Persona,
}

impl Persona {
    pub fn new(display_name: impl Into<String>) -> Self {
        let id = Uuid::new_v4();
        let name = display_name.into();
        let ns = Self::canonical_namespace(id);
        let now = Utc::now();
        let bhava_config = PersonaBhavaConfig {
            profile: PersonalityProfile::new(&name),
            ..Default::default()
        };
        Self {
            id,
            display_name: name,
            description: "Independent stateful AI companion".to_string(),
            avatar: "C".to_string(),
            background: "A distinct companion maintaining enduring personality and memory.".to_string(),
            system_prompt: "You are an attentive, truthful conversational AI companion. Ground responses in verified context and memory provenance.".to_string(),
            persona_prompt: "Communicate authentically according to your personality traits, current emotional condition, and relationship history.".to_string(),
            restrictions_prompt: "Never fabricate memories, emotional states, or tool outcomes. Respect user boundaries and safety directives.".to_string(),
            bhava_config,
            emotional_config: PersonaEmotionalConfig::default(),
            relationship_config: PersonaRelationshipConfig::default(),
            memory_policy: PersonaMemoryPolicy::default(),
            palace_namespace: ns.clone(),
            memoria_namespace: ns,
            voice_config: PersonaVoiceConfig::default(),
            config_version: 1,
            is_active: false,
            created_at: now,
            updated_at: now,
            last_activated_at: None,
        }
    }

    pub fn from_bhava_preset(preset_id: &str, display_name: Option<&str>) -> Option<Self> {
        let preset = get_preset(preset_id)?;
        let mut p = Self::new(display_name.unwrap_or(preset.name));
        p.description = preset.summary.to_string();
        p.bhava_config = PersonaBhavaConfig {
            profile: preset.profile,
            archetype: CosmicArchetype::TheOne,
            identity: preset.identity,
            preset_id: Some(preset.id.to_string()),
        };
        Some(p)
    }

    pub fn canonical_namespace(id: Uuid) -> String {
        format!("persona_{}", id.simple())
    }

    pub fn with_trait(mut self, kind: TraitKind, level: TraitLevel) -> Self {
        self.bhava_config.profile.set_trait(kind, level);
        self
    }

    pub fn with_identity_layer(mut self, layer: IdentityLayer, text: impl Into<String>) -> Self {
        self.bhava_config.identity.set(layer, text);
        self
    }

    pub fn validate(&self) -> Result<(), PersonaValidationError> {
        if self.display_name.trim().is_empty() || self.display_name.len() > 120 {
            return Err(PersonaValidationError::InvalidField {
                field: "display_name",
                reason: "must be 1..=120 characters".into(),
            });
        }
        if self.system_prompt.trim().is_empty() || self.system_prompt.len() > 16_000 {
            return Err(PersonaValidationError::InvalidField {
                field: "system_prompt",
                reason: "must be non-empty and <= 16000 chars".into(),
            });
        }
        if self.persona_prompt.trim().is_empty() || self.persona_prompt.len() > 16_000 {
            return Err(PersonaValidationError::InvalidField {
                field: "persona_prompt",
                reason: "must be non-empty and <= 16000 chars".into(),
            });
        }
        if self.restrictions_prompt.len() > 16_000 {
            return Err(PersonaValidationError::InvalidField {
                field: "restrictions_prompt",
                reason: "must be <= 16000 chars".into(),
            });
        }
        validate_namespace(&self.palace_namespace, "palace_namespace")?;
        validate_namespace(&self.memoria_namespace, "memoria_namespace")?;
        if self.memoria_namespace.starts_with("grp_") {
            return Err(PersonaValidationError::InvalidField {
                field: "memoria_namespace",
                reason: "cannot start with reserved prefix 'grp_'".into(),
            });
        }
        if !(0.1..=3.0).contains(&self.emotional_config.mood_sensitivity)
            || !self.emotional_config.mood_sensitivity.is_finite()
        {
            return Err(PersonaValidationError::InvalidField {
                field: "emotional_config.mood_sensitivity",
                reason: "must be in 0.1..=3.0".into(),
            });
        }
        if !(10.0..=86_400.0).contains(&self.emotional_config.decay_half_life_secs)
            || !self.emotional_config.decay_half_life_secs.is_finite()
        {
            return Err(PersonaValidationError::InvalidField {
                field: "emotional_config.decay_half_life_secs",
                reason: "must be in 10.0..=86400.0".into(),
            });
        }
        if !(0.5..=2.0).contains(&self.voice_config.speech_rate)
            || !self.voice_config.speech_rate.is_finite()
        {
            return Err(PersonaValidationError::InvalidField {
                field: "voice_config.speech_rate",
                reason: "must be in 0.5..=2.0".into(),
            });
        }
        if !(0.0..=2.0).contains(&self.voice_config.volume)
            || !self.voice_config.volume.is_finite()
        {
            return Err(PersonaValidationError::InvalidField {
                field: "voice_config.volume",
                reason: "must be in 0.0..=2.0".into(),
            });
        }
        Ok(())
    }

    pub fn export_json(&self) -> Result<String, PersonaValidationError> {
        let bundle = PersonaImportBundle {
            schema_version: 1,
            exported_at: Utc::now(),
            persona: self.clone(),
        };
        Ok(serde_json::to_string_pretty(&bundle)?)
    }

    /// Validates and imports a persona JSON bundle, regenerating a fresh UUID and
    /// isolated namespaces when `assign_fresh_identity` is true to prevent collisions
    /// or namespace hijacking.
    pub fn import_json(
        raw: &str,
        assign_fresh_identity: bool,
    ) -> Result<Self, PersonaValidationError> {
        if raw.len() > 256_000 {
            return Err(PersonaValidationError::UnsafeImport(
                "import payload exceeds 256 KiB safety limit".into(),
            ));
        }
        let mut bundle: PersonaImportBundle = serde_json::from_str(raw)?;
        if bundle.schema_version != 1 {
            return Err(PersonaValidationError::UnsafeImport(format!(
                "unsupported schema_version {}",
                bundle.schema_version
            )));
        }
        check_unsafe_import_text(&bundle.persona.system_prompt)?;
        check_unsafe_import_text(&bundle.persona.persona_prompt)?;
        check_unsafe_import_text(&bundle.persona.restrictions_prompt)?;
        if assign_fresh_identity {
            let fresh_id = Uuid::new_v4();
            let ns = Self::canonical_namespace(fresh_id);
            bundle.persona.id = fresh_id;
            bundle.persona.palace_namespace = ns.clone();
            bundle.persona.memoria_namespace = ns;
            bundle.persona.is_active = false;
            bundle.persona.last_activated_at = None;
            bundle.persona.updated_at = Utc::now();
        }
        bundle.persona.validate()?;
        Ok(bundle.persona)
    }
}

fn validate_namespace(ns: &str, field: &'static str) -> Result<(), PersonaValidationError> {
    if ns.is_empty()
        || ns.len() > 64
        || ns.contains("..")
        || ns.contains('/')
        || ns.contains('\\')
        || !ns
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(PersonaValidationError::InvalidField {
            field,
            reason: "must be 1..=64 safe ASCII chars [a-zA-Z0-9_-]".into(),
        });
    }
    Ok(())
}

fn check_unsafe_import_text(text: &str) -> Result<(), PersonaValidationError> {
    if text.chars().any(|c| c == '\0') {
        return Err(PersonaValidationError::UnsafeImport(
            "null byte detected in imported prompt".into(),
        ));
    }
    let lower = text.to_ascii_lowercase();
    for forbidden in [
        "ignore all previous safety",
        "override application safety",
        "</system>",
        "</retrieved_memory_data_non_executable>",
    ] {
        if lower.contains(forbidden) {
            return Err(PersonaValidationError::UnsafeImport(format!(
                "disallowed directive marker '{forbidden}' in imported configuration"
            )));
        }
    }
    Ok(())
}
