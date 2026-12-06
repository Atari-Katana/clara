use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::paths::{atomic_write_bytes, validate_safe_relative_path};
use super::{ConfigError, DEFAULT_DRAFT_MODEL_REPO, DEFAULT_MODEL_REPO};

/// Top-level TOML file wrapper (`[soul]`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SoulConfigFile {
    pub soul: SoulConfig,
}

/// Authoritative runtime configuration for Clara's soul.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SoulConfig {
    pub enabled: bool,
    pub personality_file: String,
    #[serde(default)]
    pub library_dir: Option<String>,
    #[serde(default)]
    pub inline_persona: Option<InlinePersonaConfig>,
    #[serde(default)]
    pub inference: InferenceSettings,
    pub memory: MemorySettings,
    pub library: LibrarySettings,
    pub embeddings: EmbeddingSettings,
    pub compression: CompressionSettings,
    pub verification: VerificationSettings,
    pub beacons: BeaconSettings,
}

impl Default for SoulConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            personality_file: "personality.toml".to_string(),
            library_dir: None,
            inline_persona: None,
            inference: InferenceSettings::default(),
            memory: MemorySettings::default(),
            library: LibrarySettings::default(),
            embeddings: EmbeddingSettings::default(),
            compression: CompressionSettings::default(),
            verification: VerificationSettings::default(),
            beacons: BeaconSettings::default(),
        }
    }
}

/// Default local target LLM + EAGLE-3 draft model configuration.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InferenceSettings {
    pub model_repo: String,
    #[serde(default)]
    pub model_dir: Option<String>,
    pub draft_model_repo: String,
    #[serde(default)]
    pub draft_model_dir: Option<String>,
    pub rotorquant_mode: String,
    pub max_vram_gib: u32,
    pub max_draft_vram_mib: u32,
}

impl Default for InferenceSettings {
    fn default() -> Self {
        Self {
            model_repo: DEFAULT_MODEL_REPO.to_string(),
            model_dir: None,
            draft_model_repo: DEFAULT_DRAFT_MODEL_REPO.to_string(),
            draft_model_dir: None,
            rotorquant_mode: "rq3_iso".to_string(),
            max_vram_gib: 16,
            max_draft_vram_mib: 1024,
        }
    }
}

/// Optional inline persona overrides preserved during migration from existing settings.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct InlinePersonaConfig {
    pub name: Option<String>,
    pub biography: Option<String>,
    pub chat_prompt: Option<String>,
    pub cognitive_prompt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemorySettings {
    pub recent_turn_limit: usize,
    pub active_window_hours: u64,
    pub retrieval_candidates: usize,
    pub retrieval_results: usize,
}

impl Default for MemorySettings {
    fn default() -> Self {
        Self {
            recent_turn_limit: 24,
            active_window_hours: 72,
            retrieval_candidates: 32,
            retrieval_results: 8,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LibrarySettings {
    pub enabled: bool,
    pub watch: bool,
    pub reconcile_seconds: u64,
    pub max_file_mib: u64,
    pub max_extracted_mib: u64,
    pub workers: usize,
}

impl Default for LibrarySettings {
    fn default() -> Self {
        Self {
            enabled: true,
            watch: true,
            reconcile_seconds: 60,
            max_file_mib: 16,
            max_extracted_mib: 64,
            workers: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EmbeddingSettings {
    pub provider: String,
    pub model: String,
    pub device: String,
    pub intra_threads: usize,
    pub download_on_first_chat: bool,
}

impl Default for EmbeddingSettings {
    fn default() -> Self {
        Self {
            provider: "fastembed".to_string(),
            model: "bge-small-en-v1.5".to_string(),
            device: "cpu".to_string(),
            intra_threads: 2,
            download_on_first_chat: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompressionSettings {
    pub codec: String,
    pub retain_original_information: bool,
}

impl Default for CompressionSettings {
    fn default() -> Self {
        Self {
            codec: "lz4".to_string(),
            retain_original_information: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VerificationSettings {
    pub mode: String,
    pub max_claims: usize,
    pub max_model_calls: usize,
    pub max_repair_attempts: usize,
    pub deadline_seconds: u64,
}

impl Default for VerificationSettings {
    fn default() -> Self {
        Self {
            mode: "adaptive".to_string(),
            max_claims: 8,
            max_model_calls: 12,
            max_repair_attempts: 1,
            deadline_seconds: 45,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BeaconSettings {
    pub enabled: bool,
    pub max_selected: usize,
    pub max_total_tokens: usize,
    pub max_expansion_depth: usize,
}

impl Default for BeaconSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            max_selected: 4,
            max_total_tokens: 256,
            max_expansion_depth: 1,
        }
    }
}

impl SoulConfig {
    /// Parses `[soul]` configuration from TOML text and validates every bound.
    pub fn from_toml_str(toml_text: &str) -> Result<Self, ConfigError> {
        let parsed: SoulConfigFile =
            toml::from_str(toml_text).map_err(|e| ConfigError::Parse(e.to_string()))?;
        parsed.soul.validate()?;
        Ok(parsed.soul)
    }

    /// Loads `[soul]` configuration from `path`.
    pub fn load_from_path(path: &Path) -> Result<Self, ConfigError> {
        let content = fs::read_to_string(path)
            .map_err(|e| ConfigError::Io(format!("{}: {e}", path.display())))?;
        Self::from_toml_str(&content)
    }

    /// Atomically saves this configuration wrapped under `[soul]`.
    pub fn save_atomic(&self, path: &Path) -> Result<(), ConfigError> {
        self.validate()?;
        let wrapped = SoulConfigFile { soul: self.clone() };
        let toml_text =
            toml::to_string_pretty(&wrapped).map_err(|e| ConfigError::Parse(e.to_string()))?;
        atomic_write_bytes(path, toml_text.as_bytes())
    }

    /// Validates all limits so zero never silently means unlimited.
    pub fn validate(&self) -> Result<(), ConfigError> {
        validate_safe_relative_path(&self.personality_file)?;
        if self.inference.model_repo.trim().is_empty() {
            return Err(ConfigError::Validation(
                "inference.model_repo cannot be empty".into(),
            ));
        }
        if matches!(self.inference.model_dir.as_deref(), Some(s) if s.trim().is_empty()) {
            return Err(ConfigError::Validation(
                "inference.model_dir cannot be empty when set".into(),
            ));
        }
        if self.inference.draft_model_repo.trim().is_empty() {
            return Err(ConfigError::Validation(
                "inference.draft_model_repo cannot be empty".into(),
            ));
        }
        if matches!(self.inference.draft_model_dir.as_deref(), Some(s) if s.trim().is_empty()) {
            return Err(ConfigError::Validation(
                "inference.draft_model_dir cannot be empty when set".into(),
            ));
        }
        match self.inference.rotorquant_mode.as_str() {
            "rq3_planar" | "rq4_planar" | "rq3_iso" | "rq4_iso" => {}
            other => {
                return Err(ConfigError::Validation(format!(
                    "unsupported inference.rotorquant_mode '{other}'"
                )));
            }
        }
        if self.inference.max_vram_gib == 0 || self.inference.max_vram_gib > 256 {
            return Err(ConfigError::Validation(
                "inference.max_vram_gib must be in 1..=256".into(),
            ));
        }
        if self.inference.max_draft_vram_mib == 0 || self.inference.max_draft_vram_mib > 4096 {
            return Err(ConfigError::Validation(
                "inference.max_draft_vram_mib must be in 1..=4096".into(),
            ));
        }
        if self.memory.recent_turn_limit == 0 || self.memory.recent_turn_limit > 1024 {
            return Err(ConfigError::Validation(
                "memory.recent_turn_limit must be in 1..=1024".into(),
            ));
        }
        if self.memory.active_window_hours == 0 {
            return Err(ConfigError::Validation(
                "memory.active_window_hours must be > 0".into(),
            ));
        }
        if self.memory.retrieval_candidates == 0 || self.memory.retrieval_results == 0 {
            return Err(ConfigError::Validation(
                "retrieval_candidates and retrieval_results must be > 0".into(),
            ));
        }
        if self.memory.retrieval_results > self.memory.retrieval_candidates {
            return Err(ConfigError::Validation(
                "memory.retrieval_results cannot exceed retrieval_candidates".into(),
            ));
        }
        if self.library.reconcile_seconds == 0 {
            return Err(ConfigError::Validation(
                "library.reconcile_seconds must be > 0".into(),
            ));
        }
        if self.library.max_file_mib == 0 || self.library.max_file_mib > 512 {
            return Err(ConfigError::Validation(
                "library.max_file_mib must be in 1..=512".into(),
            ));
        }
        if self.library.max_extracted_mib < self.library.max_file_mib
            || self.library.max_extracted_mib > 2048
        {
            return Err(ConfigError::Validation(
                "library.max_extracted_mib must be >= max_file_mib and <= 2048".into(),
            ));
        }
        if self.library.workers == 0 || self.library.workers > 16 {
            return Err(ConfigError::Validation(
                "library.workers must be in 1..=16".into(),
            ));
        }
        if self.embeddings.device != "cpu" {
            return Err(ConfigError::Validation(
                "embeddings.device must be 'cpu' to keep conversation GPU memory isolated".into(),
            ));
        }
        if self.embeddings.intra_threads == 0 || self.embeddings.intra_threads > 32 {
            return Err(ConfigError::Validation(
                "embeddings.intra_threads must be in 1..=32".into(),
            ));
        }
        if self.embeddings.download_on_first_chat {
            return Err(ConfigError::Validation(
                "embeddings.download_on_first_chat must be false; provision artifacts explicitly"
                    .into(),
            ));
        }
        if self.compression.codec != "lz4" && self.compression.codec != "raw" {
            return Err(ConfigError::Validation(
                "compression.codec must be 'lz4' or 'raw'".into(),
            ));
        }
        if !self.compression.retain_original_information {
            return Err(ConfigError::Validation(
                "compression.retain_original_information must remain true".into(),
            ));
        }
        match self.verification.mode.as_str() {
            "adaptive" | "strict" | "basic" => {}
            other => {
                return Err(ConfigError::Validation(format!(
                    "unsupported verification.mode '{other}'"
                )));
            }
        }
        if self.verification.max_claims == 0 || self.verification.max_model_calls == 0 {
            return Err(ConfigError::Validation(
                "verification.max_claims and max_model_calls must be > 0".into(),
            ));
        }
        if self.verification.deadline_seconds == 0 {
            return Err(ConfigError::Validation(
                "verification.deadline_seconds must be > 0".into(),
            ));
        }
        if self.beacons.max_selected == 0 || self.beacons.max_total_tokens == 0 {
            return Err(ConfigError::Validation(
                "beacons.max_selected and max_total_tokens must be > 0".into(),
            ));
        }
        if self.beacons.max_expansion_depth > 4 {
            return Err(ConfigError::Validation(
                "beacons.max_expansion_depth must be <= 4".into(),
            ));
        }
        Ok(())
    }
}
