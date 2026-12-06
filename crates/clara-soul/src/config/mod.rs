//! Validated runtime configuration and atomic user-editable personality files for Clara's soul.

mod paths;
mod persona;
mod settings;

pub use paths::{atomic_write_bytes, expand_home_path, resolve_library_dir};
pub use persona::{PersonaManager, PersonaSnapshot, PersonaStyle, PersonalityFile};
pub use settings::{
    BeaconSettings, CompressionSettings, EmbeddingSettings, InferenceSettings,
    InlinePersonaConfig, LibrarySettings, MemorySettings, SoulConfig, SoulConfigFile,
    VerificationSettings,
};

/// Default target LLM repository on Hugging Face (Apache-2.0, 7.49 GiB BF16 across 3 shards; fits <16 GB VRAM).
pub const DEFAULT_MODEL_REPO: &str = dreadnought::model::DEFAULT_MODEL_REPO;
/// Default EAGLE-3 draft model repository on Hugging Face (Apache-2.0, 416.7 MiB BF16; fits <1 GB VRAM).
pub const DEFAULT_DRAFT_MODEL_REPO: &str = dreadnought::model::DEFAULT_DRAFT_MODEL_REPO;

/// Errors returned while loading, validating, or saving Clara's soul configuration or personality.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    Io(String),
    Parse(String),
    Validation(String),
    PathSecurity(String),
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::Io(msg) => write!(f, "configuration I/O error: {msg}"),
            ConfigError::Parse(msg) => write!(f, "configuration parse error: {msg}"),
            ConfigError::Validation(msg) => write!(f, "configuration validation error: {msg}"),
            ConfigError::PathSecurity(msg) => write!(f, "configuration path security error: {msg}"),
        }
    }
}

impl std::error::Error for ConfigError {}

#[cfg(test)]
mod tests;
