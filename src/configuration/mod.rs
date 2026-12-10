use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("configuration validation failed: {0}")]
    Validation(String),
    #[error("failed to read configuration file {path}: {source}")]
    IoRead {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to write configuration file {path}: {source}")]
    IoWrite {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse configuration TOML: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("failed to serialize configuration TOML: {0}")]
    Serialize(#[from] toml::ser::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AppConfig {
    pub data_dir: PathBuf,
    pub llm: LlmConfig,
    pub memoria: MemoriaConfig,
    pub palace: PalaceStorageConfig,
    pub audio: AudioConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LlmConfig {
    pub base_url: String,
    pub model: String,
    pub context_size: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub max_tokens: usize,
    pub streaming: bool,
    pub request_timeout_secs: u64,
    /// Name of the environment variable holding an optional API key (never hardcoded).
    pub api_key_env: Option<String>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11434/v1".to_string(),
            model: "hermes-3-llama-3.1-8b".to_string(),
            context_size: 8192,
            temperature: 0.7,
            top_p: 0.9,
            repetition_penalty: 1.05,
            max_tokens: 1024,
            streaming: true,
            request_timeout_secs: 60,
            api_key_env: Some("CLARA_LLM_API_KEY".to_string()),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemoriaDeploymentMode {
    SelfHosted,
    Remote,
    McpSubprocess,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoriaConfig {
    pub mode: MemoriaDeploymentMode,
    pub base_url: String,
    /// Name of the environment variable holding the Memoria Bearer token / API key.
    pub api_key_env: Option<String>,
    pub mcp_binary: String,
    pub mcp_args: Vec<String>,
    pub request_timeout_secs: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PalaceMode {
    Embedded,
    McpSubprocess,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PalaceStorageConfig {
    pub mode: PalaceMode,
    pub data_dir: PathBuf,
    pub mcp_binary: String,
    pub allow_shared_user_namespace: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioConfig {
    pub parakeet_model_dir: Option<PathBuf>,
    pub kokoro_model_path: Option<PathBuf>,
    pub kokoro_voices_path: Option<PathBuf>,
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub vad_energy_threshold: f32,
    pub vad_silence_timeout_ms: u64,
}

impl Default for AppConfig {
    fn default() -> Self {
        let base_dir = directories::ProjectDirs::from("ai", "clara", "Clara")
            .map(|d| d.data_local_dir().to_path_buf())
            .unwrap_or_else(|| PathBuf::from("./clara_data"));
        Self::with_data_dir(base_dir)
    }
}

impl AppConfig {
    pub fn with_data_dir(data_dir: PathBuf) -> Self {
        let palace_dir = data_dir.join("palace");
        Self {
            data_dir,
            llm: LlmConfig {
                base_url: "http://127.0.0.1:11434/v1".to_string(),
                model: "hermes-3-llama-3.1-8b".to_string(),
                context_size: 8192,
                temperature: 0.7,
                top_p: 0.9,
                repetition_penalty: 1.05,
                max_tokens: 1024,
                streaming: true,
                request_timeout_secs: 60,
                api_key_env: Some("CLARA_LLM_API_KEY".to_string()),
            },
            memoria: MemoriaConfig {
                mode: MemoriaDeploymentMode::SelfHosted,
                base_url: "http://127.0.0.1:8100".to_string(),
                api_key_env: Some("CLARA_MEMORIA_API_KEY".to_string()),
                mcp_binary: "memoria".to_string(),
                mcp_args: vec!["mcp".to_string()],
                request_timeout_secs: 10,
            },
            palace: PalaceStorageConfig {
                mode: PalaceMode::Embedded,
                data_dir: palace_dir,
                mcp_binary: "palace".to_string(),
                allow_shared_user_namespace: false,
            },
            audio: AudioConfig {
                parakeet_model_dir: None,
                kokoro_model_path: None,
                kokoro_voices_path: None,
                input_device: None,
                output_device: None,
                vad_energy_threshold: 0.015,
                vad_silence_timeout_ms: 900,
            },
        }
    }

    pub fn sqlite_db_path(&self) -> PathBuf {
        self.data_dir.join("clara_state.db")
    }

    pub fn config_file_path(&self) -> PathBuf {
        self.data_dir.join("config.toml")
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.data_dir.as_os_str().is_empty() {
            return Err(ConfigError::Validation("data_dir cannot be empty".into()));
        }
        validate_http_url(&self.llm.base_url, "llm.base_url")?;
        if self.llm.model.trim().is_empty() {
            return Err(ConfigError::Validation("llm.model cannot be empty".into()));
        }
        if self.llm.context_size < 256 {
            return Err(ConfigError::Validation(
                "llm.context_size must be >= 256".into(),
            ));
        }
        if !(0.0..=2.0).contains(&self.llm.temperature) || !self.llm.temperature.is_finite() {
            return Err(ConfigError::Validation(
                "llm.temperature must be in 0.0..=2.0".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.llm.top_p) || !self.llm.top_p.is_finite() {
            return Err(ConfigError::Validation(
                "llm.top_p must be in 0.0..=1.0".into(),
            ));
        }
        if !(0.5..=2.5).contains(&self.llm.repetition_penalty)
            || !self.llm.repetition_penalty.is_finite()
        {
            return Err(ConfigError::Validation(
                "llm.repetition_penalty must be in 0.5..=2.5".into(),
            ));
        }
        if self.llm.max_tokens == 0 || self.llm.request_timeout_secs == 0 {
            return Err(ConfigError::Validation(
                "llm.max_tokens and request_timeout_secs must be > 0".into(),
            ));
        }
        if self.memoria.mode != MemoriaDeploymentMode::McpSubprocess {
            validate_http_url(&self.memoria.base_url, "memoria.base_url")?;
        }
        if self.memoria.request_timeout_secs == 0 {
            return Err(ConfigError::Validation(
                "memoria.request_timeout_secs must be > 0".into(),
            ));
        }
        if self.palace.data_dir.as_os_str().is_empty() {
            return Err(ConfigError::Validation(
                "palace.data_dir cannot be empty".into(),
            ));
        }
        if !(0.0001..=0.9).contains(&self.audio.vad_energy_threshold)
            || !self.audio.vad_energy_threshold.is_finite()
        {
            return Err(ConfigError::Validation(
                "audio.vad_energy_threshold must be in 0.0001..=0.9".into(),
            ));
        }
        Ok(())
    }

    pub fn load_or_create(path: &Path) -> Result<Self, ConfigError> {
        if path.exists() {
            let content = std::fs::read_to_string(path).map_err(|source| ConfigError::IoRead {
                path: path.display().to_string(),
                source,
            })?;
            let cfg: AppConfig = toml::from_str(&content)?;
            cfg.validate()?;
            Ok(cfg)
        } else {
            let cfg = if let Some(parent) = path.parent() {
                AppConfig::with_data_dir(parent.to_path_buf())
            } else {
                AppConfig::default()
            };
            cfg.save(path)?;
            Ok(cfg)
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), ConfigError> {
        self.validate()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| ConfigError::IoWrite {
                path: parent.display().to_string(),
                source,
            })?;
        }
        let body = toml::to_string_pretty(self)?;
        std::fs::write(path, body).map_err(|source| ConfigError::IoWrite {
            path: path.display().to_string(),
            source,
        })
    }
}

fn validate_http_url(raw: &str, field: &str) -> Result<(), ConfigError> {
    let trimmed = raw.trim();
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) || trimmed.len() < 10 {
        return Err(ConfigError::Validation(format!(
            "{field} must be a valid http:// or https:// URL"
        )));
    }
    Ok(())
}
