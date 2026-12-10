pub mod openai_compat;

use crate::configuration::LlmConfig;
use crate::core::prompts::LlmChatMessage;
use crate::core::state::SubsystemHealth;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::mpsc;

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("LLM backend unreachable: {0}")]
    Unreachable(String),
    #[error("LLM HTTP error ({status}): {body}")]
    HttpStatus { status: u16, body: String },
    #[error("LLM response parse error: {0}")]
    Parse(String),
    #[error("LLM configuration error: {0}")]
    Config(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmCompletionRequest {
    pub messages: Vec<LlmChatMessage>,
    pub model: String,
    pub temperature: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub max_tokens: usize,
    pub stream: bool,
}

impl LlmCompletionRequest {
    pub fn from_config(cfg: &LlmConfig, messages: Vec<LlmChatMessage>) -> Self {
        Self {
            messages,
            model: cfg.model.clone(),
            temperature: cfg.temperature,
            top_p: cfg.top_p,
            repetition_penalty: cfg.repetition_penalty,
            max_tokens: cfg.max_tokens,
            stream: cfg.streaming,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmCompletionResponse {
    pub content: String,
    pub model: String,
    pub finish_reason: Option<String>,
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn health_check(&self) -> SubsystemHealth;

    async fn complete(
        &self,
        request: LlmCompletionRequest,
    ) -> Result<LlmCompletionResponse, LlmError>;

    async fn stream_complete(
        &self,
        request: LlmCompletionRequest,
        chunk_tx: mpsc::Sender<String>,
    ) -> Result<LlmCompletionResponse, LlmError>;
}
