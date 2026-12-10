use crate::configuration::LlmConfig;
use crate::core::state::{SubsystemHealth, SubsystemKind};
use crate::inference::providers::{
    LlmCompletionRequest, LlmCompletionResponse, LlmError, LlmProvider,
};
use async_trait::async_trait;
use futures::StreamExt;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use serde_json::{json, Value};
use std::time::Duration;
use tokio::sync::{mpsc, RwLock};

pub struct OpenAiCompatibleClient {
    config: RwLock<LlmConfig>,
    http: reqwest::Client,
}

impl OpenAiCompatibleClient {
    pub fn new(config: LlmConfig) -> Result<Self, LlmError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(config.request_timeout_secs.max(5)))
            .build()
            .map_err(|e| LlmError::Config(e.to_string()))?;
        Ok(Self {
            config: RwLock::new(config),
            http,
        })
    }

    pub async fn update_config(&self, config: LlmConfig) {
        let mut guard = self.config.write().await;
        *guard = config;
    }

    async fn build_headers(cfg: &LlmConfig) -> Result<HeaderMap, LlmError> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(env_var) = &cfg.api_key_env
            && let Ok(key) = std::env::var(env_var)
                && !key.trim().is_empty() {
                    let val = HeaderValue::from_str(&format!("Bearer {}", key.trim()))
                        .map_err(|e| LlmError::Config(e.to_string()))?;
                    headers.insert(AUTHORIZATION, val);
                }
        Ok(headers)
    }

    fn normalize_base(base: &str) -> String {
        base.trim_end_matches('/').to_string()
    }

    fn extract_delta_content(val: &Value) -> Option<String> {
        val.get("choices")?
            .get(0)?
            .get("delta")?
            .get("content")?
            .as_str()
            .map(str::to_string)
    }

    fn extract_finish_reason(val: &Value) -> Option<String> {
        val.get("choices")?
            .get(0)?
            .get("finish_reason")?
            .as_str()
            .map(str::to_string)
    }
}

#[async_trait]
impl LlmProvider for OpenAiCompatibleClient {
    async fn health_check(&self) -> SubsystemHealth {
        let cfg = self.config.read().await.clone();
        let url = format!("{}/models", Self::normalize_base(&cfg.base_url));
        let Ok(headers) = Self::build_headers(&cfg).await else {
            return SubsystemHealth::unavailable(SubsystemKind::Llm, "Invalid LLM header config");
        };
        match self.http.get(&url).headers(headers).send().await {
            Ok(resp) if resp.status().is_success() => {
                let text = resp.text().await.unwrap_or_default();
                let model_count = serde_json::from_str::<Value>(&text)
                    .ok()
                    .and_then(|v| v.get("data").and_then(|d| d.as_array()).map(|a| a.len()));
                let detail = match model_count {
                    Some(n) => format!(
                        "Connected to {} (model={}, {} model(s) listed)",
                        cfg.base_url, cfg.model, n
                    ),
                    None => format!("Connected to {} (model={})", cfg.base_url, cfg.model),
                };
                SubsystemHealth::healthy(SubsystemKind::Llm, detail)
            }
            Ok(resp) => SubsystemHealth::unavailable(
                SubsystemKind::Llm,
                format!("LLM endpoint {} returned HTTP {}", url, resp.status()),
            ),
            Err(e) => SubsystemHealth::unavailable(
                SubsystemKind::Llm,
                format!("LLM unreachable at {}: {e}", cfg.base_url),
            ),
        }
    }

    async fn complete(
        &self,
        request: LlmCompletionRequest,
    ) -> Result<LlmCompletionResponse, LlmError> {
        let cfg = self.config.read().await.clone();
        let url = format!("{}/chat/completions", Self::normalize_base(&cfg.base_url));
        let headers = Self::build_headers(&cfg).await?;
        let body = json!({
            "model": request.model,
            "messages": request.messages,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "repetition_penalty": request.repetition_penalty,
            "max_tokens": request.max_tokens,
            "stream": false,
        });

        let resp = self
            .http
            .post(&url)
            .headers(headers)
            .json(&body)
            .send()
            .await
            .map_err(|e| LlmError::Unreachable(e.to_string()))?;

        let status = resp.status();
        let raw = resp
            .text()
            .await
            .map_err(|e| LlmError::Unreachable(e.to_string()))?;
        if !status.is_success() {
            return Err(LlmError::HttpStatus {
                status: status.as_u16(),
                body: raw,
            });
        }
        let val: Value =
            serde_json::from_str(&raw).map_err(|e| LlmError::Parse(e.to_string()))?;
        let content = val
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|s| s.as_str())
            .ok_or_else(|| LlmError::Parse("missing choices[0].message.content".into()))?
            .to_string();
        let finish_reason = Self::extract_finish_reason(&val);
        Ok(LlmCompletionResponse {
            content,
            model: request.model,
            finish_reason,
        })
    }

    async fn stream_complete(
        &self,
        request: LlmCompletionRequest,
        chunk_tx: mpsc::Sender<String>,
    ) -> Result<LlmCompletionResponse, LlmError> {
        if !request.stream {
            let res = self.complete(request).await?;
            let _ = chunk_tx.send(res.content.clone()).await;
            return Ok(res);
        }

        let cfg = self.config.read().await.clone();
        let url = format!("{}/chat/completions", Self::normalize_base(&cfg.base_url));
        let headers = Self::build_headers(&cfg).await?;
        let body = json!({
            "model": request.model,
            "messages": request.messages,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "repetition_penalty": request.repetition_penalty,
            "max_tokens": request.max_tokens,
            "stream": true,
        });

        let resp = self
            .http
            .post(&url)
            .headers(headers)
            .json(&body)
            .send()
            .await
            .map_err(|e| LlmError::Unreachable(e.to_string()))?;

        let status = resp.status();
        if !status.is_success() {
            let err_body = resp.text().await.unwrap_or_default();
            return Err(LlmError::HttpStatus {
                status: status.as_u16(),
                body: err_body,
            });
        }

        let mut full_content = String::new();
        let mut finish_reason = None;
        let mut line_buf = String::new();
        let mut byte_stream = resp.bytes_stream();

        while let Some(chunk_res) = byte_stream.next().await {
            let bytes = chunk_res.map_err(|e| LlmError::Unreachable(e.to_string()))?;
            let text = String::from_utf8_lossy(&bytes);
            line_buf.push_str(&text);

            while let Some(newline_idx) = line_buf.find('\n') {
                let line = line_buf[..newline_idx].trim().to_string();
                line_buf.drain(..=newline_idx);

                if line.is_empty() || line.starts_with(':') {
                    continue;
                }
                if let Some(data) = line.strip_prefix("data:") {
                    let data = data.trim();
                    if data == "[DONE]" {
                        break;
                    }
                    if let Ok(val) = serde_json::from_str::<Value>(data) {
                        if let Some(delta) = Self::extract_delta_content(&val) {
                            full_content.push_str(&delta);
                            let _ = chunk_tx.send(delta).await;
                        }
                        if let Some(fr) = Self::extract_finish_reason(&val) {
                            finish_reason = Some(fr);
                        }
                    }
                } else if line.starts_with('{') {
                    // Graceful handling if an endpoint returns non-SSE JSON despite stream=true
                    if let Ok(val) = serde_json::from_str::<Value>(&line)
                        && let Some(msg) = val
                            .get("choices")
                            .and_then(|c| c.get(0))
                            .and_then(|c| c.get("message"))
                            .and_then(|m| m.get("content"))
                            .and_then(|s| s.as_str())
                        {
                            full_content.push_str(msg);
                            let _ = chunk_tx.send(msg.to_string()).await;
                        }
                }
            }
        }

        Ok(LlmCompletionResponse {
            content: full_content,
            model: request.model,
            finish_reason,
        })
    }
}
