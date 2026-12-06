use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::runtime::{Builder as RuntimeBuilder, Handle, Runtime, RuntimeFlavor};

use super::AdapterError;

/// Configuration for [`OpenAiCompatibleSseBackend`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OpenAiCompatibleConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub context_window: usize,
    pub connect_timeout_ms: u64,
    pub request_timeout_ms: u64,
    /// Optional retry limit for pre-response transport failures.
    /// Side-effecting tool calls and active streams always enforce zero automatic retries.
    pub max_retries: usize,
}

impl Default for OpenAiCompatibleConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8080/v1".to_string(),
            model: crate::config::DEFAULT_MODEL_REPO.to_string(),
            api_key: None,
            context_window: 8192,
            connect_timeout_ms: 10_000,
            request_timeout_ms: 120_000,
            max_retries: 0,
        }
    }
}

impl OpenAiCompatibleConfig {
    /// Resolves the target chat completions endpoint URL for OpenAI, llama.cpp, or Ollama.
    pub fn endpoint_url(&self) -> String {
        let trimmed = self.base_url.trim().trim_end_matches('/');
        if trimmed.ends_with("/chat/completions") || trimmed.ends_with("/api/chat") {
            trimmed.to_string()
        } else if trimmed.ends_with("/v1") {
            format!("{trimmed}/chat/completions")
        } else {
            format!("{trimmed}/v1/chat/completions")
        }
    }
}

/// Live HTTP SSE / Ollama NDJSON streaming backend for OpenAI, llama.cpp, and Ollama servers.
pub struct OpenAiCompatibleSseBackend {
    pub(super) config: OpenAiCompatibleConfig,
    pub(super) client: Client,
    pub(super) runtime: Option<Runtime>,
    pub(super) requests_sent: AtomicU64,
}

impl Drop for OpenAiCompatibleSseBackend {
    fn drop(&mut self) {
        if let Some(rt) = self.runtime.take() {
            if Handle::try_current().is_ok() {
                rt.shutdown_background();
            }
        }
    }
}

impl OpenAiCompatibleSseBackend {
    pub fn new(config: OpenAiCompatibleConfig) -> Result<Self, AdapterError> {
        if config.base_url.trim().is_empty() {
            return Err(AdapterError::InvalidInput(
                "OpenAiCompatibleConfig.base_url cannot be empty".into(),
            ));
        }
        if config.model.trim().is_empty() {
            return Err(AdapterError::InvalidInput(
                "OpenAiCompatibleConfig.model cannot be empty".into(),
            ));
        }
        if config.context_window == 0 {
            return Err(AdapterError::InvalidInput(
                "OpenAiCompatibleConfig.context_window must be > 0".into(),
            ));
        }

        let mut builder = Client::builder()
            .connect_timeout(Duration::from_millis(config.connect_timeout_ms.max(100)));
        if config.request_timeout_ms > 0 {
            builder = builder.timeout(Duration::from_millis(config.request_timeout_ms));
        }
        let client = builder.build().map_err(|e| {
            AdapterError::BackendFailure(format!("failed to construct HTTP client: {e}"))
        })?;

        let runtime = RuntimeBuilder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .map_err(|e| {
                AdapterError::BackendFailure(format!("failed to construct Tokio runtime: {e}"))
            })?;

        Ok(Self {
            config,
            client,
            runtime: Some(runtime),
            requests_sent: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> &OpenAiCompatibleConfig {
        &self.config
    }

    pub fn requests_sent(&self) -> u64 {
        self.requests_sent.load(Ordering::SeqCst)
    }

    fn runtime_ref(&self) -> Result<&Runtime, AdapterError> {
        self.runtime
            .as_ref()
            .ok_or_else(|| AdapterError::BackendFailure("Tokio runtime unavailable".into()))
    }

    pub(super) fn run_blocking<F, T>(&self, fut: F) -> Result<T, AdapterError>
    where
        F: Future<Output = Result<T, AdapterError>> + Send,
        T: Send,
    {
        let dispatch = tracing::dispatcher::get_default(|d| d.clone());
        match Handle::try_current() {
            Ok(handle) => match handle.runtime_flavor() {
                RuntimeFlavor::MultiThread => tokio::task::block_in_place(|| handle.block_on(fut)),
                RuntimeFlavor::CurrentThread => {
                    let rt = self.runtime_ref()?;
                    std::thread::scope(|s| {
                        s.spawn(|| tracing::dispatcher::with_default(&dispatch, || rt.block_on(fut)))
                            .join()
                            .map_err(|_| {
                                AdapterError::BackendFailure("SSE worker thread panicked".into())
                            })?
                    })
                }
                _ => self.runtime_ref()?.block_on(fut),
            },
            Err(_) => self.runtime_ref()?.block_on(fut),
        }
    }
}
