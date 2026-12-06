use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::{
    apply_query_prefix_once, validate_http_embedding, EmbedError, EmbeddingMode, EmbeddingProvider,
    EmbeddingSpaceId,
};

const HTTP_EMBED_MAX_BATCH: usize = 64;

/// Supported HTTP embedding wire protocols.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum HttpEmbeddingApi {
    /// Ollama `/api/embed` JSON API.
    Ollama,
    /// OpenAI `/v1/embeddings` JSON API.
    OpenAi,
}

impl HttpEmbeddingApi {
    pub fn as_provider_str(&self) -> &'static str {
        match self {
            HttpEmbeddingApi::Ollama => "http_ollama",
            HttpEmbeddingApi::OpenAi => "http_openai",
        }
    }
}

/// Configuration for [`HttpEmbeddingProvider`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct HttpEmbeddingConfig {
    pub api: HttpEmbeddingApi,
    pub base_url: String,
    pub api_key: Option<String>,
    pub model_id: String,
    pub revision: String,
    pub dim: usize,
    pub metric: String,
    pub normalized: bool,
    pub tokenizer_rev: String,
    pub chunker_rev: String,
    pub query_prefix: String,
    pub timeout_ms: u64,
    pub auto_normalize: bool,
}

impl HttpEmbeddingConfig {
    /// Creates an Ollama `/api/embed` configuration with cosine metric and unit-norm validation.
    pub fn ollama(
        base_url: impl Into<String>,
        model_id: impl Into<String>,
        dim: usize,
        chunker_rev: impl Into<String>,
    ) -> Self {
        Self {
            api: HttpEmbeddingApi::Ollama,
            base_url: base_url.into(),
            api_key: None,
            model_id: model_id.into(),
            revision: "v1".to_string(),
            dim,
            metric: "cosine".to_string(),
            normalized: true,
            tokenizer_rev: "ollama_model_default".to_string(),
            chunker_rev: chunker_rev.into(),
            query_prefix: String::new(),
            timeout_ms: 30_000,
            auto_normalize: false,
        }
    }

    /// Creates an OpenAI `/v1/embeddings` configuration with cosine metric and unit-norm validation.
    pub fn openai(
        base_url: impl Into<String>,
        api_key: Option<String>,
        model_id: impl Into<String>,
        dim: usize,
        chunker_rev: impl Into<String>,
    ) -> Self {
        Self {
            api: HttpEmbeddingApi::OpenAi,
            base_url: base_url.into(),
            api_key,
            model_id: model_id.into(),
            revision: "v1".to_string(),
            dim,
            metric: "cosine".to_string(),
            normalized: true,
            tokenizer_rev: "cl100k_base".to_string(),
            chunker_rev: chunker_rev.into(),
            query_prefix: String::new(),
            timeout_ms: 30_000,
            auto_normalize: false,
        }
    }
}

#[derive(Serialize)]
struct OllamaEmbedRequest<'a> {
    model: &'a str,
    input: &'a [&'a str],
}

#[derive(Deserialize)]
struct OllamaEmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

#[derive(Serialize)]
struct OpenAiEmbedRequest<'a> {
    model: &'a str,
    input: &'a [&'a str],
}

#[derive(Deserialize)]
struct OpenAiEmbedItem {
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct OpenAiEmbedResponse {
    data: Vec<OpenAiEmbedItem>,
}

/// HTTP neural embedding provider supporting Ollama (`/api/embed`) and OpenAI (`/v1/embeddings`).
pub struct HttpEmbeddingProvider {
    config: HttpEmbeddingConfig,
    endpoint_url: String,
    space: EmbeddingSpaceId,
    client: reqwest::Client,
    runtime: Option<tokio::runtime::Runtime>,
}

impl Drop for HttpEmbeddingProvider {
    fn drop(&mut self) {
        if let Some(rt) = self.runtime.take() {
            if tokio::runtime::Handle::try_current().is_ok() {
                rt.shutdown_background();
            } else {
                drop(rt);
            }
        }
    }
}

impl HttpEmbeddingProvider {
    /// Builds a validated HTTP embedding client and its versioned [`EmbeddingSpaceId`].
    pub fn new(config: HttpEmbeddingConfig) -> Result<Self, EmbedError> {
        let base = config.base_url.trim().trim_end_matches('/');
        if !(base.starts_with("http://") || base.starts_with("https://")) {
            return Err(EmbedError::Runtime(format!(
                "invalid HTTP embedding base_url '{}': must start with http:// or https://",
                config.base_url
            )));
        }
        if config.model_id.trim().is_empty() {
            return Err(EmbedError::Runtime(
                "HTTP embedding model_id must not be empty".to_string(),
            ));
        }
        if config.dim == 0 {
            return Err(EmbedError::Runtime(
                "HTTP embedding dim must be > 0".to_string(),
            ));
        }
        if config.timeout_ms == 0 {
            return Err(EmbedError::Runtime(
                "HTTP embedding timeout_ms must be > 0".to_string(),
            ));
        }
        if config.auto_normalize && !config.normalized {
            return Err(EmbedError::Runtime(
                "HTTP embedding config cannot set auto_normalize=true when normalized=false"
                    .to_string(),
            ));
        }

        let endpoint_url = match config.api {
            HttpEmbeddingApi::Ollama => {
                if base.ends_with("/api/embed") {
                    base.to_string()
                } else {
                    format!("{base}/api/embed")
                }
            }
            HttpEmbeddingApi::OpenAi => {
                if base.ends_with("/v1/embeddings") {
                    base.to_string()
                } else if base.ends_with("/v1") {
                    format!("{base}/embeddings")
                } else {
                    format!("{base}/v1/embeddings")
                }
            }
        };

        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(config.timeout_ms))
            .build()
            .map_err(|e| EmbedError::Runtime(format!("reqwest client init failed: {e}")))?;

        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .map_err(|e| EmbedError::Runtime(format!("tokio runtime init failed: {e}")))?;

        let space = EmbeddingSpaceId::http_neural(
            config.api.as_provider_str(),
            config.model_id.clone(),
            config.revision.clone(),
            config.dim,
            config.metric.clone(),
            config.normalized,
            config.tokenizer_rev.clone(),
            config.chunker_rev.clone(),
        );

        Ok(Self {
            config,
            endpoint_url,
            space,
            client,
            runtime: Some(runtime),
        })
    }

    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }

    fn run_blocking<F, T>(&self, fut: F) -> Result<T, EmbedError>
    where
        F: std::future::Future<Output = Result<T, EmbedError>> + Send,
        T: Send,
    {
        let rt = self
            .runtime
            .as_ref()
            .ok_or_else(|| EmbedError::Runtime("HTTP embedding runtime shut down".into()))?;
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let dispatch = tracing::dispatcher::get_default(|d| d.clone());
            let join_worker = || {
                std::thread::scope(|s| {
                    s.spawn(|| tracing::dispatcher::with_default(&dispatch, || rt.block_on(fut)))
                        .join()
                        .map_err(|_| EmbedError::Runtime("HTTP embedding worker panicked".into()))?
                })
            };
            if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread {
                tokio::task::block_in_place(join_worker)
            } else {
                join_worker()
            }
        } else {
            rt.block_on(fut)
        }
    }

    fn embed_batch(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let mut all_vecs = Vec::with_capacity(inputs.len());
        for chunk in inputs.chunks(HTTP_EMBED_MAX_BATCH) {
            let expected_count = chunk.len();
            let mut raw_vecs = self.run_blocking(self.post_embeddings(chunk))?;
            if raw_vecs.len() != expected_count {
                return Err(EmbedError::Runtime(format!(
                    "embedding count mismatch: expected {expected_count}, got {}",
                    raw_vecs.len()
                )));
            }
            for vec in &mut raw_vecs {
                validate_http_embedding(
                    vec,
                    self.space.dim,
                    self.space.normalized,
                    self.config.auto_normalize,
                )?;
            }
            all_vecs.extend(raw_vecs);
        }
        Ok(all_vecs)
    }

    async fn post_embeddings(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        let mut req = self.client.post(&self.endpoint_url);
        if let Some(key) = &self.config.api_key {
            if !key.is_empty() {
                req = req.bearer_auth(key);
            }
        }
        let req = match self.config.api {
            HttpEmbeddingApi::Ollama => req.json(&OllamaEmbedRequest {
                model: &self.config.model_id,
                input: inputs,
            }),
            HttpEmbeddingApi::OpenAi => req.json(&OpenAiEmbedRequest {
                model: &self.config.model_id,
                input: inputs,
            }),
        };

        let resp = req
            .send()
            .await
            .map_err(|e| EmbedError::Runtime(format!("HTTP embedding request failed: {e}")))?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            let snippet: String = body.chars().take(512).collect();
            return Err(EmbedError::Runtime(format!(
                "HTTP {status} from {}: {snippet}",
                self.endpoint_url
            )));
        }

        match self.config.api {
            HttpEmbeddingApi::Ollama => {
                let parsed: OllamaEmbedResponse = resp.json().await.map_err(|e| {
                    EmbedError::Runtime(format!("Ollama JSON decode failed: {e}"))
                })?;
                Ok(parsed.embeddings)
            }
            HttpEmbeddingApi::OpenAi => {
                let parsed: OpenAiEmbedResponse = resp.json().await.map_err(|e| {
                    EmbedError::Runtime(format!("OpenAI JSON decode failed: {e}"))
                })?;
                if parsed.data.len() != inputs.len() {
                    return Err(EmbedError::Runtime(format!(
                        "OpenAI embedding count mismatch: expected {}, got {}",
                        inputs.len(),
                        parsed.data.len()
                    )));
                }
                let mut ordered: Vec<Option<Vec<f32>>> = vec![None; inputs.len()];
                for item in parsed.data {
                    if item.index >= ordered.len() {
                        return Err(EmbedError::Runtime(format!(
                            "OpenAI embedding index {} out of bounds for batch size {}",
                            item.index,
                            ordered.len()
                        )));
                    }
                    if ordered[item.index].is_some() {
                        return Err(EmbedError::Runtime(format!(
                            "duplicate OpenAI embedding index {}",
                            item.index
                        )));
                    }
                    ordered[item.index] = Some(item.embedding);
                }
                ordered
                    .into_iter()
                    .enumerate()
                    .map(|(i, slot)| {
                        slot.ok_or_else(|| {
                            EmbedError::Runtime(format!("missing OpenAI embedding index {i}"))
                        })
                    })
                    .collect()
            }
        }
    }
}

impl EmbeddingProvider for HttpEmbeddingProvider {
    fn space_id(&self) -> &EmbeddingSpaceId {
        &self.space
    }

    fn mode(&self) -> EmbeddingMode {
        EmbeddingMode::HttpNeural
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError> {
        let prefixed = apply_query_prefix_once(&self.config.query_prefix, query);
        let mut vecs = self.embed_batch(&[prefixed.as_str()])?;
        vecs.pop()
            .ok_or_else(|| EmbedError::Runtime("empty embedding output".into()))
    }

    fn embed_documents(&self, docs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        self.embed_batch(docs)
    }
}
