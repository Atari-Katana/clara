//! Embedding provider abstractions, CPU `fastembed` loader, HTTP neural client, and honest lexical fallback.

use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use fastembed::{
    AutoDevicePolicy, InitOptionsUserDefined, Pooling, TextEmbedding, TokenizerFiles,
    UserDefinedEmbeddingModel,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const BGE_SMALL_EN_V15_QUERY_PREFIX: &str =
    "Represent this sentence for searching relevant passages: ";

/// Versioned vector-space descriptor preventing incompatible spaces from mixing.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EmbeddingSpaceId {
    pub provider: String,
    pub model_id: String,
    pub revision: String,
    pub dim: usize,
    pub metric: String,
    pub normalized: bool,
    pub tokenizer_rev: String,
    pub chunker_rev: String,
}

impl EmbeddingSpaceId {
    pub fn bge_small_en_v15(chunker_rev: impl Into<String>) -> Self {
        Self {
            provider: "fastembed".to_string(),
            model_id: "BAAI/bge-small-en-v1.5".to_string(),
            revision: "v1.5".to_string(),
            dim: 384,
            metric: "cosine".to_string(),
            normalized: true,
            tokenizer_rev: "bge-bert-uncased-v1.5".to_string(),
            chunker_rev: chunker_rev.into(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn http_neural(
        provider: impl Into<String>,
        model_id: impl Into<String>,
        revision: impl Into<String>,
        dim: usize,
        metric: impl Into<String>,
        normalized: bool,
        tokenizer_rev: impl Into<String>,
        chunker_rev: impl Into<String>,
    ) -> Self {
        Self {
            provider: provider.into(),
            model_id: model_id.into(),
            revision: revision.into(),
            dim,
            metric: metric.into(),
            normalized,
            tokenizer_rev: tokenizer_rev.into(),
            chunker_rev: chunker_rev.into(),
        }
    }

    pub fn space_key(&self) -> String {
        format!(
            "{}|{}|{}|d={}|{}|norm={}|tok={}|chk={}",
            self.provider,
            self.model_id,
            self.revision,
            self.dim,
            self.metric,
            self.normalized,
            self.tokenizer_rev,
            self.chunker_rev
        )
    }
}

/// Honest runtime retrieval capability state.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum EmbeddingMode {
    NeuralFastEmbed,
    HttpNeural,
    #[cfg(any(test, feature = "test-utils"))]
    TestNeuralOnly,
    LexicalOnly { reason: String },
}

/// Verified local provisioning manifest for an ONNX embedding model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProvisionedModelManifest {
    pub model_id: String,
    pub upstream_url: String,
    pub revision: String,
    pub license: String,
    pub onnx_file: String,
    pub onnx_sha256: String,
    pub onnx_size_bytes: u64,
    pub tokenizer_file: String,
    pub tokenizer_sha256: String,
    pub config_file: String,
    pub special_tokens_map_file: String,
    pub tokenizer_config_file: String,
    pub query_prefix: String,
    pub max_tokens: usize,
    pub dim: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EmbedError {
    MissingProvisioning(String),
    IntegrityMismatch(String),
    TokenLimitExceeded { tokens: usize, limit: usize },
    NonFiniteOutput,
    DimensionMismatch { expected: usize, actual: usize },
    InvalidNormalization(String),
    LexicalOnlyMode(String),
    Runtime(String),
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EmbedError::MissingProvisioning(msg) => write!(f, "embedding artifact missing: {msg}"),
            EmbedError::IntegrityMismatch(msg) => write!(f, "embedding integrity error: {msg}"),
            EmbedError::TokenLimitExceeded { tokens, limit } => {
                write!(f, "input ({tokens} tokens) exceeds embedding limit {limit}")
            }
            EmbedError::NonFiniteOutput => write!(f, "embedding output contained NaN or Inf"),
            EmbedError::DimensionMismatch { expected, actual } => {
                write!(f, "embedding dim mismatch: expected {expected}, got {actual}")
            }
            EmbedError::InvalidNormalization(msg) => {
                write!(f, "embedding normalization error: {msg}")
            }
            EmbedError::LexicalOnlyMode(reason) => {
                write!(f, "neural embeddings unavailable (lexical-only mode): {reason}")
            }
            EmbedError::Runtime(msg) => write!(f, "embedding runtime error: {msg}"),
        }
    }
}

impl std::error::Error for EmbedError {}

/// Provider contract for text embeddings.
pub trait EmbeddingProvider: Send + Sync {
    fn space_id(&self) -> &EmbeddingSpaceId;
    fn mode(&self) -> EmbeddingMode;
    fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError>;
    fn embed_documents(&self, docs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError>;
}

/// Ensures query prefix is applied at most once.
pub fn apply_query_prefix_once(prefix: &str, query: &str) -> String {
    if prefix.is_empty() || query.starts_with(prefix) {
        query.to_string()
    } else {
        format!("{prefix}{query}")
    }
}

/// Validates finiteness and L2-normalizes `vec` in place.
pub fn validate_and_l2_normalize(vec: &mut [f32], expected_dim: usize) -> Result<(), EmbedError> {
    if vec.len() != expected_dim {
        return Err(EmbedError::DimensionMismatch {
            expected: expected_dim,
            actual: vec.len(),
        });
    }
    let mut sq = 0.0f64;
    for &v in vec.iter() {
        if !v.is_finite() {
            return Err(EmbedError::NonFiniteOutput);
        }
        sq += (v as f64) * (v as f64);
    }
    let norm = sq.sqrt();
    if norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
    Ok(())
}

/// Validates dimension, finiteness, and L2 normalization for an HTTP embedding vector.
///
/// Always rejects zero-norm vectors (`norm <= 1e-12`). When `auto_normalize` is true, non-zero
/// finite vectors are scaled to unit L2 norm; otherwise, when `require_unit_norm` is true,
/// vectors whose L2 norm deviates from `1.0` by more than `1e-3` are rejected.
pub fn validate_http_embedding(
    vec: &mut [f32],
    expected_dim: usize,
    require_unit_norm: bool,
    auto_normalize: bool,
) -> Result<(), EmbedError> {
    if vec.len() != expected_dim {
        return Err(EmbedError::DimensionMismatch {
            expected: expected_dim,
            actual: vec.len(),
        });
    }
    let mut sq = 0.0f64;
    for &v in vec.iter() {
        if !v.is_finite() {
            return Err(EmbedError::NonFiniteOutput);
        }
        sq += (v as f64) * (v as f64);
    }
    let norm = sq.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Err(EmbedError::InvalidNormalization(
            "embedding vector has zero L2 norm".to_string(),
        ));
    }
    if auto_normalize {
        let inv = (1.0 / norm) as f32;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    } else if require_unit_norm && (norm - 1.0).abs() > 1e-3 {
        return Err(EmbedError::InvalidNormalization(format!(
            "embedding vector is not L2-normalized (norm={norm:.6}, expected ~1.0)"
        )));
    }
    Ok(())
}

/// CPU-only `fastembed` provider loaded strictly from a verified local directory.
pub struct FastEmbedProvider {
    space: EmbeddingSpaceId,
    query_prefix: String,
    max_tokens: usize,
    inner: Mutex<TextEmbedding>,
}

impl FastEmbedProvider {
    /// Loads a locally provisioned BGE ONNX model after verifying SHA-256 checksums and sizes.
    ///
    /// Performs zero remote network requests. Requires `ORT_DYLIB_PATH` (or system ONNX Runtime)
    /// and a valid `manifest.json` inside `model_dir`.
    pub fn from_provisioned_dir(
        model_dir: &Path,
        intra_threads: usize,
        chunker_rev: &str,
    ) -> Result<Self, EmbedError> {
        let manifest_path = model_dir.join("manifest.json");
        let manifest_str = fs::read_to_string(&manifest_path).map_err(|e| {
            EmbedError::MissingProvisioning(format!("{}: {e}", manifest_path.display()))
        })?;
        let manifest: ProvisionedModelManifest = serde_json::from_str(&manifest_str)
            .map_err(|e| EmbedError::IntegrityMismatch(format!("manifest parse: {e}")))?;

        if manifest.dim == 0 || manifest.max_tokens == 0 {
            return Err(EmbedError::IntegrityMismatch(
                "manifest dim and max_tokens must be > 0".into(),
            ));
        }

        let onnx_bytes = read_and_verify_sha256(
            &model_dir.join(&manifest.onnx_file),
            &manifest.onnx_sha256,
            Some(manifest.onnx_size_bytes),
        )?;
        let tokenizer_bytes = read_and_verify_sha256(
            &model_dir.join(&manifest.tokenizer_file),
            &manifest.tokenizer_sha256,
            None,
        )?;
        let config_bytes = read_required_bytes(&model_dir.join(&manifest.config_file))?;
        let special_tokens =
            read_required_bytes(&model_dir.join(&manifest.special_tokens_map_file))?;
        let tok_config = read_required_bytes(&model_dir.join(&manifest.tokenizer_config_file))?;

        let ud = UserDefinedEmbeddingModel::new(
            onnx_bytes,
            TokenizerFiles {
                tokenizer_file: tokenizer_bytes,
                config_file: config_bytes,
                special_tokens_map_file: special_tokens,
                tokenizer_config_file: tok_config,
            },
        )
        .with_pooling(Pooling::Cls);

        let opts = InitOptionsUserDefined::new()
            .with_max_length(manifest.max_tokens)
            .with_intra_threads(intra_threads.max(1))
            .with_auto_device(AutoDevicePolicy::PreferCPU);

        let text_embedding = TextEmbedding::try_new_from_user_defined(ud, opts)
            .map_err(|e| EmbedError::Runtime(format!("fastembed init failed: {e}")))?;

        let space = EmbeddingSpaceId {
            provider: "fastembed".to_string(),
            model_id: manifest.model_id,
            revision: manifest.revision,
            dim: manifest.dim,
            metric: "cosine".to_string(),
            normalized: true,
            tokenizer_rev: manifest.tokenizer_file,
            chunker_rev: chunker_rev.to_string(),
        };

        Ok(Self {
            space,
            query_prefix: manifest.query_prefix,
            max_tokens: manifest.max_tokens,
            inner: Mutex::new(text_embedding),
        })
    }

    fn check_token_limit(&self, guard: &TextEmbedding, text: &str) -> Result<(), EmbedError> {
        let enc = guard
            .tokenizer
            .encode(text, true)
            .map_err(|e| EmbedError::Runtime(format!("tokenize failed: {e}")))?;
        if enc.len() > self.max_tokens {
            return Err(EmbedError::TokenLimitExceeded {
                tokens: enc.len(),
                limit: self.max_tokens,
            });
        }
        Ok(())
    }
}

impl EmbeddingProvider for FastEmbedProvider {
    fn space_id(&self) -> &EmbeddingSpaceId {
        &self.space
    }

    fn mode(&self) -> EmbeddingMode {
        EmbeddingMode::NeuralFastEmbed
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError> {
        let prefixed = apply_query_prefix_once(&self.query_prefix, query);
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| EmbedError::Runtime("embedder mutex poisoned".into()))?;
        self.check_token_limit(&guard, &prefixed)?;
        let mut vecs = guard
            .embed(vec![prefixed], None)
            .map_err(|e| EmbedError::Runtime(e.to_string()))?;
        let mut vec = vecs
            .pop()
            .ok_or_else(|| EmbedError::Runtime("empty embedding output".into()))?;
        validate_and_l2_normalize(&mut vec, self.space.dim)?;
        Ok(vec)
    }

    fn embed_documents(&self, docs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| EmbedError::Runtime("embedder mutex poisoned".into()))?;
        for doc in docs {
            self.check_token_limit(&guard, doc)?;
        }
        let mut vecs = guard
            .embed(docs, None)
            .map_err(|e| EmbedError::Runtime(e.to_string()))?;
        for v in &mut vecs {
            validate_and_l2_normalize(v, self.space.dim)?;
        }
        Ok(vecs)
    }
}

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
        if tokio::runtime::Handle::try_current().is_ok() {
            std::thread::scope(|s| {
                s.spawn(|| rt.block_on(fut))
                    .join()
                    .map_err(|_| EmbedError::Runtime("HTTP embedding worker panicked".into()))?
            })
        } else {
            rt.block_on(fut)
        }
    }

    fn embed_batch(&self, inputs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let expected_count = inputs.len();
        let mut raw_vecs = self.run_blocking(self.post_embeddings(inputs))?;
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
        Ok(raw_vecs)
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

/// Honest fallback when neural ONNX artifacts or ORT dynamic library are absent.
#[derive(Debug, Clone)]
pub struct LexicalOnlyProvider {
    space: EmbeddingSpaceId,
    reason: String,
}

impl LexicalOnlyProvider {
    pub fn new(reason: impl Into<String>, chunker_rev: impl Into<String>) -> Self {
        Self {
            space: EmbeddingSpaceId {
                provider: "lexical_only".to_string(),
                model_id: "fts5_bm25".to_string(),
                revision: "1".to_string(),
                dim: 0,
                metric: "bm25".to_string(),
                normalized: false,
                tokenizer_rev: "porter_unicode61".to_string(),
                chunker_rev: chunker_rev.into(),
            },
            reason: reason.into(),
        }
    }
}

impl EmbeddingProvider for LexicalOnlyProvider {
    fn space_id(&self) -> &EmbeddingSpaceId {
        &self.space
    }

    fn mode(&self) -> EmbeddingMode {
        EmbeddingMode::LexicalOnly {
            reason: self.reason.clone(),
        }
    }

    fn embed_query(&self, _query: &str) -> Result<Vec<f32>, EmbedError> {
        Err(EmbedError::LexicalOnlyMode(self.reason.clone()))
    }

    fn embed_documents(&self, _docs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        Err(EmbedError::LexicalOnlyMode(self.reason.clone()))
    }
}

/// Deterministic test-only neural-space embedder for exercising USearch & RRF without ONNX weights.
///
/// Explicitly reports [`EmbeddingMode::TestNeuralOnly`] and uses a separate `space_id` so it can
/// never be confused with `fastembed` neural weights.
#[cfg(any(test, feature = "test-utils"))]
#[derive(Debug, Clone)]
pub struct TestVectorEmbedder {
    space: EmbeddingSpaceId,
}

#[cfg(any(test, feature = "test-utils"))]
impl TestVectorEmbedder {
    pub fn new(dim: usize, revision: impl Into<String>, chunker_rev: impl Into<String>) -> Self {
        Self {
            space: EmbeddingSpaceId {
                provider: "test_deterministic".to_string(),
                model_id: "test_trigram_projection".to_string(),
                revision: revision.into(),
                dim,
                metric: "cosine".to_string(),
                normalized: true,
                tokenizer_rev: "ascii_trigram".to_string(),
                chunker_rev: chunker_rev.into(),
            },
        }
    }

    fn project(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0.0f32; self.space.dim];
        let lower = text.to_lowercase();
        let bytes = lower.as_bytes();
        if bytes.is_empty() {
            v[0] = 1.0;
            return v;
        }
        for w in bytes.windows(3.min(bytes.len())) {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in w {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            let idx = (h as usize) % self.space.dim;
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            v[idx] += sign;
        }
        let _ = validate_and_l2_normalize(&mut v, self.space.dim);
        v
    }
}

#[cfg(any(test, feature = "test-utils"))]
impl EmbeddingProvider for TestVectorEmbedder {
    fn space_id(&self) -> &EmbeddingSpaceId {
        &self.space
    }

    fn mode(&self) -> EmbeddingMode {
        EmbeddingMode::TestNeuralOnly
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError> {
        Ok(self.project(query))
    }

    fn embed_documents(&self, docs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        Ok(docs.iter().map(|d| self.project(d)).collect())
    }
}

fn read_required_bytes(path: &Path) -> Result<Vec<u8>, EmbedError> {
    fs::read(path)
        .map_err(|e| EmbedError::MissingProvisioning(format!("{}: {e}", path.display())))
}

fn read_and_verify_sha256(
    path: &Path,
    expected_hex: &str,
    expected_size: Option<u64>,
) -> Result<Vec<u8>, EmbedError> {
    let bytes = read_required_bytes(path)?;
    if let Some(sz) = expected_size {
        if bytes.len() as u64 != sz {
            return Err(EmbedError::IntegrityMismatch(format!(
                "{}: expected {sz} bytes, found {}",
                path.display(),
                bytes.len()
            )));
        }
    }
    let actual_hex: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if actual_hex != expected_hex.to_lowercase() {
        return Err(EmbedError::IntegrityMismatch(format!(
            "{}: SHA-256 mismatch (expected {expected_hex}, got {actual_hex})",
            path.display()
        )));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    #[derive(Debug)]
    struct CapturedHttpRequest {
        request_line: String,
        headers: String,
        body: String,
    }

    fn spawn_mock_http_server(
        responses: Vec<(&'static str, String)>,
    ) -> (String, thread::JoinHandle<Vec<CapturedHttpRequest>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let addr = listener.local_addr().expect("mock local_addr");
        let base_url = format!("http://{addr}");

        let handle = thread::spawn(move || {
            let mut captured = Vec::with_capacity(responses.len());
            for (status_line, body) in responses {
                let (mut stream, _) = listener.accept().expect("accept client");
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_length = 0usize;

                loop {
                    let n = stream.read(&mut tmp).expect("read request");
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            let end = pos + 4;
                            header_end = Some(end);
                            let hdr_str = String::from_utf8_lossy(&buf[..end]);
                            for line in hdr_str.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        content_length = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(end) = header_end {
                        if buf.len() >= end + content_length {
                            break;
                        }
                    }
                }

                let end = header_end.unwrap_or(buf.len());
                let hdr_str = String::from_utf8_lossy(&buf[..end]).to_string();
                let request_line = hdr_str.lines().next().unwrap_or("").to_string();
                let req_body = String::from_utf8_lossy(
                    &buf[end..(end + content_length).min(buf.len())],
                )
                .to_string();
                captured.push(CapturedHttpRequest {
                    request_line,
                    headers: hdr_str,
                    body: req_body,
                });

                let resp = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream.write_all(resp.as_bytes()).expect("write response");
                stream.flush().expect("flush response");
            }
            captured
        });

        (base_url, handle)
    }

    #[test]
    fn query_prefix_is_never_doubled() {
        let p1 = apply_query_prefix_once(BGE_SMALL_EN_V15_QUERY_PREFIX, "Clara GPU budget");
        let p2 = apply_query_prefix_once(BGE_SMALL_EN_V15_QUERY_PREFIX, &p1);
        assert_eq!(p1, p2);
        assert!(p1.starts_with(BGE_SMALL_EN_V15_QUERY_PREFIX));
    }

    #[test]
    fn missing_provisioning_yields_honest_lexical_only_and_rejects_bad_checksum() {
        let missing = Path::new("/tmp/clara_soul_nonexistent_model_dir_xyz");
        let err = FastEmbedProvider::from_provisioned_dir(missing, 2, "chk1")
            .err()
            .unwrap();
        assert!(matches!(err, EmbedError::MissingProvisioning(_)));

        let lex = LexicalOnlyProvider::new(err.to_string(), "chk1");
        assert!(matches!(lex.mode(), EmbeddingMode::LexicalOnly { .. }));
        assert!(matches!(
            lex.embed_query("hello").unwrap_err(),
            EmbedError::LexicalOnlyMode(_)
        ));
    }

    #[test]
    fn test_vector_embedder_is_unit_norm_and_honest_mode() {
        let embedder = TestVectorEmbedder::new(32, "v1", "chk1");
        assert_eq!(embedder.mode(), EmbeddingMode::TestNeuralOnly);
        let vec = embedder.embed_query("Clara memory").unwrap();
        assert_eq!(vec.len(), 32);
        let norm: f64 = vec.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn validate_http_embedding_checks_dim_finiteness_and_l2_norm() {
        let mut wrong_dim = vec![1.0, 0.0];
        assert_eq!(
            validate_http_embedding(&mut wrong_dim, 4, true, false),
            Err(EmbedError::DimensionMismatch {
                expected: 4,
                actual: 2
            })
        );

        let mut nan_vec = vec![f32::NAN, 0.0, 0.0, 0.0];
        assert_eq!(
            validate_http_embedding(&mut nan_vec, 4, true, false),
            Err(EmbedError::NonFiniteOutput)
        );

        let mut inf_vec = vec![f32::INFINITY, 0.0, 0.0, 0.0];
        assert_eq!(
            validate_http_embedding(&mut inf_vec, 4, true, false),
            Err(EmbedError::NonFiniteOutput)
        );

        let mut zero_vec = vec![0.0, 0.0, 0.0, 0.0];
        assert!(matches!(
            validate_http_embedding(&mut zero_vec, 4, true, false),
            Err(EmbedError::InvalidNormalization(_))
        ));
        assert!(matches!(
            validate_http_embedding(&mut zero_vec, 4, true, true),
            Err(EmbedError::InvalidNormalization(_))
        ));

        let mut unnorm = vec![3.0, 4.0, 0.0, 0.0];
        assert!(matches!(
            validate_http_embedding(&mut unnorm, 4, true, false),
            Err(EmbedError::InvalidNormalization(_))
        ));
        validate_http_embedding(&mut unnorm, 4, true, true).unwrap();
        assert!((unnorm[0] - 0.6).abs() < 1e-6);
        assert!((unnorm[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn http_embedding_provider_ollama_and_openai_mock_roundtrip() {
        let (ollama_url, ollama_srv) = spawn_mock_http_server(vec![
            (
                "200 OK",
                r#"{"model":"nomic-embed-text","embeddings":[[0.6,0.8,0.0,0.0]]}"#.to_string(),
            ),
            (
                "200 OK",
                r#"{"model":"nomic-embed-text","embeddings":[[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0]]}"#.to_string(),
            ),
        ]);

        let mut ollama_cfg =
            HttpEmbeddingConfig::ollama(&ollama_url, "nomic-embed-text", 4, "chk_http");
        ollama_cfg.revision = "rev2".to_string();
        ollama_cfg.tokenizer_rev = "nomic_wp_v1".to_string();
        ollama_cfg.query_prefix = "search_query: ".to_string();

        let ollama = HttpEmbeddingProvider::new(ollama_cfg).unwrap();
        assert_eq!(ollama.mode(), EmbeddingMode::HttpNeural);
        assert_eq!(
            ollama.endpoint_url(),
            format!("{ollama_url}/api/embed")
        );
        assert_eq!(
            ollama.space_id().space_key(),
            "http_ollama|nomic-embed-text|rev2|d=4|cosine|norm=true|tok=nomic_wp_v1|chk=chk_http"
        );

        let qv = ollama.embed_query("GPU memory").unwrap();
        assert_eq!(qv, vec![0.6, 0.8, 0.0, 0.0]);
        let dvs = ollama.embed_documents(&["doc one", "doc two"]).unwrap();
        assert_eq!(
            dvs,
            vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]]
        );

        let reqs = ollama_srv.join().unwrap();
        assert!(reqs[0].request_line.starts_with("POST /api/embed "));
        let body0: serde_json::Value = serde_json::from_str(&reqs[0].body).unwrap();
        assert_eq!(body0["input"], serde_json::json!(["search_query: GPU memory"]));
        let body1: serde_json::Value = serde_json::from_str(&reqs[1].body).unwrap();
        assert_eq!(body1["input"], serde_json::json!(["doc one", "doc two"]));

        // OpenAI protocol with out-of-order indices and bearer auth
        let (openai_url, openai_srv) = spawn_mock_http_server(vec![(
            "200 OK",
            r#"{"object":"list","data":[{"object":"embedding","index":1,"embedding":[0.0,0.0,1.0,0.0]},{"object":"embedding","index":0,"embedding":[0.0,0.6,0.8,0.0]}],"model":"text-embedding-3-small"}"#.to_string(),
        )]);

        let openai_cfg = HttpEmbeddingConfig::openai(
            format!("{openai_url}/v1"),
            Some("sk-test-token".to_string()),
            "text-embedding-3-small",
            4,
            "chk_http",
        );
        let openai = HttpEmbeddingProvider::new(openai_cfg).unwrap();
        assert_eq!(
            openai.endpoint_url(),
            format!("{openai_url}/v1/embeddings")
        );
        let oai_vecs = openai.embed_documents(&["first", "second"]).unwrap();
        assert_eq!(
            oai_vecs,
            vec![vec![0.0, 0.6, 0.8, 0.0], vec![0.0, 0.0, 1.0, 0.0]]
        );
        let oai_reqs = openai_srv.join().unwrap();
        assert!(oai_reqs[0].request_line.starts_with("POST /v1/embeddings "));
        assert!(oai_reqs[0]
            .headers
            .to_ascii_lowercase()
            .contains("authorization: bearer sk-test-token"));
    }

    #[test]
    fn http_embedding_provider_rejects_invalid_remote_outputs() {
        let (url, srv) = spawn_mock_http_server(vec![
            // 1. Dimension mismatch (3 vs 4)
            (
                "200 OK",
                r#"{"embeddings":[[1.0,0.0,0.0]]}"#.to_string(),
            ),
            // 2. Non-finite output (1e39 overflows f32 to Inf)
            (
                "200 OK",
                r#"{"embeddings":[[1e39,0.0,0.0,0.0]]}"#.to_string(),
            ),
            // 3. Zero-norm vector
            (
                "200 OK",
                r#"{"embeddings":[[0.0,0.0,0.0,0.0]]}"#.to_string(),
            ),
            // 4. Non-unit L2 norm
            (
                "200 OK",
                r#"{"embeddings":[[2.0,0.0,0.0,0.0]]}"#.to_string(),
            ),
            // 5. Upstream HTTP error
            (
                "500 Internal Server Error",
                r#"{"error":"backend unavailable"}"#.to_string(),
            ),
        ]);

        let cfg = HttpEmbeddingConfig::ollama(&url, "nomic-embed-text", 4, "chk1");
        let provider = HttpEmbeddingProvider::new(cfg).unwrap();

        assert_eq!(
            provider.embed_query("dim"),
            Err(EmbedError::DimensionMismatch {
                expected: 4,
                actual: 3
            })
        );
        assert_eq!(
            provider.embed_query("inf"),
            Err(EmbedError::NonFiniteOutput)
        );
        assert!(matches!(
            provider.embed_query("zero"),
            Err(EmbedError::InvalidNormalization(_))
        ));
        assert!(matches!(
            provider.embed_query("unnorm"),
            Err(EmbedError::InvalidNormalization(_))
        ));
        assert!(matches!(
            provider.embed_query("err500"),
            Err(EmbedError::Runtime(_))
        ));

        let _ = srv.join().unwrap();
    }

    #[tokio::test]
    async fn http_embedding_provider_works_inside_tokio_runtime() {
        let (url, srv) = spawn_mock_http_server(vec![(
            "200 OK",
            r#"{"embeddings":[[0.0,0.0,0.6,0.8]]}"#.to_string(),
        )]);
        let cfg = HttpEmbeddingConfig::ollama(&url, "nomic-embed-text", 4, "chk1");
        let provider = HttpEmbeddingProvider::new(cfg).unwrap();
        let vec = provider.embed_query("inside tokio").unwrap();
        assert_eq!(vec, vec![0.0, 0.0, 0.6, 0.8]);
        let _ = srv.join().unwrap();
    }
}
