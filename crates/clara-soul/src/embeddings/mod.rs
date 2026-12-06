//! Embedding provider abstractions, CPU `fastembed` loader, HTTP neural client, and honest lexical fallback.

mod fallback;
mod fastembed_provider;
mod http_provider;

#[cfg(any(test, feature = "test-utils"))]
pub use fallback::TestVectorEmbedder;
pub use fallback::LexicalOnlyProvider;
pub use fastembed_provider::FastEmbedProvider;
pub use http_provider::{HttpEmbeddingApi, HttpEmbeddingConfig, HttpEmbeddingProvider};

use serde::{Deserialize, Serialize};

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

fn validate_finite_and_norm(vec: &[f32], expected_dim: usize) -> Result<f64, EmbedError> {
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
    Ok(norm)
}

/// Validates finiteness, non-zero norm, and L2-normalizes `vec` in place.
pub fn validate_and_l2_normalize(vec: &mut [f32], expected_dim: usize) -> Result<(), EmbedError> {
    let norm = validate_finite_and_norm(vec, expected_dim)?;
    let inv = (1.0 / norm) as f32;
    for v in vec.iter_mut() {
        *v *= inv;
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
    let norm = validate_finite_and_norm(vec, expected_dim)?;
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

#[cfg(test)]
mod tests;
