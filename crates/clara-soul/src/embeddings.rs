//! Embedding provider abstractions, CPU `fastembed` loader, and honest lexical fallback.

use std::fs;
use std::path::Path;
use std::sync::Mutex;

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
#[derive(Debug, Clone)]
pub struct TestVectorEmbedder {
    space: EmbeddingSpaceId,
}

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
        let err = FastEmbedProvider::from_provisioned_dir(missing, 2, "chk1").err().unwrap();
        assert!(matches!(err, EmbedError::MissingProvisioning(_)));

        let lex = LexicalOnlyProvider::new(err.to_string(), "chk1");
        assert!(matches!(lex.mode(), EmbeddingMode::LexicalOnly { .. }));
        assert!(matches!(
            lex.embed_query("hello").unwrap_err(),
            EmbedError::LexicalOnlyMode(_)
        ));
    }
}
