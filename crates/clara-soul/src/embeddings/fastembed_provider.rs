use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use fastembed::{
    AutoDevicePolicy, InitOptionsUserDefined, Pooling, TextEmbedding, TokenizerFiles,
    UserDefinedEmbeddingModel,
};
use sha2::{Digest, Sha256};

use super::{
    apply_query_prefix_once, validate_and_l2_normalize, EmbedError, EmbeddingMode,
    EmbeddingProvider, EmbeddingSpaceId, ProvisionedModelManifest,
};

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
        if manifest.model_id.trim().is_empty() || manifest.revision.trim().is_empty() {
            return Err(EmbedError::IntegrityMismatch(
                "manifest model_id and revision must not be empty".into(),
            ));
        }

        let onnx_path = resolve_manifest_relative_path(model_dir, &manifest.onnx_file)?;
        let tokenizer_path = resolve_manifest_relative_path(model_dir, &manifest.tokenizer_file)?;
        let config_path = resolve_manifest_relative_path(model_dir, &manifest.config_file)?;
        let special_tokens_path =
            resolve_manifest_relative_path(model_dir, &manifest.special_tokens_map_file)?;
        let tok_config_path =
            resolve_manifest_relative_path(model_dir, &manifest.tokenizer_config_file)?;

        let onnx_bytes = read_and_verify_sha256(
            &onnx_path,
            &manifest.onnx_sha256,
            Some(manifest.onnx_size_bytes),
        )?;
        let tokenizer_bytes =
            read_and_verify_sha256(&tokenizer_path, &manifest.tokenizer_sha256, None)?;
        let config_bytes = read_required_bytes(&config_path)?;
        let special_tokens = read_required_bytes(&special_tokens_path)?;
        let tok_config = read_required_bytes(&tok_config_path)?;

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
            tokenizer_rev: format!("{}:{}", manifest.tokenizer_file, manifest.tokenizer_sha256),
            chunker_rev: chunker_rev.to_string(),
        };

        Ok(Self {
            space,
            query_prefix: manifest.query_prefix,
            max_tokens: manifest.max_tokens,
            inner: Mutex::new(text_embedding),
        })
    }

    fn check_token_limit(&self, guard: &mut TextEmbedding, text: &str) -> Result<(), EmbedError> {
        // fastembed enables tokenizer truncation to max_tokens on load; temporarily disable
        // truncation while counting so overlong inputs are rejected instead of silently clipped.
        let prev_trunc = guard.tokenizer.get_truncation().cloned();
        let _ = guard.tokenizer.with_truncation(None);
        let enc_res = guard.tokenizer.encode_fast(text, true);
        let _ = guard.tokenizer.with_truncation(prev_trunc);
        let enc = enc_res.map_err(|e| EmbedError::Runtime(format!("tokenize failed: {e}")))?;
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
        self.check_token_limit(&mut guard, &prefixed)?;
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
            self.check_token_limit(&mut guard, doc)?;
        }
        let mut vecs = guard
            .embed(docs, None)
            .map_err(|e| EmbedError::Runtime(e.to_string()))?;
        if vecs.len() != docs.len() {
            return Err(EmbedError::Runtime(format!(
                "embedding count mismatch: expected {}, got {}",
                docs.len(),
                vecs.len()
            )));
        }
        for v in &mut vecs {
            validate_and_l2_normalize(v, self.space.dim)?;
        }
        Ok(vecs)
    }
}

fn resolve_manifest_relative_path(model_dir: &Path, rel: &str) -> Result<PathBuf, EmbedError> {
    let trimmed = rel.trim();
    if trimmed.is_empty() {
        return Err(EmbedError::IntegrityMismatch(
            "manifest artifact path must not be empty".into(),
        ));
    }
    let rel_path = Path::new(trimmed);
    if rel_path.is_absolute() {
        return Err(EmbedError::IntegrityMismatch(format!(
            "manifest artifact path '{rel}' must be relative"
        )));
    }
    let mut has_normal = false;
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(EmbedError::IntegrityMismatch(format!(
                    "manifest artifact path '{rel}' escapes model directory"
                )));
            }
        }
    }
    if !has_normal {
        return Err(EmbedError::IntegrityMismatch(format!(
            "manifest artifact path '{rel}' must name a file"
        )));
    }
    Ok(model_dir.join(rel_path))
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
