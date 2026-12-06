#[cfg(any(test, feature = "test-utils"))]
use super::validate_and_l2_normalize;
use super::{EmbedError, EmbeddingMode, EmbeddingProvider, EmbeddingSpaceId};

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
        assert!(dim > 0, "TestVectorEmbedder dim must be > 0");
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
        let sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
        if sq.sqrt() <= 1e-12 {
            v[0] = 1.0;
        }
        validate_and_l2_normalize(&mut v, self.space.dim)
            .expect("TestVectorEmbedder non-zero finite projection");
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
