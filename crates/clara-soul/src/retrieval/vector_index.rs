use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

use crate::embeddings::{EmbedError, EmbeddingMode, EmbeddingProvider, EmbeddingSpaceId};
use crate::storage::SoulStore;

use super::RetrievalError;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SidecarMeta {
    space: EmbeddingSpaceId,
    key_to_record: Vec<(u64, String, String)>, // (usearch_key, record_kind: "memory"|"chunk", record_id)
    #[serde(default)]
    index_sha256: Option<String>,
}

/// Versioned USearch HNSW index paired with its [`EmbeddingSpaceId`] and key map.
pub struct VectorIndex {
    space: EmbeddingSpaceId,
    index: Index,
    next_key: u64,
    pub(super) key_to_record: HashMap<u64, (String, String)>,
    pub(super) record_to_key: HashMap<String, u64>,
}

impl VectorIndex {
    /// Creates a fresh USearch cosine index strictly bound to `space`.
    pub fn new(space: EmbeddingSpaceId) -> Result<Self, RetrievalError> {
        if space.metric != "cosine" {
            return Err(RetrievalError::Vector(format!(
                "unsupported vector metric '{}'; only 'cosine' is supported",
                space.metric
            )));
        }
        let opts = IndexOptions {
            dimensions: space.dim,
            metric: MetricKind::Cos,
            quantization: ScalarKind::F32,
            connectivity: 16,
            expansion_add: 128,
            expansion_search: 64,
            multi: false,
        };
        let index = Index::new(&opts).map_err(|e| RetrievalError::Vector(e.to_string()))?;
        index
            .reserve(64)
            .map_err(|e| RetrievalError::Vector(e.to_string()))?;
        Ok(Self {
            space,
            index,
            next_key: 1,
            key_to_record: HashMap::new(),
            record_to_key: HashMap::new(),
        })
    }

    pub fn space(&self) -> &EmbeddingSpaceId {
        &self.space
    }

    pub fn len(&self) -> usize {
        self.key_to_record.len()
    }

    pub fn is_empty(&self) -> bool {
        self.key_to_record.is_empty()
    }

    fn composite_key(kind: &str, id: &str) -> String {
        format!("{kind}:{id}")
    }

    /// Removes a record by `(kind, id)` from the USearch index and both key maps.
    ///
    /// Returns `Ok(true)` if the record existed and was removed, or `Ok(false)` if absent.
    pub fn remove(&mut self, kind: &str, id: &str) -> Result<bool, RetrievalError> {
        let composite = Self::composite_key(kind, id);
        let Some(&key) = self.record_to_key.get(&composite) else {
            return Ok(false);
        };
        self.index
            .remove(key)
            .map_err(|e| RetrievalError::Vector(e.to_string()))?;
        self.record_to_key.remove(&composite);
        self.key_to_record.remove(&key);
        Ok(true)
    }

    /// Incrementally synchronizes a record in the USearch index under `space`.
    ///
    /// When `vector` is `Some(vec)`, inserts or updates the vector; when `None`, removes any
    /// existing vector for `(kind, id)`. Always validates `space` compatibility first.
    pub fn sync_record(
        &mut self,
        space: &EmbeddingSpaceId,
        kind: &str,
        id: &str,
        vector: Option<&[f32]>,
    ) -> Result<(), RetrievalError> {
        if space.space_key() != self.space.space_key() {
            return Err(RetrievalError::IncompatibleVectorSpace {
                expected: self.space.space_key(),
                found: space.space_key(),
            });
        }
        match vector {
            Some(vec) => self.upsert(space, kind, id, vec),
            None => {
                let _ = self.remove(kind, id)?;
                Ok(())
            }
        }
    }

    /// Inserts or updates a vector under `space`, rejecting incompatible spaces or dimensions.
    pub fn upsert(
        &mut self,
        space: &EmbeddingSpaceId,
        kind: &str,
        record_id: &str,
        vector: &[f32],
    ) -> Result<(), RetrievalError> {
        if space.space_key() != self.space.space_key() {
            return Err(RetrievalError::IncompatibleVectorSpace {
                expected: self.space.space_key(),
                found: space.space_key(),
            });
        }
        if vector.len() != self.space.dim {
            return Err(RetrievalError::Embed(EmbedError::DimensionMismatch {
                expected: self.space.dim,
                actual: vector.len(),
            }));
        }
        if vector.iter().any(|v| !v.is_finite()) {
            return Err(RetrievalError::Embed(EmbedError::NonFiniteOutput));
        }
        if self.index.size() + 1 >= self.index.capacity() {
            let new_cap = (self.index.capacity().max(32)) * 2;
            self.index
                .reserve(new_cap)
                .map_err(|e| RetrievalError::Vector(e.to_string()))?;
        }
        let _ = self.remove(kind, record_id)?;
        let composite = Self::composite_key(kind, record_id);
        let key = self.next_key;
        self.next_key += 1;
        self.index
            .add(key, vector)
            .map_err(|e| RetrievalError::Vector(e.to_string()))?;
        self.key_to_record
            .insert(key, (kind.to_string(), record_id.to_string()));
        self.record_to_key.insert(composite, key);
        Ok(())
    }

    /// Queries up to `k` nearest vectors, enforcing exact space equality and query validity.
    pub fn search(
        &self,
        space: &EmbeddingSpaceId,
        query: &[f32],
        k: usize,
    ) -> Result<Vec<(String, String, f32)>, RetrievalError> {
        if space.space_key() != self.space.space_key() {
            return Err(RetrievalError::IncompatibleVectorSpace {
                expected: self.space.space_key(),
                found: space.space_key(),
            });
        }
        if query.len() != self.space.dim {
            return Err(RetrievalError::Embed(EmbedError::DimensionMismatch {
                expected: self.space.dim,
                actual: query.len(),
            }));
        }
        if query.iter().any(|v| !v.is_finite()) {
            return Err(RetrievalError::Embed(EmbedError::NonFiniteOutput));
        }
        if self.key_to_record.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let matches = self
            .index
            .search(query, k.min(self.key_to_record.len()))
            .map_err(|e| RetrievalError::Vector(e.to_string()))?;
        let mut out = Vec::with_capacity(matches.keys.len());
        for (key, dist) in matches.keys.iter().zip(matches.distances.iter()) {
            if let Some((kind, id)) = self.key_to_record.get(key) {
                // USearch Cos distance is (1 - cosine_similarity).
                let sim = 1.0 - *dist;
                out.push((kind.clone(), id.clone(), sim));
            }
        }
        out.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        Ok(out)
    }

    /// Saves the USearch index + version sidecar atomically via staging files.
    pub fn save_atomic(&self, index_path: &Path) -> Result<(), RetrievalError> {
        if let Some(parent) = index_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| RetrievalError::Vector(e.to_string()))?;
            }
        }
        let stage_idx = index_path.with_extension("usearch.stage");
        let stage_meta = index_path.with_extension("meta.json.stage");
        let meta_path = index_path.with_extension("meta.json");

        let stage_idx_str = stage_idx
            .to_str()
            .ok_or_else(|| RetrievalError::Vector("non-UTF-8 vector index path".into()))?;
        self.index
            .save(stage_idx_str)
            .map_err(|e| RetrievalError::Vector(e.to_string()))?;
        let idx_bytes =
            fs::read(&stage_idx).map_err(|e| RetrievalError::Vector(e.to_string()))?;
        let index_sha256 = sha256_hex(&idx_bytes);
        if let Ok(f) = File::open(&stage_idx) {
            let _ = f.sync_all();
        }

        let meta = SidecarMeta {
            space: self.space.clone(),
            key_to_record: self
                .key_to_record
                .iter()
                .map(|(&k, (kind, id))| (k, kind.clone(), id.clone()))
                .collect(),
            index_sha256: Some(index_sha256),
        };
        let meta_bytes =
            serde_json::to_vec_pretty(&meta).map_err(|e| RetrievalError::Vector(e.to_string()))?;
        {
            let mut f = File::create(&stage_meta)
                .map_err(|e| RetrievalError::Vector(e.to_string()))?;
            f.write_all(&meta_bytes)
                .map_err(|e| RetrievalError::Vector(e.to_string()))?;
            f.sync_all()
                .map_err(|e| RetrievalError::Vector(e.to_string()))?;
        }

        fs::rename(&stage_idx, index_path).map_err(|e| RetrievalError::Vector(e.to_string()))?;
        fs::rename(&stage_meta, &meta_path).map_err(|e| RetrievalError::Vector(e.to_string()))?;
        Ok(())
    }

    /// Loads an existing USearch index and checks its [`EmbeddingSpaceId`].
    pub fn load(index_path: &Path, expected_space: &EmbeddingSpaceId) -> Result<Self, RetrievalError> {
        let meta_path = index_path.with_extension("meta.json");
        let raw_meta =
            fs::read(&meta_path).map_err(|e| RetrievalError::Vector(format!("read meta: {e}")))?;
        let meta: SidecarMeta =
            serde_json::from_slice(&raw_meta).map_err(|e| RetrievalError::Vector(e.to_string()))?;
        if meta.space.space_key() != expected_space.space_key() {
            return Err(RetrievalError::IncompatibleVectorSpace {
                expected: expected_space.space_key(),
                found: meta.space.space_key(),
            });
        }
        if meta.space.metric != "cosine" {
            return Err(RetrievalError::Vector(format!(
                "unsupported vector metric '{}'; only 'cosine' is supported",
                meta.space.metric
            )));
        }
        if let Some(ref expected_sha) = meta.index_sha256 {
            let idx_bytes =
                fs::read(index_path).map_err(|e| RetrievalError::Vector(e.to_string()))?;
            let actual_sha = sha256_hex(&idx_bytes);
            if &actual_sha != expected_sha {
                return Err(RetrievalError::Vector(format!(
                    "vector index checksum mismatch: expected {expected_sha}, got {actual_sha}"
                )));
            }
        }
        let opts = IndexOptions {
            dimensions: meta.space.dim,
            metric: MetricKind::Cos,
            quantization: ScalarKind::F32,
            connectivity: 16,
            expansion_add: 128,
            expansion_search: 64,
            multi: false,
        };
        let index = Index::new(&opts).map_err(|e| RetrievalError::Vector(e.to_string()))?;
        let index_path_str = index_path
            .to_str()
            .ok_or_else(|| RetrievalError::Vector("non-UTF-8 vector index path".into()))?;
        index
            .load(index_path_str)
            .map_err(|e| RetrievalError::Vector(e.to_string()))?;

        let mut key_to_record = HashMap::new();
        let mut record_to_key = HashMap::new();
        let mut max_key = 0u64;
        for (k, kind, id) in meta.key_to_record {
            max_key = max_key.max(k);
            record_to_key.insert(format!("{kind}:{id}"), k);
            key_to_record.insert(k, (kind, id));
        }
        Ok(Self {
            space: meta.space,
            index,
            next_key: max_key + 1,
            key_to_record,
            record_to_key,
        })
    }
}

/// Atomically rebuilds a versioned [`VectorIndex`] from active authoritative SQLite records.
pub fn rebuild_vector_index_atomic(
    store: &SoulStore,
    embedder: &dyn EmbeddingProvider,
    index_path: &Path,
) -> Result<VectorIndex, RetrievalError> {
    if matches!(embedder.mode(), EmbeddingMode::LexicalOnly { .. }) || embedder.space_id().dim == 0
    {
        return Err(RetrievalError::Vector(
            "cannot rebuild vector index with LexicalOnly or zero-dimension embedder".into(),
        ));
    }
    let mut fresh = VectorIndex::new(embedder.space_id().clone())?;

    let mut mem_stmt = store.conn().prepare(
        "SELECT m.id, m.text_content FROM memory_items m
         WHERE m.superseded_by IS NULL AND m.visibility = 'visible'
           AND NOT EXISTS (SELECT 1 FROM forget_manifest f WHERE f.target_key = m.id OR f.target_key = m.source_id)
           AND NOT EXISTS (
               SELECT 1 FROM documents d JOIN forget_manifest f
                 ON f.target_key = d.doc_id OR f.target_key = d.source_path
               WHERE d.doc_id = m.source_id
           )",
    )?;
    let mem_rows: Vec<(String, String)> = mem_stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<Vec<_>, _>>()?;
    drop(mem_stmt);

    if !mem_rows.is_empty() {
        let texts: Vec<&str> = mem_rows.iter().map(|(_, t)| t.as_str()).collect();
        match embedder.embed_documents(&texts) {
            Ok(vecs) => {
                for ((id, _), vec) in mem_rows.iter().zip(vecs.iter()) {
                    fresh.upsert(embedder.space_id(), "memory", id, vec)?;
                }
            }
            Err(EmbedError::TokenLimitExceeded { .. }) => {
                for (id, text) in &mem_rows {
                    match embedder.embed_documents(&[text.as_str()]) {
                        Ok(vecs) if !vecs.is_empty() => {
                            fresh.upsert(embedder.space_id(), "memory", id, &vecs[0])?;
                        }
                        Err(EmbedError::TokenLimitExceeded { .. }) => continue,
                        Err(e) => return Err(RetrievalError::Embed(e)),
                        Ok(_) => {}
                    }
                }
            }
            Err(e) => return Err(RetrievalError::Embed(e)),
        }
    }

    let mut chunk_stmt = store.conn().prepare(
        "SELECT c.chunk_id, c.text_content
         FROM document_chunks c
         JOIN documents d ON d.doc_id = c.doc_id AND d.current_version = c.doc_version
         WHERE NOT EXISTS (SELECT 1 FROM forget_manifest f WHERE f.target_key = d.doc_id OR f.target_key = d.source_path)",
    )?;
    let chunk_rows: Vec<(String, String)> = chunk_stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<Vec<_>, _>>()?;
    drop(chunk_stmt);

    if !chunk_rows.is_empty() {
        let texts: Vec<&str> = chunk_rows.iter().map(|(_, t)| t.as_str()).collect();
        let vecs = embedder.embed_documents(&texts)?;
        for ((cid, _), vec) in chunk_rows.iter().zip(vecs.iter()) {
            fresh.upsert(embedder.space_id(), "chunk", cid, vec)?;
        }
    }

    fresh.save_atomic(index_path)?;
    store.set_meta("vector_space_key", &embedder.space_id().space_key())?;
    store.set_meta("vector_indexed_count", &fresh.len().to_string())?;
    Ok(fresh)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}
