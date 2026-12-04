//! Hybrid FTS5 BM25 + versioned USearch vector retrieval with Reciprocal Rank Fusion (RRF).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

use crate::embeddings::{EmbedError, EmbeddingMode, EmbeddingProvider, EmbeddingSpaceId};
use crate::memory::MemoryScope;
use crate::storage::{build_fts5_match_query, SoulStore, StorageError};

#[derive(Debug)]
pub enum RetrievalError {
    Storage(StorageError),
    Embed(EmbedError),
    Vector(String),
    IncompatibleVectorSpace { expected: String, found: String },
}

impl std::fmt::Display for RetrievalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RetrievalError::Storage(e) => write!(f, "retrieval storage error: {e}"),
            RetrievalError::Embed(e) => write!(f, "retrieval embedding error: {e}"),
            RetrievalError::Vector(msg) => write!(f, "USearch vector error: {msg}"),
            RetrievalError::IncompatibleVectorSpace { expected, found } => write!(
                f,
                "incompatible vector space: expected '{expected}', found '{found}'"
            ),
        }
    }
}

impl std::error::Error for RetrievalError {}

impl From<StorageError> for RetrievalError {
    fn from(value: StorageError) -> Self {
        RetrievalError::Storage(value)
    }
}

impl From<rusqlite::Error> for RetrievalError {
    fn from(value: rusqlite::Error) -> Self {
        RetrievalError::Storage(StorageError::Sql(value))
    }
}

impl From<EmbedError> for RetrievalError {
    fn from(value: EmbedError) -> Self {
        RetrievalError::Embed(value)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SidecarMeta {
    space: EmbeddingSpaceId,
    key_to_record: Vec<(u64, String, String)>, // (usearch_key, record_kind: "memory"|"chunk", record_id)
}

/// Versioned USearch HNSW index paired with its [`EmbeddingSpaceId`] and key map.
pub struct VectorIndex {
    space: EmbeddingSpaceId,
    index: Index,
    next_key: u64,
    key_to_record: HashMap<u64, (String, String)>,
    record_to_key: HashMap<String, u64>,
}

impl VectorIndex {
    /// Creates a fresh USearch cosine index strictly bound to `space`.
    pub fn new(space: EmbeddingSpaceId) -> Result<Self, RetrievalError> {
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

    /// Queries up to `k` nearest vectors, enforcing exact space equality.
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
        Ok(out)
    }

    /// Saves the USearch index + version sidecar atomically via staging files.
    pub fn save_atomic(&self, index_path: &Path) -> Result<(), RetrievalError> {
        if let Some(parent) = index_path.parent() {
            fs::create_dir_all(parent).map_err(|e| RetrievalError::Vector(e.to_string()))?;
        }
        let stage_idx = index_path.with_extension("usearch.stage");
        let stage_meta = index_path.with_extension("meta.json.stage");
        let meta_path = index_path.with_extension("meta.json");

        self.index
            .save(stage_idx.to_str().unwrap_or("index.usearch.stage"))
            .map_err(|e| RetrievalError::Vector(e.to_string()))?;

        let meta = SidecarMeta {
            space: self.space.clone(),
            key_to_record: self
                .key_to_record
                .iter()
                .map(|(&k, (kind, id))| (k, kind.clone(), id.clone()))
                .collect(),
        };
        let meta_bytes =
            serde_json::to_vec_pretty(&meta).map_err(|e| RetrievalError::Vector(e.to_string()))?;
        fs::write(&stage_meta, meta_bytes).map_err(|e| RetrievalError::Vector(e.to_string()))?;

        fs::rename(&stage_meta, &meta_path).map_err(|e| RetrievalError::Vector(e.to_string()))?;
        fs::rename(&stage_idx, index_path).map_err(|e| RetrievalError::Vector(e.to_string()))?;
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
        index
            .load(index_path.to_str().unwrap_or("index.usearch"))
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
    let mut fresh = VectorIndex::new(embedder.space_id().clone())?;

    let mut mem_stmt = store.conn().prepare(
        "SELECT id, text_content FROM memory_items
         WHERE superseded_by IS NULL AND visibility = 'visible'",
    )?;
    let mem_rows: Vec<(String, String)> = mem_stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<Vec<_>, _>>()?;
    drop(mem_stmt);

    if !mem_rows.is_empty() {
        let texts: Vec<&str> = mem_rows.iter().map(|(_, t)| t.as_str()).collect();
        let vecs = embedder.embed_documents(&texts)?;
        for ((id, _), vec) in mem_rows.iter().zip(vecs.iter()) {
            fresh.upsert(embedder.space_id(), "memory", id, vec)?;
        }
    }

    let mut chunk_stmt = store.conn().prepare(
        "SELECT c.chunk_id, c.text_content
         FROM document_chunks c
         JOIN documents d ON d.doc_id = c.doc_id AND d.current_version = c.doc_version",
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedEvidence {
    pub record_kind: String, // "memory" or "chunk"
    pub id: String,
    pub source_id: String,
    pub source_revision: String,
    pub locator: String,
    pub scope: String,
    pub verification_status: String,
    pub text: String,
    pub rrf_score: f64,
    pub lexical_rank: Option<usize>,
    pub vector_rank: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct RetrievalReport {
    pub mode: EmbeddingMode,
    pub lexical_hits: usize,
    pub vector_hits: usize,
    pub results: Vec<RetrievedEvidence>,
}

/// Scope filter applied BEFORE any candidate is returned or exposed.
#[derive(Debug, Clone)]
pub struct RetrievalFilter {
    pub allowed_scopes: Vec<MemoryScope>,
    pub max_candidates: usize,
    pub max_results: usize,
    pub max_per_source: usize,
}

impl Default for RetrievalFilter {
    fn default() -> Self {
        Self {
            allowed_scopes: vec![MemoryScope::Personal, MemoryScope::Operational],
            max_candidates: 32,
            max_results: 8,
            max_per_source: 3,
        }
    }
}

/// Hybrid FTS5 + USearch RRF retriever.
pub struct HybridRetriever;

impl HybridRetriever {
    pub fn search(
        store: &SoulStore,
        embedder: &dyn EmbeddingProvider,
        vector_index: Option<&VectorIndex>,
        query: &str,
        filter: &RetrievalFilter,
    ) -> Result<RetrievalReport, RetrievalError> {
        let mut lexical_order: Vec<(String, String)> = Vec::new();
        if let Some(fts_query) = build_fts5_match_query(query) {
            let mut mem_stmt = store.conn().prepare(
                "SELECT m.id, bm25(memory_fts) AS rank
                 FROM memory_fts
                 JOIN memory_items m ON m.id = memory_fts.id
                 WHERE memory_fts MATCH ?1
                   AND m.superseded_by IS NULL
                   AND m.visibility = 'visible'
                   AND NOT EXISTS (SELECT 1 FROM forget_manifest f WHERE f.target_key = m.id OR f.target_key = m.source_id)
                 ORDER BY rank ASC
                 LIMIT ?2",
            )?;
            let mem_ids = mem_stmt.query_map(
                params![fts_query, filter.max_candidates as i64],
                |r| Ok(("memory".to_string(), r.get::<_, String>(0)?, r.get::<_, f64>(1)?)),
            )?;
            let mut combined_lex = Vec::new();
            for row in mem_ids {
                combined_lex.push(row?);
            }

            let mut doc_stmt = store.conn().prepare(
                "SELECT c.chunk_id, bm25(doc_chunks_fts) AS rank
                 FROM doc_chunks_fts
                 JOIN document_chunks c ON c.chunk_id = doc_chunks_fts.chunk_id
                 JOIN documents d ON d.doc_id = c.doc_id AND d.current_version = c.doc_version
                 WHERE doc_chunks_fts MATCH ?1
                   AND NOT EXISTS (SELECT 1 FROM forget_manifest f WHERE f.target_key = d.doc_id OR f.target_key = d.source_path)
                 ORDER BY rank ASC
                 LIMIT ?2",
            )?;
            let doc_ids = doc_stmt.query_map(
                params![fts_query, filter.max_candidates as i64],
                |r| Ok(("chunk".to_string(), r.get::<_, String>(0)?, r.get::<_, f64>(1)?)),
            )?;
            for row in doc_ids {
                combined_lex.push(row?);
            }
            // SQLite FTS5 BM25 is negative (more negative = better match).
            combined_lex.sort_by(|a, b| a.2.total_cmp(&b.2));
            for (kind, id, _) in combined_lex.into_iter().take(filter.max_candidates) {
                lexical_order.push((kind, id));
            }
        }

        let mut vector_order: Vec<(String, String)> = Vec::new();
        let mode = embedder.mode();
        if !matches!(mode, EmbeddingMode::LexicalOnly { .. }) {
            if let Some(vidx) = vector_index {
                let qvec = embedder.embed_query(query)?;
                let overfetch = (filter.max_candidates * 4).clamp(16, 256);
                for (kind, id, _sim) in vidx.search(embedder.space_id(), &qvec, overfetch)? {
                    vector_order.push((kind, id));
                }
            }
        }

        // Reciprocal Rank Fusion (k = 60) — never mix raw BM25 and cosine magnitudes.
        const RRF_K: f64 = 60.0;
        let mut rrf_map: HashMap<(String, String), (f64, Option<usize>, Option<usize>)> =
            HashMap::new();
        for (rank, key) in lexical_order.iter().enumerate() {
            let entry = rrf_map.entry(key.clone()).or_insert((0.0, None, None));
            entry.0 += 1.0 / (RRF_K + (rank as f64) + 1.0);
            entry.1 = Some(rank + 1);
        }
        for (rank, key) in vector_order.iter().enumerate() {
            let entry = rrf_map.entry(key.clone()).or_insert((0.0, None, None));
            entry.0 += 1.0 / (RRF_K + (rank as f64) + 1.0);
            entry.2 = Some(rank + 1);
        }

        let mut ranked: Vec<((String, String), f64, Option<usize>, Option<usize>)> = rrf_map
            .into_iter()
            .map(|(k, (score, lr, vr))| (k, score, lr, vr))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut results = Vec::new();
        let mut per_source_counts: HashMap<String, usize> = HashMap::new();
        let mut seen_hashes: HashSet<String> = HashSet::new();

        for ((kind, id), rrf_score, lexical_rank, vector_rank) in ranked {
            if results.len() >= filter.max_results {
                break;
            }
            let Some(ev) = load_authorized_record(
                store,
                &kind,
                &id,
                &filter.allowed_scopes,
                rrf_score,
                lexical_rank,
                vector_rank,
            )?
            else {
                continue;
            };
            let dedup_key = format!("{}::{}", ev.source_id, ev.text);
            if seen_hashes.contains(&dedup_key) {
                continue;
            }
            let count = per_source_counts.entry(ev.source_id.clone()).or_insert(0);
            if *count >= filter.max_per_source {
                continue;
            }
            *count += 1;
            seen_hashes.insert(dedup_key);
            results.push(ev);
        }

        Ok(RetrievalReport {
            mode,
            lexical_hits: lexical_order.len(),
            vector_hits: vector_order.len(),
            results,
        })
    }
}

fn scope_allowed(allowed: &[MemoryScope], scope: &str, project: &str) -> bool {
    allowed.iter().any(|s| match s {
        MemoryScope::Personal => scope == "personal",
        MemoryScope::Operational => scope == "operational",
        MemoryScope::NvsrFiction => scope == "nvsr_fiction",
        MemoryScope::Project(p) => scope == "project" && p == project,
    })
}

fn load_authorized_record(
    store: &SoulStore,
    kind: &str,
    id: &str,
    allowed_scopes: &[MemoryScope],
    rrf_score: f64,
    lexical_rank: Option<usize>,
    vector_rank: Option<usize>,
) -> Result<Option<RetrievedEvidence>, RetrievalError> {
    if kind == "memory" {
        let row = store
            .conn()
            .query_row(
                "SELECT id, source_id, source_revision, scope, project, verification_status, text_content
                 FROM memory_items
                 WHERE id = ?1 AND superseded_by IS NULL AND visibility = 'visible'
                   AND NOT EXISTS (SELECT 1 FROM forget_manifest f WHERE f.target_key = id OR f.target_key = source_id)",
                params![id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, String>(6)?,
                    ))
                },
            )
            .optional()?;
        let Some((rid, source_id, rev, scope, project, vstatus, text)) = row else {
            return Ok(None);
        };
        if !scope_allowed(allowed_scopes, &scope, &project) {
            return Ok(None);
        }
        let scope_label = if project.is_empty() {
            scope
        } else {
            format!("{scope}:{project}")
        };
        return Ok(Some(RetrievedEvidence {
            record_kind: "memory".to_string(),
            id: rid,
            source_id,
            source_revision: rev,
            locator: "memory_record".to_string(),
            scope: scope_label,
            verification_status: vstatus,
            text,
            rrf_score,
            lexical_rank,
            vector_rank,
        }));
    }

    if kind == "chunk" {
        // Document chunks belong to operational/library-readable scope unless forgotten.
        if !allowed_scopes
            .iter()
            .any(|s| matches!(s, MemoryScope::Personal | MemoryScope::Operational | MemoryScope::Project(_)))
        {
            return Ok(None);
        }
        let row = store
            .conn()
            .query_row(
                "SELECT c.chunk_id, d.doc_id, CAST(c.doc_version AS TEXT), c.locator_json, c.text_content
                 FROM document_chunks c
                 JOIN documents d ON d.doc_id = c.doc_id AND d.current_version = c.doc_version
                 WHERE c.chunk_id = ?1
                   AND NOT EXISTS (SELECT 1 FROM forget_manifest f WHERE f.target_key = d.doc_id OR f.target_key = d.source_path)",
                params![id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                    ))
                },
            )
            .optional()?;
        let Some((cid, doc_id, rev, locator, text)) = row else {
            return Ok(None);
        };
        return Ok(Some(RetrievedEvidence {
            record_kind: "chunk".to_string(),
            id: cid,
            source_id: doc_id,
            source_revision: rev,
            locator,
            scope: "library".to_string(),
            verification_status: "document_excerpt".to_string(),
            text,
            rrf_score,
            lexical_rank,
            vector_rank,
        }));
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::{LexicalOnlyProvider, TestVectorEmbedder};
    use crate::memory::{LongTermMemory, MemoryRecord, SourceKind};

    fn make_mem(id: &str, scope: MemoryScope, text: &str) -> MemoryRecord {
        MemoryRecord {
            id: id.into(),
            source_kind: SourceKind::UserAssertion,
            source_id: id.into(),
            source_revision: "1".into(),
            content_hash: MemoryRecord::compute_content_hash(text),
            scope,
            observed_at: 100,
            valid_from: 100,
            valid_until: None,
            verification_status: "user_stated".into(),
            superseded_by: None,
            confidence_hint: 0.9,
            visibility: "visible".into(),
            text_content: text.into(),
            unavailable_at_source: false,
        }
    }

    #[test]
    fn usearch_space_versioning_and_scope_isolation_and_atomic_rebuild() {
        let mut store = SoulStore::open_in_memory().unwrap();
        let personal = make_mem(
            "mem_rtx",
            MemoryScope::Personal,
            "David's workstation BEATRICE uses an RTX 5060 Ti 16 GB GPU and Ryzen 9 5900X.",
        );
        let fiction = make_mem(
            "mem_nvsr",
            MemoryScope::NvsrFiction,
            "In NVSR fiction, Beatrice runs a fictional clockwork GPU.",
        );
        LongTermMemory::upsert_item(&mut store, &personal, 64, false).unwrap();
        LongTermMemory::upsert_item(&mut store, &fiction, 64, false).unwrap();

        let embedder = TestVectorEmbedder::new(64, "v1", "chk1");
        let tmp = std::env::temp_dir().join(format!(
            "clara_soul_vec_{}.usearch",
            std::process::id()
        ));
        let idx = rebuild_vector_index_atomic(&store, &embedder, &tmp).unwrap();
        assert_eq!(idx.len(), 2);

        // Incompatible vector space must be rejected cleanly
        let other_space = TestVectorEmbedder::new(64, "v2", "chk1");
        assert!(matches!(
            VectorIndex::load(&tmp, other_space.space_id()).err().unwrap(),
            RetrievalError::IncompatibleVectorSpace { .. }
        ));

        // Hybrid RRF retrieval filters out NVSR fiction when only Personal is allowed
        let report = HybridRetriever::search(
            &store,
            &embedder,
            Some(&idx),
            "RTX 5060 Ti GPU",
            &RetrievalFilter::default(),
        )
        .unwrap();
        assert_eq!(report.results.len(), 1);
        assert_eq!(report.results[0].id, "mem_rtx");

        // Lexical-only mode returns honest EmbeddingMode::LexicalOnly and still finds FTS5 match
        let lex = LexicalOnlyProvider::new("weights not provisioned", "chk1");
        let lex_rep = HybridRetriever::search(
            &store,
            &lex,
            None,
            "RTX 5060",
            &RetrievalFilter::default(),
        )
        .unwrap();
        assert!(matches!(lex_rep.mode, EmbeddingMode::LexicalOnly { .. }));
        assert_eq!(lex_rep.vector_hits, 0);
        assert_eq!(lex_rep.results[0].id, "mem_rtx");

        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(tmp.with_extension("meta.json"));
    }

    fn assert_index_maps_consistent(idx: &VectorIndex) {
        assert_eq!(idx.key_to_record.len(), idx.record_to_key.len());
        for (&key, (kind, id)) in &idx.key_to_record {
            let composite = format!("{kind}:{id}");
            assert_eq!(idx.record_to_key.get(&composite), Some(&key));
        }
    }

    #[test]
    fn vector_index_remove_and_sync_record_keep_maps_consistent() {
        let space = EmbeddingSpaceId::http_neural(
            "http_ollama",
            "nomic-embed-text",
            "v1",
            4,
            "cosine",
            true,
            "tok1",
            "chk1",
        );
        let wrong_space = EmbeddingSpaceId::http_neural(
            "http_ollama",
            "nomic-embed-text",
            "v2",
            4,
            "cosine",
            true,
            "tok1",
            "chk1",
        );

        let mut idx = VectorIndex::new(space.clone()).unwrap();
        assert_index_maps_consistent(&idx);

        // Removing missing record returns false cleanly
        assert!(!idx.remove("memory", "missing").unwrap());
        assert!(idx.is_empty());

        // Insert initial records via upsert and sync_record
        idx.upsert(&space, "memory", "m1", &[1.0, 0.0, 0.0, 0.0])
            .unwrap();
        idx.sync_record(&space, "chunk", "c1", Some(&[0.0, 1.0, 0.0, 0.0]))
            .unwrap();
        assert_eq!(idx.len(), 2);
        assert_index_maps_consistent(&idx);

        // Update existing record via sync_record(Some)
        idx.sync_record(&space, "chunk", "c1", Some(&[0.0, 0.0, 1.0, 0.0]))
            .unwrap();
        assert_eq!(idx.len(), 2);
        assert_index_maps_consistent(&idx);

        let hits_z = idx.search(&space, &[0.0, 0.0, 1.0, 0.0], 2).unwrap();
        assert_eq!(hits_z[0].0, "chunk");
        assert_eq!(hits_z[0].1, "c1");
        assert!(hits_z[0].2 > 0.99);

        // Remove m1 explicitly
        assert!(idx.remove("memory", "m1").unwrap());
        assert!(!idx.remove("memory", "m1").unwrap());
        assert_eq!(idx.len(), 1);
        assert_index_maps_consistent(&idx);

        let hits_x = idx.search(&space, &[1.0, 0.0, 0.0, 0.0], 4).unwrap();
        assert_eq!(hits_x.len(), 1);
        assert_eq!(hits_x[0].1, "c1");

        // Reject incompatible space on sync_record even when vector is None
        assert!(matches!(
            idx.sync_record(&wrong_space, "chunk", "c1", None),
            Err(RetrievalError::IncompatibleVectorSpace { .. })
        ));
        assert_eq!(idx.len(), 1);
        assert_index_maps_consistent(&idx);

        // Reject wrong dimension on sync_record without mutating existing record
        assert!(matches!(
            idx.sync_record(&space, "chunk", "c1", Some(&[1.0, 0.0])),
            Err(RetrievalError::Embed(EmbedError::DimensionMismatch {
                expected: 4,
                actual: 2
            }))
        ));
        assert_eq!(idx.len(), 1);
        assert_index_maps_consistent(&idx);

        // Add m2 and remove c1 via sync_record(None)
        idx.sync_record(&space, "memory", "m2", Some(&[0.0, 0.0, 0.0, 1.0]))
            .unwrap();
        idx.sync_record(&space, "chunk", "c1", None).unwrap();
        // Idempotent second deletion via sync_record(None)
        idx.sync_record(&space, "chunk", "c1", None).unwrap();
        assert_eq!(idx.len(), 1);
        assert_index_maps_consistent(&idx);

        // Save and reload after removals/updates preserves exact map consistency
        let tmp = std::env::temp_dir().join(format!(
            "clara_soul_sync_{}.usearch",
            std::process::id()
        ));
        idx.save_atomic(&tmp).unwrap();
        let loaded = VectorIndex::load(&tmp, &space).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_index_maps_consistent(&loaded);
        let loaded_hits = loaded.search(&space, &[0.0, 0.0, 0.0, 1.0], 2).unwrap();
        assert_eq!(loaded_hits.len(), 1);
        assert_eq!(loaded_hits[0].0, "memory");
        assert_eq!(loaded_hits[0].1, "m2");

        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(tmp.with_extension("meta.json"));
    }
}
