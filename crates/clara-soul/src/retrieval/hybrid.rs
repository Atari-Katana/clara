use std::collections::{HashMap, HashSet};

use rusqlite::types::Value as SqlValue;
use rusqlite::{params, params_from_iter, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::embeddings::{EmbeddingMode, EmbeddingProvider};
use crate::memory::MemoryScope;
use crate::storage::{build_fts5_match_query, SoulStore};

use super::{RetrievalError, VectorIndex};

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
        let _span = tracing::info_span!(
            target: "clara_soul::retrieval",
            "retrieval.hybrid_search",
            max_results = filter.max_results
        )
        .entered();
        let mode = embedder.mode();
        if filter.allowed_scopes.is_empty()
            || filter.max_candidates == 0
            || filter.max_results == 0
            || filter.max_per_source == 0
        {
            return Ok(RetrievalReport {
                mode,
                lexical_hits: 0,
                vector_hits: 0,
                results: Vec::new(),
            });
        }

        let max_candidates_i64 = i64::try_from(filter.max_candidates).unwrap_or(i64::MAX);
        let mut lexical_order: Vec<(String, String)> = Vec::new();
        if let Some(fts_query) = build_fts5_match_query(query) {
            let mut combined_lex = Vec::new();
            let (scope_sql, scope_params) = build_memory_scope_clause(&filter.allowed_scopes, 3);
            let mem_sql = format!(
                "SELECT m.id, bm25(memory_fts) AS rank
                 FROM memory_fts
                 JOIN memory_items m ON m.id = memory_fts.id
                 WHERE memory_fts MATCH ?1
                   AND m.superseded_by IS NULL
                   AND m.visibility = 'visible'
                   AND ({scope_sql})
                   AND NOT EXISTS (SELECT 1 FROM forget_manifest f WHERE f.target_key = m.id OR f.target_key = m.source_id)
                   AND NOT EXISTS (
                       SELECT 1 FROM documents d JOIN forget_manifest f
                         ON f.target_key = d.doc_id OR f.target_key = d.source_path
                       WHERE d.doc_id = m.source_id
                   )
                 ORDER BY rank ASC, m.id ASC
                 LIMIT ?2"
            );
            let mut mem_params: Vec<SqlValue> = Vec::with_capacity(2 + scope_params.len());
            mem_params.push(SqlValue::Text(fts_query.clone()));
            mem_params.push(SqlValue::Integer(max_candidates_i64));
            mem_params.extend(scope_params);
            let mut mem_stmt = store.conn().prepare(&mem_sql)?;
            let mem_ids = mem_stmt.query_map(params_from_iter(mem_params), |r| {
                Ok(("memory".to_string(), r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
            })?;
            for row in mem_ids {
                combined_lex.push(row?);
            }

            if chunks_allowed(&filter.allowed_scopes) {
                let mut doc_stmt = store.conn().prepare(
                    "SELECT c.chunk_id, bm25(doc_chunks_fts) AS rank
                     FROM doc_chunks_fts
                     JOIN document_chunks c ON c.chunk_id = doc_chunks_fts.chunk_id
                     JOIN documents d ON d.doc_id = c.doc_id AND d.current_version = c.doc_version
                     WHERE doc_chunks_fts MATCH ?1
                       AND NOT EXISTS (SELECT 1 FROM forget_manifest f WHERE f.target_key = d.doc_id OR f.target_key = d.source_path)
                     ORDER BY rank ASC, c.chunk_id ASC
                     LIMIT ?2",
                )?;
                let doc_ids = doc_stmt.query_map(
                    params![fts_query, max_candidates_i64],
                    |r| Ok(("chunk".to_string(), r.get::<_, String>(0)?, r.get::<_, f64>(1)?)),
                )?;
                for row in doc_ids {
                    combined_lex.push(row?);
                }
            }
            // SQLite FTS5 BM25 is negative (more negative = better match).
            combined_lex.sort_by(|a, b| {
                a.2.total_cmp(&b.2)
                    .then_with(|| a.0.cmp(&b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            for (kind, id, _) in combined_lex.into_iter().take(filter.max_candidates) {
                lexical_order.push((kind, id));
            }
        }

        let mut vector_order: Vec<(String, String)> = Vec::new();
        let mut authorized_cache: HashMap<(String, String), RetrievedEvidence> = HashMap::new();
        if !matches!(mode, EmbeddingMode::LexicalOnly { .. }) {
            if let Some(vidx) = vector_index {
                if vidx.space().space_key() != embedder.space_id().space_key() {
                    return Err(RetrievalError::IncompatibleVectorSpace {
                        expected: vidx.space().space_key(),
                        found: embedder.space_id().space_key(),
                    });
                }
                let qvec = embedder.embed_query(query)?;
                let overfetch = filter
                    .max_candidates
                    .saturating_mul(4)
                    .clamp(16, filter.max_candidates.max(256));
                for (kind, id, _sim) in vidx.search(embedder.space_id(), &qvec, overfetch)? {
                    if vector_order.len() >= filter.max_candidates {
                        break;
                    }
                    if let Some(ev) = load_authorized_record(
                        store,
                        &kind,
                        &id,
                        &filter.allowed_scopes,
                        0.0,
                        None,
                        None,
                    )? {
                        authorized_cache.insert((kind.clone(), id.clone()), ev);
                        vector_order.push((kind, id));
                    }
                }
            }
        }

        // Reciprocal Rank Fusion (k = 60) — never mix raw BM25 and cosine magnitudes.
        const RRF_K: f64 = 60.0;
        type RrfEntry = (f64, Option<usize>, Option<usize>);
        type RankedEntry = ((String, String), f64, Option<usize>, Option<usize>);
        let mut rrf_map: HashMap<(String, String), RrfEntry> = HashMap::new();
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

        let mut ranked: Vec<RankedEntry> = rrf_map
            .into_iter()
            .map(|(k, (score, lr, vr))| (k, score, lr, vr))
            .collect();
        ranked.sort_by(|a, b| {
            let best_a = a.2.into_iter().chain(a.3).min().unwrap_or(usize::MAX);
            let best_b = b.2.into_iter().chain(b.3).min().unwrap_or(usize::MAX);
            b.1.total_cmp(&a.1)
                .then_with(|| best_a.cmp(&best_b))
                .then_with(|| a.2.unwrap_or(usize::MAX).cmp(&b.2.unwrap_or(usize::MAX)))
                .then_with(|| a.3.unwrap_or(usize::MAX).cmp(&b.3.unwrap_or(usize::MAX)))
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut results = Vec::new();
        let mut per_source_counts: HashMap<String, usize> = HashMap::new();
        let mut seen_hashes: HashSet<(String, String)> = HashSet::new();

        for ((kind, id), rrf_score, lexical_rank, vector_rank) in ranked {
            if results.len() >= filter.max_results {
                break;
            }
            let ev = if let Some(mut cached) = authorized_cache.remove(&(kind.clone(), id.clone()))
            {
                cached.rrf_score = rrf_score;
                cached.lexical_rank = lexical_rank;
                cached.vector_rank = vector_rank;
                cached
            } else {
                let Some(loaded) = load_authorized_record(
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
                loaded
            };
            let dedup_key = (ev.source_id.clone(), ev.text.clone());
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

fn chunks_allowed(allowed_scopes: &[MemoryScope]) -> bool {
    allowed_scopes.iter().any(|s| {
        matches!(
            s,
            MemoryScope::Personal | MemoryScope::Operational | MemoryScope::Project(_)
        )
    })
}

fn build_memory_scope_clause(
    allowed_scopes: &[MemoryScope],
    start_param_idx: usize,
) -> (String, Vec<SqlValue>) {
    let mut clauses = Vec::new();
    let mut params = Vec::new();
    let mut seen_personal = false;
    let mut seen_operational = false;
    let mut seen_nvsr = false;
    let mut seen_projects = HashSet::new();

    for scope in allowed_scopes {
        match scope {
            MemoryScope::Personal if !seen_personal => {
                seen_personal = true;
                clauses.push("m.scope = 'personal'".to_string());
            }
            MemoryScope::Operational if !seen_operational => {
                seen_operational = true;
                clauses.push("m.scope = 'operational'".to_string());
            }
            MemoryScope::NvsrFiction if !seen_nvsr => {
                seen_nvsr = true;
                clauses.push("m.scope = 'nvsr_fiction'".to_string());
            }
            MemoryScope::Project(p) if seen_projects.insert(p.as_str()) => {
                let idx = start_param_idx + params.len();
                clauses.push(format!("(m.scope = 'project' AND m.project = ?{idx})"));
                params.push(SqlValue::Text(p.clone()));
            }
            _ => {}
        }
    }

    (clauses.join(" OR "), params)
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
                   AND NOT EXISTS (SELECT 1 FROM forget_manifest f WHERE f.target_key = id OR f.target_key = source_id)
                   AND NOT EXISTS (
                       SELECT 1 FROM documents d JOIN forget_manifest f
                         ON f.target_key = d.doc_id OR f.target_key = d.source_path
                       WHERE d.doc_id = memory_items.source_id
                   )",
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
        if !chunks_allowed(allowed_scopes) {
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
