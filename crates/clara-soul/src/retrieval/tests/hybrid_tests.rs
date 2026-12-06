use std::collections::HashMap;
use std::fs;

use crate::embeddings::{EmbedError, EmbeddingMode, EmbeddingProvider, EmbeddingSpaceId, TestVectorEmbedder};
use crate::memory::{LongTermMemory, MemoryScope};
use crate::storage::SoulStore;

use super::super::*;
use super::{make_mem, TempIndexGuard};

#[derive(Clone)]
struct ScriptedEmbedder {
    space: EmbeddingSpaceId,
    docs: HashMap<String, Vec<f32>>,
    query_vec: Vec<f32>,
}

impl EmbeddingProvider for ScriptedEmbedder {
    fn space_id(&self) -> &EmbeddingSpaceId {
        &self.space
    }

    fn mode(&self) -> EmbeddingMode {
        EmbeddingMode::TestNeuralOnly
    }

    fn embed_query(&self, _query: &str) -> Result<Vec<f32>, EmbedError> {
        Ok(self.query_vec.clone())
    }

    fn embed_documents(&self, docs: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        Ok(docs
            .iter()
            .map(|d| {
                self.docs
                    .get(*d)
                    .cloned()
                    .unwrap_or_else(|| vec![1.0, 0.0, 0.0, 0.0])
            })
            .collect())
    }
}

#[test]
fn hybrid_retriever_filters_scope_before_limit_and_handles_degenerate_filters() {
    let mut store = SoulStore::open_in_memory().unwrap();

    // Seed 10 NVSR fiction items (> max_candidates=4) that strongly match "beatrice quantum core".
    for i in 0..10 {
        let text = "beatrice quantum core";
        let rec = make_mem(&format!("nvsr_{i:02}"), MemoryScope::NvsrFiction, text);
        LongTermMemory::upsert_item(&mut store, &rec, 64, false).unwrap();
    }
    // Seed 2 Personal items with weaker BM25 term density, plus two Project scopes and a library doc.
    let p1 = make_mem(
        "pers_01",
        MemoryScope::Personal,
        "Archive log discussing beatrice architecture and quantum core subsystem notes.",
    );
    let p2 = make_mem(
        "pers_02",
        MemoryScope::Personal,
        "Secondary note referencing beatrice quantum hardware core allocation.",
    );
    let proj_a = make_mem(
        "proj_a_01",
        MemoryScope::Project("alpha".into()),
        "Alpha project uses beatrice quantum core.",
    );
    let proj_b = make_mem(
        "proj_b_01",
        MemoryScope::Project("beta".into()),
        "Beta project uses beatrice quantum core.",
    );
    for rec in [&p1, &p2, &proj_a, &proj_b] {
        LongTermMemory::upsert_item(&mut store, rec, 64, false).unwrap();
    }
    store
        .conn()
        .execute(
            "INSERT INTO documents(doc_id, source_path, format, current_version, content_hash, status, extractor_version, warnings, available_at_source, updated_at)
             VALUES ('doc_lib', '/tmp/lib.md', 'markdown', 1, 'h1', 'ok', 'v1', '', 1, 100)",
            [],
        )
        .unwrap();
    store
        .conn()
        .execute(
            "INSERT INTO document_chunks(chunk_id, doc_id, doc_version, chunk_index, locator_json, char_start, char_end, text_content, content_hash)
             VALUES ('chunk_lib_1', 'doc_lib', 1, 0, '{}', 0, 29, 'Library beatrice quantum core', 'ch1')",
            [],
        )
        .unwrap();
    store
        .conn()
        .execute(
            "INSERT INTO doc_chunks_fts(chunk_id, text_content) VALUES ('chunk_lib_1', 'Library beatrice quantum core')",
            [],
        )
        .unwrap();

    let embedder = TestVectorEmbedder::new(64, "v1", "chk1");
    let tmp = std::env::temp_dir().join(format!(
        "clara_scope_sat_{}.usearch",
        std::process::id()
    ));
    let _guard = TempIndexGuard(tmp.clone());
    let vidx = rebuild_vector_index_atomic(&store, &embedder, &tmp).unwrap();

    // With max_candidates = 4, NVSR fiction must NOT starve Personal memories or inflate hit counts.
    let pers_filter = RetrievalFilter {
        allowed_scopes: vec![MemoryScope::Personal],
        max_candidates: 4,
        max_results: 8,
        max_per_source: 3,
    };
    let pers_rep = HybridRetriever::search(
        &store,
        &embedder,
        Some(&vidx),
        "beatrice quantum core",
        &pers_filter,
    )
    .unwrap();
    let pers_ids: Vec<&str> = pers_rep.results.iter().map(|r| r.id.as_str()).collect();
    assert!(pers_ids.contains(&"pers_01"));
    assert!(pers_ids.contains(&"pers_02"));
    assert!(!pers_ids.iter().any(|id| id.starts_with("nvsr_")));
    assert!(!pers_ids.iter().any(|id| id.starts_with("proj_")));
    assert_eq!(pers_rep.lexical_hits, 3); // pers_01, pers_02, chunk_lib_1
    assert_eq!(pers_rep.vector_hits, 3);

    // Project("alpha") excludes Project("beta"), Personal, and NvsrFiction, while allowing chunks.
    let proj_filter = RetrievalFilter {
        allowed_scopes: vec![MemoryScope::Project("alpha".into())],
        max_candidates: 8,
        max_results: 8,
        max_per_source: 3,
    };
    let proj_rep = HybridRetriever::search(
        &store,
        &embedder,
        Some(&vidx),
        "beatrice quantum core",
        &proj_filter,
    )
    .unwrap();
    let proj_ids: Vec<&str> = proj_rep.results.iter().map(|r| r.id.as_str()).collect();
    assert!(proj_ids.contains(&"proj_a_01"));
    assert!(proj_ids.contains(&"chunk_lib_1"));
    assert!(!proj_ids.contains(&"proj_b_01"));
    assert!(!proj_ids.contains(&"pers_01"));

    // NvsrFiction-only scope excludes library document chunks.
    let nvsr_filter = RetrievalFilter {
        allowed_scopes: vec![MemoryScope::NvsrFiction],
        max_candidates: 4,
        max_results: 8,
        max_per_source: 3,
    };
    let nvsr_rep = HybridRetriever::search(
        &store,
        &embedder,
        Some(&vidx),
        "beatrice quantum core",
        &nvsr_filter,
    )
    .unwrap();
    assert_eq!(nvsr_rep.lexical_hits, 4);
    assert_eq!(nvsr_rep.vector_hits, 4);
    assert_eq!(nvsr_rep.results.len(), 4);
    assert!(nvsr_rep
        .results
        .iter()
        .all(|r| r.record_kind == "memory" && r.scope == "nvsr_fiction"));

    // Degenerate filters short-circuit with zero hits and zero results.
    for bad_filter in [
        RetrievalFilter {
            allowed_scopes: Vec::new(),
            ..RetrievalFilter::default()
        },
        RetrievalFilter {
            max_candidates: 0,
            ..RetrievalFilter::default()
        },
        RetrievalFilter {
            max_results: 0,
            ..RetrievalFilter::default()
        },
        RetrievalFilter {
            max_per_source: 0,
            ..RetrievalFilter::default()
        },
    ] {
        let empty_rep = HybridRetriever::search(
            &store,
            &embedder,
            Some(&vidx),
            "beatrice quantum core",
            &bad_filter,
        )
        .unwrap();
        assert!(empty_rep.results.is_empty());
        assert_eq!(empty_rep.lexical_hits, 0);
        assert_eq!(empty_rep.vector_hits, 0);
    }
}

#[test]
fn hybrid_retriever_deterministic_rrf_tie_break_dedup_and_rebuild_forget() {
    let mut store = SoulStore::open_in_memory().unwrap();
    // Construct two records that tie on RRF:
    // m_lex1_vec2: lexical rank 1 (contains "alpha" twice) and vector rank 2
    // m_lex2_vec1: lexical rank 2 (contains "alpha" once) and vector rank 1
    let m1_text = "alpha alpha metric";
    let m2_text = "alpha baseline padding words";
    let mut m1 = make_mem("m_b_lex1_vec2", MemoryScope::Personal, m1_text);
    m1.source_id = "shared_src".into();
    let mut m2 = make_mem("m_a_lex2_vec1", MemoryScope::Personal, m2_text);
    m2.source_id = "other_src".into();

    // Duplicate text from same source_id and extra record from shared_src for dedup / max_per_source test.
    let dup_text = "alpha shared duplicate payload";
    let mut m1_dup = make_mem("m_c_dup", MemoryScope::Personal, dup_text);
    m1_dup.source_id = "shared_src".into();
    let mut m3 = make_mem("m_d_extra", MemoryScope::Personal, dup_text);
    m3.source_id = "shared_src".into();

    for rec in [&m1, &m2, &m1_dup, &m3] {
        LongTermMemory::upsert_item(&mut store, rec, 64, false).unwrap();
    }

    let space = EmbeddingSpaceId::http_neural(
        "test_scripted",
        "scripted",
        "v1",
        4,
        "cosine",
        true,
        "tok1",
        "chk1",
    );
    let mut docs_map = HashMap::new();
    // m2 has sim = 1.0 (vec rank 1), m1 has sim = 0.8 (vec rank 2)
    docs_map.insert(m2_text.to_string(), vec![1.0, 0.0, 0.0, 0.0]);
    docs_map.insert(m1_text.to_string(), vec![0.8, 0.6, 0.0, 0.0]);
    docs_map.insert(dup_text.to_string(), vec![0.0, 1.0, 0.0, 0.0]);
    let embedder = ScriptedEmbedder {
        space,
        docs: docs_map,
        query_vec: vec![1.0, 0.0, 0.0, 0.0],
    };

    let tmp = std::env::temp_dir().join(format!(
        "clara_tie_break_{}.usearch",
        std::process::id()
    ));
    let _guard = TempIndexGuard(tmp.clone());
    let vidx = rebuild_vector_index_atomic(&store, &embedder, &tmp).unwrap();

    let filter = RetrievalFilter {
        allowed_scopes: vec![MemoryScope::Personal],
        max_candidates: 16,
        max_results: 4,
        max_per_source: 1,
    };
    let mut first_order: Option<Vec<String>> = None;
    for _ in 0..8 {
        let rep = HybridRetriever::search(&store, &embedder, Some(&vidx), "alpha", &filter)
            .unwrap();
        let ids: Vec<String> = rep.results.iter().map(|r| r.id.clone()).collect();
        // m1 (lex=1, vec=2) ties RRF with m2 (lex=2, vec=1); tie-breaker prefers better lexical_rank (m_b_lex1_vec2).
        // m_c_dup is deduplicated and m_d_extra is capped by max_per_source=1 on "shared_src".
        assert_eq!(ids, vec!["m_b_lex1_vec2", "m_a_lex2_vec1"]);
        assert!((rep.results[0].rrf_score - rep.results[1].rrf_score).abs() < 1e-12);
        if let Some(ref prev) = first_order {
            assert_eq!(prev, &ids);
        } else {
            first_order = Some(ids);
        }
    }

    // Direct forget_manifest insertion (without changing visibility) must still exclude from rebuild_vector_index_atomic.
    store
        .conn()
        .execute(
            "INSERT INTO forget_manifest(target_key, scope, reason, authorized_by, forgotten_at)
             VALUES ('m_a_lex2_vec1', 'personal', 'audit', 'test', 200)",
            [],
        )
        .unwrap();
    let rebuilt = rebuild_vector_index_atomic(&store, &embedder, &tmp).unwrap();
    assert_eq!(rebuilt.len(), 3);
    let after_rep =
        HybridRetriever::search(&store, &embedder, Some(&rebuilt), "alpha", &filter).unwrap();
    assert_eq!(after_rep.results.len(), 1);
    assert_eq!(after_rep.results[0].id, "m_b_lex1_vec2");

    // Sidecar checksum mismatch detection & unsupported metric rejection.
    let bad_metric = EmbeddingSpaceId::http_neural("test", "m", "1", 4, "l2", true, "t", "c");
    assert!(VectorIndex::new(bad_metric).is_err());

    let meta_path = tmp.with_extension("meta.json");
    let mut meta_val: serde_json::Value =
        serde_json::from_slice(&fs::read(&meta_path).unwrap()).unwrap();
    meta_val["index_sha256"] = serde_json::Value::String("0".repeat(64));
    fs::write(&meta_path, serde_json::to_vec(&meta_val).unwrap()).unwrap();
    assert!(VectorIndex::load(&tmp, embedder.space_id()).is_err());
}
