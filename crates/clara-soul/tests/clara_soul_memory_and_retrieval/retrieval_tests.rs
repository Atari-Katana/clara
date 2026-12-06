#[cfg(feature = "test-utils")]
use std::fs;
#[cfg(feature = "test-utils")]
use std::path::PathBuf;

#[cfg(feature = "test-utils")]
use clara_soul::embeddings::{EmbedError, EmbeddingProvider, TestVectorEmbedder};
use clara_soul::embeddings::LexicalOnlyProvider;
use clara_soul::memory::{LongTermMemory, MemoryScope, SourceKind};
#[cfg(feature = "test-utils")]
use clara_soul::retrieval::{rebuild_vector_index_atomic, RetrievalError};
use clara_soul::retrieval::{HybridRetriever, RetrievalFilter};
use clara_soul::storage::SoulStore;

use crate::mk_rec;

#[test]
fn retrieval_scope_before_limit_project_isolation_dedup_and_tie_breaking_lexical() {
    let mut store = SoulStore::open_in_memory().unwrap();

    // Seed 16 NVSR fiction records that saturate max_candidates=4 if scope were applied after LIMIT.
    for i in 0..16 {
        let rec = mk_rec(
            &format!("nvsr_sat_{i:02}"),
            "nvsr_book",
            SourceKind::NvsrFiction,
            MemoryScope::NvsrFiction,
            "Dreadnought telemetry quantum calibration",
        );
        LongTermMemory::upsert_item(&mut store, &rec, 64, false).unwrap();
    }

    let p_alpha = mk_rec(
        "m_alpha",
        "src_alpha",
        SourceKind::UserAssertion,
        MemoryScope::Project("alpha".into()),
        "Project alpha notes on Dreadnought telemetry quantum calibration procedures.",
    );
    let p_beta = mk_rec(
        "m_beta",
        "src_beta",
        SourceKind::UserAssertion,
        MemoryScope::Project("beta".into()),
        "Project beta Dreadnought telemetry quantum calibration.",
    );
    let personal_a = mk_rec(
        "m_pers_a",
        "src_shared",
        SourceKind::UserAssertion,
        MemoryScope::Personal,
        "Dreadnought telemetry calibration baseline",
    );
    let personal_dup = mk_rec(
        "m_pers_dup",
        "src_shared",
        SourceKind::UserAssertion,
        MemoryScope::Personal,
        "Dreadnought telemetry calibration baseline",
    );
    let personal_extra = mk_rec(
        "m_pers_extra",
        "src_shared",
        SourceKind::UserAssertion,
        MemoryScope::Personal,
        "Dreadnought telemetry calibration secondary",
    );
    for rec in [&p_alpha, &p_beta, &personal_a, &personal_dup, &personal_extra] {
        LongTermMemory::upsert_item(&mut store, rec, 64, false).unwrap();
    }

    // Seed a library document and chunk.
    store
        .conn()
        .execute(
            "INSERT INTO documents(doc_id, source_path, format, current_version, content_hash, status, extractor_version, warnings, available_at_source, updated_at)
             VALUES ('doc_cal', '/tmp/cal.txt', 'txt', 1, 'h_cal', 'ok', 'v1', '', 1, 100)",
            [],
        )
        .unwrap();
    store
        .conn()
        .execute(
            "INSERT INTO document_chunks(chunk_id, doc_id, doc_version, chunk_index, locator_json, char_start, char_end, text_content, content_hash)
             VALUES ('doc_cal:v1:c0', 'doc_cal', 1, 0, '{}', 0, 42, 'Library Dreadnought telemetry calibration', 'ch_cal')",
            [],
        )
        .unwrap();
    store
        .conn()
        .execute(
            "INSERT INTO doc_chunks_fts(chunk_id, text_content) VALUES ('doc_cal:v1:c0', 'Library Dreadnought telemetry calibration')",
            [],
        )
        .unwrap();

    let lex = LexicalOnlyProvider::new("lexical test", "chk1");

    // 1. Project("alpha") sees m_alpha and library chunk, not Project("beta"), Personal, or NvsrFiction.
    let alpha_filter = RetrievalFilter {
        allowed_scopes: vec![MemoryScope::Project("alpha".into())],
        max_candidates: 4,
        max_results: 8,
        max_per_source: 3,
    };
    let alpha_rep = HybridRetriever::search(
        &store,
        &lex,
        None,
        "Dreadnought telemetry quantum calibration",
        &alpha_filter,
    )
    .unwrap();
    let alpha_ids: Vec<&str> = alpha_rep.results.iter().map(|r| r.id.as_str()).collect();
    assert!(alpha_ids.contains(&"m_alpha"));
    assert!(alpha_ids.contains(&"doc_cal:v1:c0"));
    assert!(!alpha_ids.contains(&"m_beta"));
    assert!(!alpha_ids.contains(&"m_pers_a"));
    assert_eq!(alpha_rep.lexical_hits, 2);

    // 2. NvsrFiction-only scope excludes library document chunks.
    let nvsr_filter = RetrievalFilter {
        allowed_scopes: vec![MemoryScope::NvsrFiction],
        max_candidates: 4,
        max_results: 8,
        max_per_source: 3,
    };
    let nvsr_rep = HybridRetriever::search(
        &store,
        &lex,
        None,
        "Dreadnought telemetry quantum calibration",
        &nvsr_filter,
    )
    .unwrap();
    assert_eq!(nvsr_rep.lexical_hits, 4);
    assert!(nvsr_rep
        .results
        .iter()
        .all(|r| r.record_kind == "memory" && r.scope == "nvsr_fiction"));

    // 3. Deduplication + max_per_source=1 + deterministic BM25 tie-breaking across repeated runs.
    let pers_filter = RetrievalFilter {
        allowed_scopes: vec![MemoryScope::Personal],
        max_candidates: 8,
        max_results: 8,
        max_per_source: 1,
    };
    let rep1 = HybridRetriever::search(
        &store,
        &lex,
        None,
        "Dreadnought telemetry calibration",
        &pers_filter,
    )
    .unwrap();
    let rep2 = HybridRetriever::search(
        &store,
        &lex,
        None,
        "Dreadnought telemetry calibration",
        &pers_filter,
    )
    .unwrap();
    let ids1: Vec<&str> = rep1.results.iter().map(|r| r.id.as_str()).collect();
    let ids2: Vec<&str> = rep2.results.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids1, ids2);
    // Only 1 from "src_shared" plus 1 from "doc_cal".
    assert_eq!(rep1.results.len(), 2);

    // 4. Degenerate filters return empty without error.
    for deg in [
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
        let rep = HybridRetriever::search(&store, &lex, None, "Dreadnought", &deg).unwrap();
        assert!(rep.results.is_empty());
        assert_eq!(rep.lexical_hits, 0);
        assert_eq!(rep.vector_hits, 0);
    }
}

#[cfg(feature = "test-utils")]
#[test]
fn hybrid_retrieval_rebuild_excludes_forgotten_doc_and_validates_vector_search() {
    let mut store = SoulStore::open_in_memory().unwrap();
    for i in 0..12 {
        let rec = mk_rec(
            &format!("nvsr_vec_{i:02}"),
            "nvsr_book",
            SourceKind::NvsrFiction,
            MemoryScope::NvsrFiction,
            "Beatrice GPU memory",
        );
        LongTermMemory::upsert_item(&mut store, &rec, 64, false).unwrap();
    }
    let personal = mk_rec(
        "m_pers_gpu",
        "ws_gpu",
        SourceKind::UserAssertion,
        MemoryScope::Personal,
        "Workstation Beatrice GPU allocation note with 16 GB VRAM.",
    );
    LongTermMemory::upsert_item(&mut store, &personal, 64, false).unwrap();

    store
        .conn()
        .execute(
            "INSERT INTO documents(doc_id, source_path, format, current_version, content_hash, status, extractor_version, warnings, available_at_source, updated_at)
             VALUES ('doc_secret', '/tmp/secret.txt', 'txt', 1, 'h_sec', 'ok', 'v1', '', 1, 100)",
            [],
        )
        .unwrap();
    store
        .conn()
        .execute(
            "INSERT INTO document_chunks(chunk_id, doc_id, doc_version, chunk_index, locator_json, char_start, char_end, text_content, content_hash)
             VALUES ('doc_secret:v1:c0', 'doc_secret', 1, 0, '{}', 0, 27, 'Forgotten Beatrice GPU doc.', 'ch_sec')",
            [],
        )
        .unwrap();
    store
        .conn()
        .execute(
            "INSERT INTO doc_chunks_fts(chunk_id, text_content) VALUES ('doc_secret:v1:c0', 'Forgotten Beatrice GPU doc.')",
            [],
        )
        .unwrap();
    // Put doc_secret in forget_manifest so rebuild_vector_index_atomic must exclude it.
    store
        .conn()
        .execute(
            "INSERT INTO forget_manifest(target_key, scope, reason, authorized_by, forgotten_at)
             VALUES ('doc_secret', 'library', 'privacy', 'david', 200)",
            [],
        )
        .unwrap();

    let embedder = TestVectorEmbedder::new(64, "v1", "chk1");
    let idx_path = PathBuf::from(format!(
        "/tmp/clara_soul_rebuild_forget_{}.usearch",
        std::process::id()
    ));
    let vidx = rebuild_vector_index_atomic(&store, &embedder, &idx_path).unwrap();
    // 12 NVSR + 1 personal = 13 (forgotten doc_secret excluded from vector index).
    assert_eq!(vidx.len(), 13);

    // Search with Personal scope & max_candidates=4 must not be starved by the 12 NVSR vectors.
    let filter = RetrievalFilter {
        allowed_scopes: vec![MemoryScope::Personal],
        max_candidates: 4,
        max_results: 4,
        max_per_source: 2,
    };
    let rep = HybridRetriever::search(
        &store,
        &embedder,
        Some(&vidx),
        "Beatrice GPU memory",
        &filter,
    )
    .unwrap();
    assert_eq!(rep.results.len(), 1);
    assert_eq!(rep.results[0].id, "m_pers_gpu");
    assert_eq!(rep.lexical_hits, 1);
    assert_eq!(rep.vector_hits, 1);

    // VectorIndex::search rejects wrong dimension and non-finite queries cleanly.
    assert!(matches!(
        vidx.search(embedder.space_id(), &[1.0, 0.0], 2),
        Err(RetrievalError::Embed(EmbedError::DimensionMismatch {
            expected: 64,
            actual: 2
        }))
    ));
    let mut bad_q = vec![0.0f32; 64];
    bad_q[0] = f32::INFINITY;
    assert!(matches!(
        vidx.search(embedder.space_id(), &bad_q, 2),
        Err(RetrievalError::Embed(EmbedError::NonFiniteOutput))
    ));

    // Incompatible vector space is rejected before query embedding.
    let other_embedder = TestVectorEmbedder::new(64, "v2_other", "chk1");
    assert!(matches!(
        HybridRetriever::search(&store, &other_embedder, Some(&vidx), "Beatrice", &filter),
        Err(RetrievalError::IncompatibleVectorSpace { .. })
    ));

    let _ = fs::remove_file(&idx_path);
    let _ = fs::remove_file(idx_path.with_extension("meta.json"));
}
