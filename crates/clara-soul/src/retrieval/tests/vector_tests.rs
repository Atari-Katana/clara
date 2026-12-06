use std::fs;

use crate::embeddings::{EmbedError, EmbeddingMode, EmbeddingProvider, EmbeddingSpaceId, LexicalOnlyProvider, TestVectorEmbedder};
use crate::memory::{LongTermMemory, MemoryScope};
use crate::storage::SoulStore;

use super::super::*;
use super::{assert_index_maps_consistent, make_mem, TempIndexGuard};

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

#[test]
fn vector_index_search_validates_query_dim_finiteness_tie_breaks_and_relative_paths() {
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
    let mut idx = VectorIndex::new(space.clone()).unwrap();

    // Dimension and finiteness validation applies even when index is empty or k == 0.
    assert!(matches!(
        idx.search(&space, &[1.0, 0.0], 2),
        Err(RetrievalError::Embed(EmbedError::DimensionMismatch {
            expected: 4,
            actual: 2
        }))
    ));
    assert!(matches!(
        idx.search(&space, &[f32::NAN, 0.0, 0.0, 0.0], 0),
        Err(RetrievalError::Embed(EmbedError::NonFiniteOutput))
    ));

    // Equal-similarity tie-breaking is deterministic by (kind, id) ascending.
    idx.upsert(&space, "memory", "m_b", &[0.0, 1.0, 0.0, 0.0])
        .unwrap();
    idx.upsert(&space, "memory", "m_a", &[0.0, 0.0, 1.0, 0.0])
        .unwrap();
    idx.upsert(&space, "chunk", "c_z", &[0.0, 0.0, 0.0, 1.0])
        .unwrap();
    let tied = idx.search(&space, &[1.0, 0.0, 0.0, 0.0], 3).unwrap();
    let keys: Vec<(&str, &str)> = tied
        .iter()
        .map(|(k, id, _)| (k.as_str(), id.as_str()))
        .collect();
    assert_eq!(
        keys,
        vec![("chunk", "c_z"), ("memory", "m_a"), ("memory", "m_b")]
    );

    // Single-component relative path save_atomic and load must not fail with ENOENT.
    let rel_path = std::path::PathBuf::from(format!(
        "clara_rel_vec_test_{}.usearch",
        std::process::id()
    ));
    let _guard = TempIndexGuard(rel_path.clone());
    idx.save_atomic(&rel_path).unwrap();
    let loaded = VectorIndex::load(&rel_path, &space).unwrap();
    assert_eq!(loaded.len(), 3);

    #[cfg(unix)]
    {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let non_utf8 = std::path::PathBuf::from(OsString::from_vec(vec![b'b', b'a', b'd', 0xff]));
        assert!(matches!(
            idx.save_atomic(&non_utf8),
            Err(RetrievalError::Vector(_))
        ));
        assert!(matches!(
            VectorIndex::load(&non_utf8, &space),
            Err(RetrievalError::Vector(_))
        ));
    }
}
