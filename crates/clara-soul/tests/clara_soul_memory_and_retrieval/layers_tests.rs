#[cfg(feature = "test-utils")]
use std::fs;
#[cfg(feature = "test-utils")]
use std::path::PathBuf;

#[cfg(feature = "test-utils")]
use clara_soul::embeddings::TestVectorEmbedder;
use clara_soul::embeddings::{EmbeddingMode, EmbeddingProvider, LexicalOnlyProvider};
#[cfg(feature = "test-utils")]
use clara_soul::memory::{assemble_context, ContextBudget, CurrentMemory, MemoryError};
use clara_soul::memory::{LongTermMemory, MemoryRecord, MemoryScope, RetentionGovernor, SourceKind};
#[cfg(feature = "test-utils")]
use clara_soul::retrieval::{rebuild_vector_index_atomic, RetrievalError, VectorIndex};
use clara_soul::retrieval::{HybridRetriever, RetrievalFilter};
use clara_soul::storage::SoulStore;

use crate::mk_rec;

#[cfg(feature = "test-utils")]
#[test]
fn four_layers_correction_fiction_separation_and_forget_manifest() {
    let mut store = SoulStore::open_in_memory().unwrap();
    let idx_path = PathBuf::from(format!(
        "/tmp/clara_soul_mem_ret_{}.usearch",
        std::process::id()
    ));

    // Long-term personal fact, correction, and isolated NVSR fiction
    let initial = mk_rec(
        "m_ram_1",
        "workstation_ram",
        SourceKind::UserAssertion,
        MemoryScope::Personal,
        "BEATRICE initially had 16 GB system RAM.",
    );
    LongTermMemory::upsert_item(&mut store, &initial, 64, false).unwrap();

    let corrected = MemoryRecord {
        id: "m_ram_2".into(),
        source_revision: "2".into(),
        observed_at: 200,
        valid_from: 200,
        text_content: "BEATRICE was upgraded to 32 GB system RAM on Ryzen 9 5900X.".into(),
        content_hash: MemoryRecord::compute_content_hash(
            "BEATRICE was upgraded to 32 GB system RAM on Ryzen 9 5900X.",
        ),
        ..initial.clone()
    };
    LongTermMemory::record_correction(&mut store, "m_ram_1", &corrected).unwrap();

    let fiction = mk_rec(
        "m_nvsr_1",
        "nvsr_novel",
        SourceKind::NvsrFiction,
        MemoryScope::NvsrFiction,
        "Lord Kensington built an airship with 32 GB of brass punchcards.",
    );
    LongTermMemory::upsert_item(&mut store, &fiction, 64, false).unwrap();

    // Untrusted imported doc cannot overwrite explicit user correction
    let bad_import = mk_rec(
        "m_ram_doc",
        "workstation_ram",
        SourceKind::ImportedClaim,
        MemoryScope::Personal,
        "BEATRICE has 8 GB RAM.",
    );
    assert!(!LongTermMemory::upsert_item(&mut store, &bad_import, 64, false).unwrap());

    // Build real USearch index and test RRF retrieval
    let embedder = TestVectorEmbedder::new(64, "v1", "chk1");
    let vidx = rebuild_vector_index_atomic(&store, &embedder, &idx_path).unwrap();
    let rep = HybridRetriever::search(
        &store,
        &embedder,
        Some(&vidx),
        "How much RAM does BEATRICE have?",
        &RetrievalFilter::default(),
    )
    .unwrap();
    assert_eq!(rep.results.len(), 1);
    assert_eq!(rep.results[0].id, "m_ram_2");
    assert!(rep.results[0].text.contains("32 GB"));

    // Context budget rejects mandatory overflow rather than silently truncating user message
    let tiny_budget = ContextBudget {
        actual_context_window: 10,
        requested_output_reserve: 4,
        template_tool_overhead: 2,
        safety_margin: 2,
    };
    let cur = CurrentMemory::new(
        "s1",
        "r1",
        "t1",
        "This prompt clearly exceeds two remaining tokens.",
    );
    assert!(matches!(
        assemble_context(
            &tiny_budget,
            "Policy",
            "Persona",
            "p1",
            "c1",
            &cur,
            &[],
            &[],
            &[],
            None
        )
        .unwrap_err(),
        MemoryError::ContextBudgetExceeded { .. }
    ));

    // Authorized forget prevents backup/re-import from resurrecting forgotten fact
    let gov = RetentionGovernor {
        deletion_allowance: 1,
    };
    gov.forget_item(&mut store, "m_ram_2", "personal", "privacy", "david")
        .unwrap();
    let rep_after = HybridRetriever::search(
        &store,
        &embedder,
        Some(&vidx),
        "BEATRICE 32 GB RAM",
        &RetrievalFilter::default(),
    )
    .unwrap();
    assert!(rep_after.results.is_empty());
    assert_eq!(rep_after.lexical_hits, 0);
    assert_eq!(rep_after.vector_hits, 0);

    // Space mismatch rejection + honest LexicalOnly mode
    let other = TestVectorEmbedder::new(64, "v2_incompatible", "chk1");
    assert!(matches!(
        VectorIndex::load(&idx_path, other.space_id()).err().unwrap(),
        RetrievalError::IncompatibleVectorSpace { .. }
    ));

    let lex = LexicalOnlyProvider::new("missing ONNX model", "chk1");
    assert!(matches!(lex.mode(), EmbeddingMode::LexicalOnly { .. }));

    let _ = fs::remove_file(&idx_path);
    let _ = fs::remove_file(idx_path.with_extension("meta.json"));
}

#[test]
fn four_layers_correction_fiction_separation_and_forget_lexical_default() {
    let mut store = SoulStore::open_in_memory().unwrap();

    let initial = mk_rec(
        "m_ram_1",
        "workstation_ram",
        SourceKind::UserAssertion,
        MemoryScope::Personal,
        "BEATRICE initially had 16 GB system RAM.",
    );
    LongTermMemory::upsert_item(&mut store, &initial, 64, false).unwrap();

    let corrected = MemoryRecord {
        id: "m_ram_2".into(),
        source_revision: "2".into(),
        observed_at: 200,
        valid_from: 200,
        text_content: "BEATRICE was upgraded to 32 GB system RAM on Ryzen 9 5900X.".into(),
        content_hash: MemoryRecord::compute_content_hash(
            "BEATRICE was upgraded to 32 GB system RAM on Ryzen 9 5900X.",
        ),
        ..initial.clone()
    };
    LongTermMemory::record_correction(&mut store, "m_ram_1", &corrected).unwrap();

    let fiction = mk_rec(
        "m_nvsr_1",
        "nvsr_novel",
        SourceKind::NvsrFiction,
        MemoryScope::NvsrFiction,
        "Lord Kensington built an airship with 32 GB of brass punchcards.",
    );
    LongTermMemory::upsert_item(&mut store, &fiction, 64, false).unwrap();

    let bad_import = mk_rec(
        "m_ram_doc",
        "workstation_ram",
        SourceKind::ImportedClaim,
        MemoryScope::Personal,
        "BEATRICE has 8 GB RAM.",
    );
    assert!(!LongTermMemory::upsert_item(&mut store, &bad_import, 64, false).unwrap());

    let lex = LexicalOnlyProvider::new("missing ONNX model", "chk1");
    assert!(matches!(lex.mode(), EmbeddingMode::LexicalOnly { .. }));
    let rep = HybridRetriever::search(
        &store,
        &lex,
        None,
        "How much RAM does BEATRICE have?",
        &RetrievalFilter::default(),
    )
    .unwrap();
    assert_eq!(rep.results.len(), 1);
    assert_eq!(rep.results[0].id, "m_ram_2");

    let gov = RetentionGovernor {
        deletion_allowance: 1,
    };
    gov.forget_item(&mut store, "m_ram_2", "personal", "privacy", "david")
        .unwrap();
    let rep_after = HybridRetriever::search(
        &store,
        &lex,
        None,
        "BEATRICE 32 GB RAM",
        &RetrievalFilter::default(),
    )
    .unwrap();
    assert!(rep_after.results.is_empty());
}
