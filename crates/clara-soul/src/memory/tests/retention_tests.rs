use rusqlite::params;

use crate::storage::SoulStore;

use super::super::*;
use super::{insert_test_beacon, mk_record};

#[test]
fn correction_supersedes_and_forget_blocks_reintroduction() {
    let mut store = SoulStore::open_in_memory().unwrap();
    let old = MemoryRecord {
        id: "mem_gpu_1".into(),
        source_kind: SourceKind::UserAssertion,
        source_id: "hardware_gpu".into(),
        source_revision: "1".into(),
        content_hash: MemoryRecord::compute_content_hash("David uses an RTX 3070"),
        scope: MemoryScope::Personal,
        observed_at: 100,
        valid_from: 100,
        valid_until: None,
        verification_status: "user_stated".into(),
        superseded_by: None,
        confidence_hint: 0.9,
        visibility: "visible".into(),
        text_content: "David uses an RTX 3070".into(),
        unavailable_at_source: false,
    };
    assert!(LongTermMemory::upsert_item(&mut store, &old, 64, false).unwrap());

    let fixed = MemoryRecord {
        id: "mem_gpu_2".into(),
        source_revision: "2".into(),
        content_hash: MemoryRecord::compute_content_hash("David uses an RTX 5060 Ti 16 GB"),
        observed_at: 200,
        valid_from: 200,
        text_content: "David uses an RTX 5060 Ti 16 GB".into(),
        ..old.clone()
    };
    LongTermMemory::record_correction(&mut store, "mem_gpu_1", &fixed).unwrap();

    // Untrusted imported document cannot override explicit user correction
    let untrusted = MemoryRecord {
        id: "mem_gpu_import".into(),
        source_kind: SourceKind::ImportedClaim,
        source_revision: "doc99".into(),
        observed_at: 300,
        valid_from: 300,
        text_content: "David uses an old integrated GPU".into(),
        ..old.clone()
    };
    assert!(!LongTermMemory::upsert_item(&mut store, &untrusted, 64, false).unwrap());

    // Default retention governor denies deletion; authorized governor records forget_manifest
    let default_gov = RetentionGovernor::default();
    assert!(default_gov
        .forget_item(&mut store, "mem_gpu_2", "personal", "test", "david")
        .is_err());

    let auth_gov = RetentionGovernor {
        deletion_allowance: 1,
    };
    auth_gov
        .forget_item(&mut store, "mem_gpu_2", "personal", "user request", "david")
        .unwrap();
    assert!(!LongTermMemory::upsert_item(&mut store, &fixed, 64, false).unwrap());
}

#[test]
fn forget_item_rejects_empty_purges_fts_and_avoids_like_wildcard_false_positives() {
    let mut store = SoulStore::open_in_memory().unwrap();
    let gov = RetentionGovernor {
        deletion_allowance: 1,
    };
    assert!(matches!(
        gov.forget_item(&mut store, "   ", "personal", "bad", "david")
            .unwrap_err(),
        MemoryError::Rejected(_)
    ));

    let m1 = mk_record("m_1", "src_1", SourceKind::UserAssertion, "Secret one");
    let m10 = mk_record("m_10", "src_10", SourceKind::UserAssertion, "Keep ten");
    let ma1 = mk_record("mA1", "srcA1", SourceKind::UserAssertion, "Keep A1");
    for r in [&m1, &m10, &ma1] {
        assert!(LongTermMemory::upsert_item(&mut store, r, 64, false).unwrap());
    }
    insert_test_beacon(&store, "b_1", "m_1");
    insert_test_beacon(&store, "b_10", "m_10");
    insert_test_beacon(&store, "b_a1", "mA1");

    gov.forget_item(&mut store, "m_1", "personal", "privacy", "david")
        .unwrap();

    // FTS row for m_1 is purged, while m_10 and mA1 remain intact.
    let fts_count_m1: i64 = store
        .conn()
        .query_row("SELECT COUNT(*) FROM memory_fts WHERE id = 'm_1'", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(fts_count_m1, 0);
    let fts_count_other: i64 = store
        .conn()
        .query_row(
            "SELECT COUNT(*) FROM memory_fts WHERE id IN ('m_10', 'mA1')",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(fts_count_other, 2);

    // Only b_1 is disabled/forgotten; b_10 (prefix collision) and b_a1 (`_` wildcard) stay active.
    let b1_state: (i64, String) = store
        .conn()
        .query_row(
            "SELECT disabled, visibility FROM recall_beacons WHERE id = 'b_1'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!(b1_state, (1, "forgotten".to_string()));

    for intact_id in ["b_10", "b_a1"] {
        let state: (i64, String) = store
            .conn()
            .query_row(
                "SELECT disabled, visibility FROM recall_beacons WHERE id = ?1",
                params![intact_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(state, (0, "visible".to_string()));
    }
}

#[test]
fn record_correction_enforces_invariants_invalidates_beacons_and_blocks_upsert_clobber() {
    let mut store = SoulStore::open_in_memory().unwrap();
    let old = mk_record("m_old", "src_hw", SourceKind::UserAssertion, "Old GPU 3070");
    assert!(LongTermMemory::upsert_item(&mut store, &old, 64, false).unwrap());
    insert_test_beacon(&store, "b_hw", "m_old");

    // Self-supersession and missing old_id are rejected
    assert!(matches!(
        LongTermMemory::record_correction(&mut store, "m_old", &old).unwrap_err(),
        MemoryError::Rejected(_)
    ));
    let fixed = mk_record(
        "m_new",
        "src_hw",
        SourceKind::UserAssertion,
        "New GPU 5060 Ti",
    );
    assert!(matches!(
        LongTermMemory::record_correction(&mut store, "m_missing", &fixed).unwrap_err(),
        MemoryError::Rejected(_)
    ));

    // Valid correction supersedes old, removes old from FTS, and invalidates stale beacon
    LongTermMemory::record_correction(&mut store, "m_old", &fixed).unwrap();
    let old_fts: i64 = store
        .conn()
        .query_row(
            "SELECT COUNT(*) FROM memory_fts WHERE id = 'm_old'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(old_fts, 0);

    let beacon_state: (i64, String) = store
        .conn()
        .query_row(
            "SELECT disabled, verification_status FROM recall_beacons WHERE id = 'b_hw'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!(beacon_state, (1, "invalidated_source_changed".to_string()));

    // Idempotent retry on m_new succeeds without UNIQUE constraint failure
    LongTermMemory::record_correction(&mut store, "m_old", &fixed).unwrap();

    // upsert_item cannot resurrect superseded m_old or overwrite m_new with ImportedClaim on same id
    assert!(!LongTermMemory::upsert_item(&mut store, &old, 64, false).unwrap());
    let superseded_check: Option<String> = store
        .conn()
        .query_row(
            "SELECT superseded_by FROM memory_items WHERE id = 'm_old'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(superseded_check.as_deref(), Some("m_new"));

    let clobber = mk_record(
        "m_new",
        "other_doc_src",
        SourceKind::ImportedClaim,
        "Imported wrong GPU",
    );
    assert!(!LongTermMemory::upsert_item(&mut store, &clobber, 64, false).unwrap());
    let preserved_text: String = store
        .conn()
        .query_row(
            "SELECT text_content FROM memory_items WHERE id = 'm_new'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(preserved_text, "New GPU 5060 Ti");

    // Forgotten item/source cannot be reintroduced via record_correction
    let gov = RetentionGovernor {
        deletion_allowance: 1,
    };
    gov.forget_item(&mut store, "m_new", "personal", "privacy", "david")
        .unwrap();
    let resurrect = mk_record("m_new_2", "src_hw", SourceKind::UserAssertion, "Resurrect");
    assert!(matches!(
        LongTermMemory::record_correction(&mut store, "m_new", &resurrect).unwrap_err(),
        MemoryError::RetentionDenied(_)
    ));
}

#[test]
fn drain_outbox_handles_failures_and_limits_safely() {
    let mut store = SoulStore::open_in_memory().unwrap();
    let valid_rec = mk_record(
        "m_outbox_1",
        "s_outbox",
        SourceKind::UserAssertion,
        "Outbox fact",
    );
    let valid_json = serde_json::to_string(&valid_rec).unwrap();

    let t1 = StoredTurn {
        turn_id: "t_1".into(),
        session_id: "s_outbox".into(),
        request_id: "r_1".into(),
        seq: 1,
        role: "user".into(),
        status: TurnStatus::AcceptedUser,
        persona_revision: "p1".into(),
        created_at: 100,
        content: "Turn 1".into(),
    };
    LongTermMemory::record_turn_with_outbox(
        &mut store,
        &t1,
        None,
        Some(("k_valid", "extract_fact", &valid_json)),
        64,
        false,
    )
    .unwrap();
    LongTermMemory::record_turn_with_outbox(
        &mut store,
        &StoredTurn {
            turn_id: "t_2".into(),
            seq: 2,
            ..t1.clone()
        },
        None,
        Some(("k_bad_json", "extract_fact", "{not valid json")),
        64,
        false,
    )
    .unwrap();
    LongTermMemory::record_turn_with_outbox(
        &mut store,
        &StoredTurn {
            turn_id: "t_3".into(),
            seq: 3,
            ..t1
        },
        None,
        Some(("k_unknown", "unknown_kind", "{}")),
        64,
        false,
    )
    .unwrap();

    assert_eq!(LongTermMemory::drain_outbox(&mut store, 0).unwrap(), 0);
    assert!(ShortTermMemory::page_turns(&store, "s_outbox", None, 0)
        .unwrap()
        .is_empty());
    assert_eq!(
        ShortTermMemory::page_turns(&store, "s_outbox", None, usize::MAX)
            .unwrap()
            .len(),
        3
    );

    // Only the valid job counts toward processed; malformed & unknown jobs are marked failed
    let processed = LongTermMemory::drain_outbox(&mut store, usize::MAX).unwrap();
    assert_eq!(processed, 1);

    let check_job = |key: &str| -> (String, i64, Option<String>) {
        store
            .conn()
            .query_row(
                "SELECT status, attempts, last_error FROM learning_outbox WHERE idempotency_key = ?1",
                params![key],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap()
    };
    let (st_ok, att_ok, err_ok) = check_job("k_valid");
    assert_eq!(st_ok, "done");
    assert_eq!(att_ok, 1);
    assert!(err_ok.is_none());

    let (st_bad, att_bad, err_bad) = check_job("k_bad_json");
    assert_eq!(st_bad, "failed");
    assert_eq!(att_bad, 1);
    assert!(err_bad.is_some());

    let (st_unk, att_unk, err_unk) = check_job("k_unknown");
    assert_eq!(st_unk, "failed");
    assert_eq!(att_unk, 1);
    assert!(err_unk.is_some());
}

#[test]
fn record_correction_rejects_forked_supersession_and_forgotten_old_source() {
    let mut store = SoulStore::open_in_memory().unwrap();
    let m1 = mk_record("m_1", "src_1", SourceKind::UserAssertion, "Fact v1");
    let m2 = mk_record("m_2", "src_1", SourceKind::UserAssertion, "Fact v2");
    let m3 = mk_record("m_3", "src_1", SourceKind::UserAssertion, "Fact v3");
    assert!(LongTermMemory::upsert_item(&mut store, &m1, 64, false).unwrap());

    LongTermMemory::record_correction(&mut store, "m_1", &m2).unwrap();
    // Idempotent retry on same corrected.id succeeds.
    LongTermMemory::record_correction(&mut store, "m_1", &m2).unwrap();

    // Forked re-supersession of already-superseded m_1 with distinct m_3 is rejected.
    assert!(matches!(
        LongTermMemory::record_correction(&mut store, "m_1", &m3).unwrap_err(),
        MemoryError::Rejected(_)
    ));
    let m2_fts: i64 = store
        .conn()
        .query_row("SELECT COUNT(*) FROM memory_fts WHERE id = 'm_2'", [], |r| {
            r.get(0)
        })
        .unwrap();
    let m3_count: i64 = store
        .conn()
        .query_row(
            "SELECT COUNT(*) FROM memory_items WHERE id = 'm_3'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(m2_fts, 1);
    assert_eq!(m3_count, 0);

    // Chained correction on active m_2 succeeds.
    LongTermMemory::record_correction(&mut store, "m_2", &m3).unwrap();

    // If old_source_id is in forget_manifest, correcting m_3 with a different source_id is denied.
    store
        .conn()
        .execute(
            "INSERT INTO forget_manifest(target_key, scope, reason, authorized_by, forgotten_at)
             VALUES ('src_1', 'personal', 'privacy', 'david', 200)",
            [],
        )
        .unwrap();
    let m4 = mk_record("m_4", "src_other", SourceKind::UserAssertion, "Fact v4");
    assert!(matches!(
        LongTermMemory::record_correction(&mut store, "m_3", &m4).unwrap_err(),
        MemoryError::RetentionDenied(_)
    ));
}
