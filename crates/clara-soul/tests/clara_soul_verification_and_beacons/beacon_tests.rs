use clara_soul::beacons::{BeaconSourceRef, BeaconStore, RecallBeacon};
use clara_soul::memory::{LongTermMemory, MemoryRecord, MemoryScope, RetentionGovernor, SourceKind};
use clara_soul::storage::SoulStore;

use crate::seed_gpu_fact;

#[test]
fn recall_beacons_return_after_distraction_cycle_guard_and_invalidation() {
    let mut store = SoulStore::open_in_memory().unwrap();
    let fact = seed_gpu_fact(&mut store);

    // Rejects invented source references
    let bad_beacon = RecallBeacon {
        id: "b_fake".into(),
        beacon_type: "hardware".into(),
        title: "Fake".into(),
        aliases: vec![],
        cue_text: "Invented".into(),
        scope: MemoryScope::Personal,
        visibility: "visible".into(),
        source_refs: vec![BeaconSourceRef {
            source_id: "nonexistent_source".into(),
            source_revision: "1".into(),
            content_hash: "00".into(),
        }],
        trigger_terms: vec!["fake".into()],
        embedding_version: None,
        pinned: false,
        disabled: false,
        priority: 1.0,
        last_activated_at: 0,
        expires_at: None,
        verification_status: "verified".into(),
    };
    assert!(BeaconStore::upsert_beacon(&mut store, &bad_beacon).is_err());

    // Add two mutually linked beacons sharing the same source_ref to test cycle guard + bounded return
    for idx in [1, 2] {
        BeaconStore::upsert_beacon(
            &mut store,
            &RecallBeacon {
                id: format!("b_gpu_{idx}"),
                beacon_type: "hardware".into(),
                title: format!("BEATRICE GPU Budget {idx}"),
                aliases: vec!["RTX 5060 Ti".into()],
                cue_text: "16 GB VRAM budget on BEATRICE".into(),
                scope: MemoryScope::Personal,
                visibility: "visible".into(),
                source_refs: vec![BeaconSourceRef {
                    source_id: fact.id.clone(),
                    source_revision: "1".into(),
                    content_hash: fact.content_hash.clone(),
                }],
                trigger_terms: vec!["model".into(), "gpu".into(), "vram".into()],
                embedding_version: None,
                pinned: false,
                disabled: false,
                priority: 1.0,
                last_activated_at: 0,
                expires_at: None,
                verification_status: "verified".into(),
            },
        )
        .unwrap();
    }

    // Unrelated distraction query suppresses hardware beacons
    let unrelated = BeaconStore::select_beacons(
        &store,
        "What is the weather in Victorian London?",
        &[MemoryScope::Personal],
        4,
        256,
        2,
    )
    .unwrap();
    assert!(unrelated.is_empty());

    // Topic return activates bounded beacons without recursive explosion
    let matched = BeaconStore::select_beacons(
        &store,
        "Should we change our GPU model?",
        &[MemoryScope::Personal],
        4,
        256,
        3,
    )
    .unwrap();
    assert!(!matched.is_empty() && matched.len() <= 2);

    // Forget invalidates backing beacons permanently
    let gov = RetentionGovernor {
        deletion_allowance: 1,
    };
    gov.forget_item(&mut store, &fact.id, "personal", "cleanup", "david")
        .unwrap();
    let after_forget = BeaconStore::select_beacons(
        &store,
        "GPU model",
        &[MemoryScope::Personal],
        4,
        256,
        1,
    )
    .unwrap();
    assert!(after_forget.is_empty());
}

#[test]
fn beacon_invalidation_multi_source_forget_supersession_upsert_and_expansion() {
    let mut store = SoulStore::open_in_memory().unwrap();

    let make_mem = |id: &str, src_id: &str, text: &str| MemoryRecord {
        id: id.into(),
        source_kind: SourceKind::UserAssertion,
        source_id: src_id.into(),
        source_revision: "1".into(),
        content_hash: MemoryRecord::compute_content_hash(text),
        scope: MemoryScope::Personal,
        observed_at: 100,
        valid_from: 100,
        valid_until: None,
        verification_status: "verified".into(),
        superseded_by: None,
        confidence_hint: 0.95,
        visibility: "visible".into(),
        text_content: text.into(),
        unavailable_at_source: false,
    };

    let mem_1 = make_mem("mem_1", "src_1", "Primary alpha hardware fact");
    let mem_10 = make_mem("mem_10", "src_10", "Secondary beta hardware fact");
    let mem_a1 = make_mem("memA1", "srcA1", "Gamma hardware fact");
    for m in [&mem_1, &mem_10, &mem_a1] {
        LongTermMemory::upsert_item(&mut store, m, 64, false).unwrap();
    }

    let make_beacon = |id: &str, btype: &str, title: &str, terms: &[&str], refs: Vec<BeaconSourceRef>| {
        RecallBeacon {
            id: id.into(),
            beacon_type: btype.into(),
            title: title.into(),
            aliases: vec![],
            cue_text: format!("{title} cue"),
            scope: MemoryScope::Personal,
            visibility: "visible".into(),
            source_refs: refs,
            trigger_terms: terms.iter().map(|s| (*s).to_string()).collect(),
            embedding_version: None,
            pinned: false,
            disabled: false,
            priority: 1.0,
            last_activated_at: 0,
            expires_at: None,
            verification_status: "verified".into(),
        }
    };

    let sref = |m: &MemoryRecord| BeaconSourceRef {
        source_id: m.id.clone(),
        source_revision: m.source_revision.clone(),
        content_hash: m.content_hash.clone(),
    };

    // 1. upsert_beacon updates beacon_type on conflict and validates id/priority.
    let mut b1 = make_beacon("b_1", "initial_type", "Alpha Spec", &["alpha"], vec![sref(&mem_1)]);
    BeaconStore::upsert_beacon(&mut store, &b1).unwrap();
    b1.beacon_type = "updated_type".into();
    BeaconStore::upsert_beacon(&mut store, &b1).unwrap();
    let listed = BeaconStore::list_beacons(&store).unwrap();
    assert_eq!(
        listed.iter().find(|b| b.id == "b_1").unwrap().beacon_type,
        "updated_type"
    );
    let mut bad_id = b1.clone();
    bad_id.id = "  ".into();
    assert!(BeaconStore::upsert_beacon(&mut store, &bad_id).is_err());
    let mut bad_prio = b1.clone();
    bad_prio.priority = -1.0;
    assert!(BeaconStore::upsert_beacon(&mut store, &bad_prio).is_err());

    // 2. invalidate_for_source uses exact source_id matching (no LIKE '_' or prefix collisions).
    let b10 = make_beacon("b_10", "hw", "Beta Spec", &["beta"], vec![sref(&mem_10)]);
    let ba1 = make_beacon("b_a1", "hw", "Gamma Spec", &["gamma"], vec![sref(&mem_a1)]);
    BeaconStore::upsert_beacon(&mut store, &b10).unwrap();
    BeaconStore::upsert_beacon(&mut store, &ba1).unwrap();

    let inv_count = BeaconStore::invalidate_for_source(&store, "mem_1").unwrap();
    assert_eq!(inv_count, 1);
    let after_inv = BeaconStore::list_beacons(&store).unwrap();
    assert!(after_inv.iter().find(|b| b.id == "b_1").unwrap().disabled);
    assert!(!after_inv.iter().find(|b| b.id == "b_10").unwrap().disabled);
    assert!(!after_inv.iter().find(|b| b.id == "b_a1").unwrap().disabled);

    // 3. Deterministic depth-bounded expansion reaches un-matched sibling sharing source_refs.
    let b10_sib = make_beacon(
        "b_10_sib",
        "hw",
        "Sibling Detail",
        &["unrelated_trigger"],
        vec![sref(&mem_10)],
    );
    BeaconStore::upsert_beacon(&mut store, &b10_sib).unwrap();

    let depth0 =
        BeaconStore::select_beacons(&store, "beta", &[MemoryScope::Personal], 4, 256, 0).unwrap();
    assert_eq!(depth0.len(), 1);
    assert_eq!(depth0[0].source_id, "b_10");

    let depth1 =
        BeaconStore::select_beacons(&store, "beta", &[MemoryScope::Personal], 4, 256, 1).unwrap();
    assert_eq!(depth1.len(), 2);
    assert_eq!(depth1[0].source_id, "b_10");
    assert_eq!(depth1[1].source_id, "b_10_sib");

    // 4. Superseded memory via record_correction suppresses beacons tied to old_id.
    let mem_10_fixed = MemoryRecord {
        id: "mem_10_v2".into(),
        source_revision: "2".into(),
        content_hash: MemoryRecord::compute_content_hash("Corrected beta hardware fact"),
        observed_at: 200,
        valid_from: 200,
        text_content: "Corrected beta hardware fact".into(),
        ..mem_10.clone()
    };
    LongTermMemory::record_correction(&mut store, "mem_10", &mem_10_fixed).unwrap();
    let after_supersede =
        BeaconStore::select_beacons(&store, "beta", &[MemoryScope::Personal], 4, 256, 1).unwrap();
    assert!(
        after_supersede.is_empty(),
        "superseded backing memory must suppress stale beacons"
    );

    // 5. Multi-source beacon is suppressed if ANY cited source is forgotten, and forgotten beacon IDs cannot be re-upserted.
    let mem_keep = make_mem("mem_keep", "src_keep", "Active memory");
    let mem_drop = make_mem("mem_drop", "src_drop", "Memory to forget");
    LongTermMemory::upsert_item(&mut store, &mem_keep, 64, false).unwrap();
    LongTermMemory::upsert_item(&mut store, &mem_drop, 64, false).unwrap();
    let multi = make_beacon(
        "b_multi",
        "hw",
        "Combined Cue",
        &["combined"],
        vec![sref(&mem_keep), sref(&mem_drop)],
    );
    BeaconStore::upsert_beacon(&mut store, &multi).unwrap();
    assert_eq!(
        BeaconStore::select_beacons(&store, "combined", &[MemoryScope::Personal], 4, 256, 0)
            .unwrap()
            .len(),
        1
    );

    // Forget mem_drop via RetentionGovernor, and also ensure select_beacons itself blocks it even if disabled=0.
    let gov = RetentionGovernor {
        deletion_allowance: 2,
    };
    gov.forget_item(&mut store, "mem_drop", "personal", "cleanup", "david")
        .unwrap();
    assert!(
        BeaconStore::select_beacons(&store, "combined", &[MemoryScope::Personal], 4, 256, 0)
            .unwrap()
            .is_empty()
    );
    BeaconStore::set_disabled(&store, "b_multi", false).unwrap();
    store
        .conn()
        .execute(
            "UPDATE recall_beacons SET visibility = 'visible' WHERE id = 'b_multi'",
            [],
        )
        .unwrap();
    assert!(
        BeaconStore::select_beacons(&store, "combined", &[MemoryScope::Personal], 4, 256, 0)
            .unwrap()
            .is_empty(),
        "select_beacons must suppress multi-source beacon when any cited source is forgotten"
    );

    let b_for_id_forget = make_beacon(
        "b_forgotten_id",
        "hw",
        "Direct Forget",
        &["direct"],
        vec![sref(&mem_keep)],
    );
    BeaconStore::upsert_beacon(&mut store, &b_for_id_forget).unwrap();
    gov.forget_item(&mut store, "b_forgotten_id", "personal", "cleanup", "david")
        .unwrap();
    assert!(BeaconStore::upsert_beacon(&mut store, &b_for_id_forget).is_err());
}
