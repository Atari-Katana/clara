use rusqlite::params;

use crate::codec::CodecError;
use crate::storage::SoulStore;

use super::super::*;
use super::mk_record;

#[test]
fn context_budget_rejects_oversized_mandatory_prompt_without_truncating() {
    let budget = ContextBudget {
        actual_context_window: 32,
        requested_output_reserve: 16,
        template_tool_overhead: 4,
        safety_margin: 4,
    }; // available = 8 tokens
    let cur = CurrentMemory::new(
        "s1",
        "r1",
        "t1",
        "This user message is deliberately much longer than eight tokens.",
    );
    let err = assemble_context(
        &budget,
        "System policy",
        "Clara persona",
        "rev1",
        "cfg1",
        &cur,
        &[],
        &[],
        &[],
        None,
    )
    .unwrap_err();
    assert!(matches!(err, MemoryError::ContextBudgetExceeded { .. }));
}

#[test]
fn assemble_context_keeps_recent_turns_contiguous_within_budget() {
    let char_counter = |s: &str| s.chars().count();
    let cur = CurrentMemory::new("s1", "r1", "t4", "hello");
    let policy = "P";
    let persona = "C";
    let mandatory =
        char_counter(&format!("{policy}\n\n{persona}")) + char_counter(&cur.user_message);

    // Recent turns must stop at the first turn exceeding budget without jumping to older smaller turns
    let mk_turn = |id: &str, seq: i64, content: &str| StoredTurn {
        turn_id: id.into(),
        session_id: "s1".into(),
        request_id: id.into(),
        seq,
        role: "user".into(),
        status: TurnStatus::AcceptedUser,
        persona_revision: "p1".into(),
        created_at: seq,
        content: content.into(),
    };
    let turns = vec![
        mk_turn("t1", 1, "old"),
        mk_turn("t2", 2, "this middle turn is far too long"),
        mk_turn("t3", 3, "new"),
    ];
    let turn_budget = ContextBudget {
        actual_context_window: mandatory + 10,
        requested_output_reserve: 0,
        template_tool_overhead: 0,
        safety_margin: 0,
    };
    let ctx_turns = assemble_context(
        &turn_budget,
        policy,
        persona,
        "p1",
        "c1",
        &cur,
        &turns,
        &[],
        &[],
        Some(&char_counter),
    )
    .unwrap();
    let selected_ids: Vec<&str> = ctx_turns
        .manifest
        .selections
        .iter()
        .filter(|s| s.selected)
        .map(|s| s.source_id.as_str())
        .collect();
    assert_eq!(selected_ids, vec!["t3"]);
    assert!(ctx_turns.manifest.total_prompt_tokens <= ctx_turns.manifest.available_prompt_tokens);
}

#[test]
fn record_turn_with_outbox_updates_active_project_and_restore_breaks_same_second_ties() {
    let mut store = SoulStore::open_in_memory().unwrap();
    let t1 = StoredTurn {
        turn_id: "s1_t1".into(),
        session_id: "s_first".into(),
        request_id: "r1".into(),
        seq: 1,
        role: "user".into(),
        status: TurnStatus::AcceptedUser,
        persona_revision: "p1".into(),
        created_at: 100,
        content: "First session turn 1".into(),
    };
    LongTermMemory::record_turn_with_outbox(&mut store, &t1, None, None, 64, false).unwrap();
    LongTermMemory::record_turn_with_outbox(
        &mut store,
        &StoredTurn {
            turn_id: "s1_t2".into(),
            seq: 2,
            ..t1.clone()
        },
        Some("proj_alpha"),
        None,
        64,
        false,
    )
    .unwrap();
    LongTermMemory::record_turn_with_outbox(
        &mut store,
        &StoredTurn {
            turn_id: "s1_t3".into(),
            seq: 3,
            ..t1
        },
        None,
        None,
        64,
        false,
    )
    .unwrap();
    let active_project: Option<String> = store
        .conn()
        .query_row(
            "SELECT active_project FROM sessions WHERE session_id = 's_first'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(active_project.as_deref(), Some("proj_alpha"));

    // Insert a second session with identical updated_at timestamp to verify rowid DESC tie-breaker.
    let s1_updated: i64 = store
        .conn()
        .query_row(
            "SELECT updated_at FROM sessions WHERE session_id = 's_first'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    store
        .conn()
        .execute(
            "INSERT INTO sessions(session_id, created_at, updated_at, active_project)
             VALUES ('s_second', ?1, ?1, NULL)",
            params![s1_updated],
        )
        .unwrap();
    let restored = ShortTermMemory::restore_latest_session(&store, 10)
        .unwrap()
        .unwrap();
    assert_eq!(restored.session_id, "s_second");
}

#[test]
fn context_budget_counts_header_oversized_turn_rejected_and_retention_enforced() {
    // 1. assemble_context accounts for context_data header and newlines in budget.
    let budget = ContextBudget {
        actual_context_window: 26,
        requested_output_reserve: 0,
        template_tool_overhead: 0,
        safety_margin: 0,
    };
    let cur = CurrentMemory::new("s_ctx", "r_ctx", "t_ctx", "hi");
    let cand = ContextCandidate {
        source_id: "s1".into(),
        source_revision: "1".into(),
        layer: "beacon",
        attribution_header: "b".into(),
        text: "fact".into(),
    };
    let char_counter = |s: &str| s.chars().count();
    let ctx = assemble_context(
        &budget,
        "sys",
        "per",
        "pr",
        "cr",
        &cur,
        &[],
        &[cand],
        &[],
        Some(&char_counter),
    )
    .unwrap();
    assert!(ctx.manifest.total_prompt_tokens <= budget.available_prompt());
    assert!(
        ctx.messages.iter().all(|m| m.role != "context_data"),
        "context_data header alone exceeds 26 chars so candidate must be omitted"
    );

    // 2. Oversized turn is rejected at record_turn_with_outbox before persistence.
    let mut store = SoulStore::open_in_memory().unwrap();
    let huge_turn = StoredTurn {
        turn_id: "t_huge".into(),
        session_id: "s_huge".into(),
        request_id: "r_huge".into(),
        seq: 1,
        role: "user".into(),
        status: TurnStatus::AcceptedUser,
        persona_revision: "p1".into(),
        created_at: 100,
        content: "a".repeat(MAX_TURN_BYTES + 1),
    };
    assert!(matches!(
        LongTermMemory::record_turn_with_outbox(&mut store, &huge_turn, None, None, 64, false)
            .unwrap_err(),
        MemoryError::Codec(CodecError::Oversized { .. })
    ));

    // 3. RetentionGovernor enforces allowance and scope; lower-trust cannot overwrite UserAssertion;
    //    record_correction cannot clobber unrelated active memory.
    let m1 = mk_record("m1", "s1", SourceKind::UserAssertion, "User fact");
    let m2 = mk_record("m2", "s2", SourceKind::UserAssertion, "Other active fact");
    assert!(LongTermMemory::upsert_item(&mut store, &m1, 64, false).unwrap());
    assert!(LongTermMemory::upsert_item(&mut store, &m2, 64, false).unwrap());

    let hyp = mk_record("m1", "s1", SourceKind::ModelHypothesis, "Overwrite attempt");
    assert!(!LongTermMemory::upsert_item(&mut store, &hyp, 64, false).unwrap());

    let clobber = MemoryRecord {
        id: "m2".into(),
        ..mk_record("m2", "s1", SourceKind::UserAssertion, "Clobber m2")
    };
    assert!(matches!(
        LongTermMemory::record_correction(&mut store, "m1", &clobber).unwrap_err(),
        MemoryError::Rejected(_)
    ));

    let gov = RetentionGovernor {
        deletion_allowance: 1,
    };
    assert!(matches!(
        gov.forget_item(&mut store, "m1", "nvsr_fiction", "wrong scope", "david")
            .unwrap_err(),
        MemoryError::RetentionDenied(_)
    ));
    gov.forget_item(&mut store, "m1", "personal", "ok", "david")
        .unwrap();
    assert!(matches!(
        gov.forget_item(&mut store, "m2", "personal", "over allowance", "david")
            .unwrap_err(),
        MemoryError::RetentionDenied(_)
    ));
}
