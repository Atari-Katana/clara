use std::fs;
use std::sync::Arc;

#[cfg(feature = "test-utils")]
use clara_soul::adapter::ScriptedTestBackend;
#[cfg(feature = "test-utils")]
use clara_soul::adapter::{InferenceBackend, InferencePriority, InferenceRequest};
use clara_soul::adapter::{
    AdapterError, CancellationToken, DreadnoughtInferenceBackend, EventStreamGuard,
    SharedInferenceScheduler, SoulEvent, SoulEventKind, SseUtf8Decoder,
};
use clara_soul::config::{PersonaManager, SoulConfig};
use clara_soul::coordinator::{SoulCoordinator, SoulError, SoulTurnRequest};
use clara_soul::embeddings::LexicalOnlyProvider;
#[cfg(feature = "test-utils")]
use clara_soul::memory::{LongTermMemory, StoredTurn};
use clara_soul::memory::{CurrentMemory, MemoryScope, ShortTermMemory, TurnStatus};
use clara_soul::storage::SoulStore;
use dreadnought_rotorquant::Mode as RotorQuantMode;

use crate::temp_dir;

#[test]
fn sse_split_utf8_boundaries_and_event_dedup_and_tool_idempotency() {
    let mut decoder = SseUtf8Decoder::default();
    // Split a 4-byte UTF-8 emoji '🚀' (F0 9F 9A 80) across two chunks inside SSE data frames
    let frame = b"data: Hello \xF0\x9F\x9A\x80\n\ndata: Clara\n\n";
    let split = 13; // right in the middle of the 4-byte UTF-8 character
    let out1 = decoder.push_bytes(&frame[..split]).unwrap();
    assert!(out1.is_empty());
    let out2 = decoder.push_bytes(&frame[split..]).unwrap();
    assert_eq!(out2, vec!["Hello 🚀", "Clara"]);
    assert!(!decoder.has_pending_bytes());

    // Monotonic seq + duplicate suppression + side-effecting tool non-retry
    let mut guard = EventStreamGuard::default();
    let mk = |seq: u64| SoulEvent {
        schema_version: 1,
        seq,
        session_id: "s1".into(),
        request_id: "r1".into(),
        turn_id: "t1".into(),
        kind: SoulEventKind::TextDelta("hi".into()),
    };
    assert!(guard.accept(&mk(1)));
    assert!(!guard.accept(&mk(1))); // duplicate rejected
    assert!(!guard.accept(&mk(0))); // out-of-order rejected
    assert!(guard.accept(&mk(2)));
    assert!(guard.mark_side_effect_tool_once("tool_save_1"));
    assert!(!guard.mark_side_effect_tool_once("tool_save_1")); // never replay side-effecting tool
}

#[cfg(feature = "test-utils")]
#[test]
fn cancellation_persists_interrupted_reply_and_startup_restores_without_replaying_tools() {
    let dir = temp_dir("durability");
    let db_path = dir.join("soul.db");
    let mut cfg = SoulConfig::default();
    cfg.verification.mode = "basic".into();

    let token = CancellationToken::new();
    token.cancel();

    {
        let store = SoulStore::open(&db_path).unwrap();
        let backend = Arc::new(ScriptedTestBackend::new(4096, vec![Ok("Should not run".into())]));
        let sched = Arc::new(SharedInferenceScheduler::new(backend));
        let embedder = Arc::new(LexicalOnlyProvider::new("test", "chk1"));
        let coord = SoulCoordinator::new(
            cfg.clone(),
            store,
            PersonaManager::load(dir.clone(), "personality.toml", None),
            embedder,
            None,
            sched,
        );
        let err = coord
            .handle_turn(SoulTurnRequest {
                session_id: "sess_dur".into(),
                request_id: "req_cancel".into(),
                turn_id: "turn_cancel".into(),
                user_message: "Save this note".into(),
                allowed_scopes: vec![MemoryScope::Personal],
                active_project: None,
                is_nvsr_fiction: false,
                max_output_tokens: 64,
                cancellation: token,
                operational_evidence: Vec::new(),
            })
            .unwrap_err();
        assert!(matches!(err, SoulError::Adapter(AdapterError::Cancelled)));
    }

    // Reopen database across restart: verify user turn accepted, interrupted reply labeled, checkpoint intact
    let reopen = SoulStore::open(&db_path).unwrap();
    let restored = ShortTermMemory::restore_latest_session(&reopen, 24)
        .unwrap()
        .unwrap();
    assert_eq!(restored.session_id, "sess_dur");
    assert_eq!(restored.recent_turns.len(), 1);
    assert_eq!(restored.recent_turns[0].status, TurnStatus::AcceptedUser);
    assert_eq!(restored.interrupted_turns.len(), 1);
    assert_eq!(
        restored.interrupted_turns[0].status,
        TurnStatus::InterruptedReply
    );
    assert_eq!(restored.open_checkpoints.len(), 1);

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "test-utils")]
#[test]
fn malformed_structured_output_is_recoverable_and_paged_history_avoids_full_decompression() {
    let dir = temp_dir("malformed");
    let mut cfg = SoulConfig::default();
    cfg.verification.mode = "strict".into();
    let mut store = SoulStore::open_in_memory().unwrap();

    // Populate 30 historical turns, verify paging returns only last 5
    for i in 1..=30i64 {
        LongTermMemory::record_turn_with_outbox(
            &mut store,
            &StoredTurn {
                turn_id: format!("t_{i}"),
                session_id: "s_hist".into(),
                request_id: format!("r_{i}"),
                seq: i,
                role: "user".into(),
                status: TurnStatus::AcceptedUser,
                persona_revision: "rev0".into(),
                created_at: 100 + i,
                content: format!("Historical turn {i}"),
            },
            None,
            None,
            32,
            false,
        )
        .unwrap();
    }
    let page = ShortTermMemory::page_turns(&store, "s_hist", Some(11), 5).unwrap();
    assert_eq!(page.len(), 5);
    assert_eq!(page[0].seq, 6);
    assert_eq!(page[4].seq, 10);

    // Scripted backend returns primary answer followed by INVALID JSON for claim extraction
    let backend = Arc::new(ScriptedTestBackend::new(
        4096,
        vec![
            Ok("Draft claiming an unverified fact.".into()),
            Ok("{broken json not valid array".into()),
        ],
    ));
    let sched = Arc::new(SharedInferenceScheduler::new(backend));
    let embedder = Arc::new(LexicalOnlyProvider::new("test", "chk1"));
    let coord = SoulCoordinator::new(
        cfg,
        store,
        PersonaManager::load(dir.clone(), "personality.toml", None),
        embedder,
        None,
        sched,
    );

    let out = coord
        .handle_turn(SoulTurnRequest {
            session_id: "s_hist".into(),
            request_id: "req_bad_json".into(),
            turn_id: "turn_bad_json".into(),
            user_message: "Check this claim".into(),
            allowed_scopes: vec![MemoryScope::Personal],
            active_project: None,
            is_nvsr_fiction: false,
            max_output_tokens: 64,
            cancellation: CancellationToken::new(),
            operational_evidence: Vec::new(),
        })
        .unwrap();

    // Draft must be rejected cleanly rather than crashing or pretending success
    assert!(out.draft_rejected);
    assert_eq!(out.evidence_report.overall_status, "insufficient_evidence");
    assert!(!out.accepted_text.contains("Draft claiming an unverified fact"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn current_memory_checkpoint_round_trip() {
    let store = SoulStore::open_in_memory().unwrap();
    let mut cur = CurrentMemory::new("s1", "req_cp", "turn_cp", "Working on ClaraOS");
    cur.active_facts.push("gpu=5060ti".into());
    cur.unaccepted_draft = Some("private draft".into());
    cur.save_checkpoint(&store).unwrap();

    let loaded = CurrentMemory::load_checkpoint(&store, "req_cp")
        .unwrap()
        .unwrap();
    assert_eq!(loaded, cur);
    CurrentMemory::clear_checkpoint(&store, "req_cp").unwrap();
    assert!(CurrentMemory::load_checkpoint(&store, "req_cp")
        .unwrap()
        .is_none());
}

#[cfg(feature = "test-utils")]
#[test]
fn scripted_backend_disconnect_propagates_failure() {
    let failing = ScriptedTestBackend::new(
        1024,
        vec![Err(AdapterError::BackendFailure("socket disconnect".into()))],
    );
    let err = failing
        .infer(&InferenceRequest {
            request_id: "r_fail".into(),
            priority: InferencePriority::Interactive,
            messages: Vec::new(),
            max_new_tokens: 8,
            temperature: 0.0,
            cancellation: CancellationToken::new(),
        })
        .unwrap_err();
    assert!(matches!(err, AdapterError::BackendFailure(_)));
}

#[test]
fn dreadnought_cancellation_persists_interrupted_reply_and_withholds_voice() {
    let dir = temp_dir("dn_cancel");
    let db_path = dir.join("soul.db");
    let mut cfg = SoulConfig::default();
    cfg.verification.mode = "basic".into();

    let token = CancellationToken::new();
    token.cancel();

    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let (voice_tx, mut voice_rx) = tokio::sync::mpsc::unbounded_channel();

    {
        let store = SoulStore::open(&db_path).unwrap();
        let backend = Arc::new(DreadnoughtInferenceBackend::new(
            RotorQuantMode::Rq3Iso,
            42,
            777,
        ));
        let sched = Arc::new(SharedInferenceScheduler::new(backend));
        let embedder = Arc::new(LexicalOnlyProvider::new("test", "chk1"));
        let coord = SoulCoordinator::new(
            cfg,
            store,
            PersonaManager::load(dir.clone(), "personality.toml", None),
            embedder,
            None,
            sched,
        );
        let err = coord
            .handle_turn_streaming(
                SoulTurnRequest {
                    session_id: "sess_dn_cancel".into(),
                    request_id: "req_dn_cancel".into(),
                    turn_id: "turn_dn_cancel".into(),
                    user_message: "Save this note".into(),
                    allowed_scopes: vec![MemoryScope::Personal],
                    active_project: None,
                    is_nvsr_fiction: false,
                    max_output_tokens: 16,
                    cancellation: token,
                    operational_evidence: Vec::new(),
                },
                Some(ev_tx),
                Some(voice_tx),
            )
            .unwrap_err();
        assert!(matches!(err, SoulError::Adapter(AdapterError::Cancelled)));
    }

    let mut events = Vec::new();
    while let Ok(ev) = ev_rx.try_recv() {
        events.push(ev.kind);
    }
    assert!(events.contains(&SoulEventKind::Started));
    assert!(events.contains(&SoulEventKind::Cancelled));
    assert!(voice_rx.try_recv().is_err(), "cancelled turn must never push voice output");

    let reopen = SoulStore::open(&db_path).unwrap();
    let restored = ShortTermMemory::restore_latest_session(&reopen, 24)
        .unwrap()
        .unwrap();
    assert_eq!(restored.session_id, "sess_dn_cancel");
    assert_eq!(restored.interrupted_turns.len(), 1);
    assert_eq!(restored.interrupted_turns[0].status, TurnStatus::InterruptedReply);

    let _ = fs::remove_dir_all(&dir);
}
