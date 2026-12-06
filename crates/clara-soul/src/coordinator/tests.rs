use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::adapter::{
    AdapterError, CancellationToken, InferenceBackend, InferenceRequest, InferenceResponse,
    SharedInferenceScheduler, SoulEventKind,
};
use crate::config::{PersonaManager, SoulConfig};
use crate::embeddings::LexicalOnlyProvider;
use crate::memory::{ContextMessage, MemoryError, MemoryScope, TokenCountMode};
use crate::storage::SoulStore;
use crate::verification::OperationalEvidence;

use super::{SoulCoordinator, SoulError, SoulTurnRequest};

struct TestBackend {
    exact_tokens: bool,
    calls: AtomicUsize,
    captured_messages: Mutex<Vec<Vec<ContextMessage>>>,
    cancel_on_call: Option<usize>,
    draft_text: String,
}

impl TestBackend {
    fn new(exact_tokens: bool, draft_text: &str) -> Self {
        Self {
            exact_tokens,
            calls: AtomicUsize::new(0),
            captured_messages: Mutex::new(Vec::new()),
            cancel_on_call: None,
            draft_text: draft_text.to_string(),
        }
    }
}

impl InferenceBackend for TestBackend {
    fn backend_name(&self) -> &'static str {
        "TestBackend"
    }

    fn context_window(&self) -> usize {
        2048
    }

    fn count_tokens(&self, text: &str) -> Option<usize> {
        if self.exact_tokens {
            Some(text.split_whitespace().count().max(1))
        } else {
            None
        }
    }

    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
        let call_idx = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        self.captured_messages
            .lock()
            .unwrap()
            .push(req.messages.clone());

        if self.cancel_on_call == Some(call_idx) {
            req.cancellation.cancel();
            return Err(AdapterError::Cancelled);
        }

        let text = if call_idx == 1 {
            self.draft_text.clone()
        } else {
            "Verified follow-up answer".to_string()
        };

        Ok(InferenceResponse {
            backend: "TestBackend".into(),
            text,
            reasoning_meta: None,
            token_ids: vec![1, 2],
            prompt_tokens: 8,
            completion_tokens: 4,
            exact_token_counts: self.exact_tokens,
            ttft_ms: 0.1,
            total_ms: 0.2,
            kv_compression_ratio: None,
            prefix_cache_hits: 0,
            draft_acceptance_rate: None,
        })
    }
}

fn make_coordinator(cfg: SoulConfig, backend: Arc<dyn InferenceBackend>) -> SoulCoordinator {
    let store = SoulStore::open_in_memory().unwrap();
    let temp_dir = std::env::temp_dir().join(format!(
        "clara_coord_test_{}_{}",
        std::process::id(),
        SoulStore::now_secs()
    ));
    let _ = std::fs::create_dir_all(&temp_dir);
    let persona = PersonaManager::load(temp_dir, &cfg.personality_file, cfg.inline_persona.clone());
    let embedder = Arc::new(LexicalOnlyProvider::new("test", "test_v1"));
    let scheduler = Arc::new(SharedInferenceScheduler::new(backend));
    SoulCoordinator::new(cfg, store, persona, embedder, None, scheduler)
}

fn base_req(turn_id: &str, msg: &str) -> SoulTurnRequest {
    SoulTurnRequest {
        session_id: "sess_test".into(),
        request_id: format!("req_{turn_id}"),
        turn_id: turn_id.into(),
        user_message: msg.into(),
        allowed_scopes: vec![MemoryScope::Personal],
        active_project: None,
        is_nvsr_fiction: false,
        max_output_tokens: 128,
        cancellation: CancellationToken::new(),
        operational_evidence: Vec::new(),
    }
}

#[test]
fn context_avoids_duplicate_current_turn_and_tracks_token_count_mode() {
    let mut cfg = SoulConfig::default();
    cfg.verification.mode = "basic".into();
    cfg.beacons.enabled = false;

    let estimated_backend = Arc::new(TestBackend::new(false, "Reply one"));
    let coord = make_coordinator(cfg.clone(), estimated_backend.clone());

    let out1 = coord
        .handle_turn(base_req("t1", "First unique prompt"))
        .unwrap();
    assert_eq!(out1.context_manifest.token_count_mode, TokenCountMode::Estimated);
    assert_eq!(out1.context_manifest.short_term_tokens, 0);
    {
        let captured = estimated_backend.captured_messages.lock().unwrap();
        let combined: String = captured[0]
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(combined.matches("First unique prompt").count(), 1);
    }

    let out2 = coord
        .handle_turn(base_req("t2", "Second unique prompt"))
        .unwrap();
    assert_eq!(out2.context_manifest.token_count_mode, TokenCountMode::Estimated);
    assert!(out2.context_manifest.short_term_tokens > 0);
    {
        let captured = estimated_backend.captured_messages.lock().unwrap();
        let user_msgs: Vec<&str> = captured[1]
            .iter()
            .filter(|m| m.role == "user")
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(
            user_msgs,
            vec!["First unique prompt", "Second unique prompt"]
        );
        assert!(
            !out2
                .context_manifest
                .selections
                .iter()
                .any(|s| s.layer == "short_term" && s.source_id == "t2:u"),
            "current user turn must not appear in short_term selections: {:?}",
            out2.context_manifest.selections
        );
    }

    let exact_backend = Arc::new(TestBackend::new(true, "Exact reply"));
    let exact_coord = make_coordinator(cfg, exact_backend);
    let exact_out = exact_coord
        .handle_turn(base_req("t3", "Exact tokenizer prompt"))
        .unwrap();
    assert_eq!(exact_out.context_manifest.token_count_mode, TokenCountMode::Exact);
}

#[test]
fn cancellation_during_cove_aborts_before_completion_or_voice() {
    let mut cfg = SoulConfig::default();
    cfg.verification.mode = "strict".into();
    cfg.beacons.enabled = false;

    let mut backend = TestBackend::new(true, "Draft before verification");
    backend.cancel_on_call = Some(2);
    let coord = make_coordinator(cfg, Arc::new(backend));

    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let (v_tx, mut v_rx) = tokio::sync::mpsc::unbounded_channel();
    let err = coord
        .handle_turn_streaming(
            base_req("t_cancel", "Check something strictly"),
            Some(ev_tx),
            Some(v_tx),
        )
        .unwrap_err();
    assert!(matches!(err, SoulError::Adapter(AdapterError::Cancelled)));

    let mut emitted = Vec::new();
    while let Ok(ev) = ev_rx.try_recv() {
        emitted.push(ev.kind);
    }
    assert!(emitted.iter().any(|k| matches!(k, SoulEventKind::Cancelled)));
    assert!(!emitted.iter().any(|k| matches!(k, SoulEventKind::Completed)));
    assert!(v_rx.try_recv().is_err());

    coord.with_store(|store| {
        let interrupted_count: i64 = store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM turns WHERE request_id = 'req_t_cancel' AND status = 'interrupted_reply'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let accepted_count: i64 = store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM turns WHERE request_id = 'req_t_cancel' AND status = 'accepted_assistant'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let open_checkpoints: i64 = store
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM current_checkpoints WHERE request_id = 'req_t_cancel'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(interrupted_count, 1);
        assert_eq!(accepted_count, 0);
        assert_eq!(open_checkpoints, 1);
    });
}

#[test]
fn adaptive_query_keywords_suppress_unverified_draft_deltas() {
    let mut cfg = SoulConfig::default();
    cfg.verification.mode = "adaptive".into();
    cfg.beacons.enabled = false;

    let coord = make_coordinator(
        cfg,
        Arc::new(TestBackend::new(true, "UNVERIFIED_DRAFT_SENTENCE")),
    );

    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let out = coord
        .handle_turn_streaming(
            base_req("t_adapt", "Please verify and cite this claim from a document."),
            Some(ev_tx),
            None,
        )
        .unwrap();

    let mut streamed_deltas = Vec::new();
    let mut saw_completed = false;
    while let Ok(ev) = ev_rx.try_recv() {
        match ev.kind {
            SoulEventKind::TextDelta(t) => streamed_deltas.push(t),
            SoulEventKind::Completed => saw_completed = true,
            _ => {}
        }
    }
    assert!(saw_completed);
    assert!(
        !streamed_deltas
            .iter()
            .any(|d| d.contains("UNVERIFIED_DRAFT_SENTENCE")),
        "unexpected draft delta before CoVe: {streamed_deltas:?} (final={})",
        out.accepted_text
    );
}

#[test]
fn nvsr_fiction_outbox_isolates_from_personal_scope_and_errors_emit_failed() {
    let mut cfg = SoulConfig::default();
    cfg.verification.mode = "basic".into();
    cfg.compression.codec = "raw".into();
    cfg.beacons.enabled = false;

    let coord = make_coordinator(cfg, Arc::new(TestBackend::new(true, "Fiction reply")));

    let mut req = base_req("t_nvsr", "Write a short fictional scene");
    req.allowed_scopes = vec![MemoryScope::Personal, MemoryScope::NvsrFiction];
    req.is_nvsr_fiction = true;
    coord.handle_turn(req).unwrap();

    coord.with_store(|store| {
        let (source_kind, scope, verification_status): (String, String, String) = store
            .conn()
            .query_row(
                "SELECT source_kind, scope, verification_status FROM memory_items WHERE id = 'mem_turn_t_nvsr'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert_eq!(source_kind, "nvsr_fiction");
        assert_eq!(scope, "nvsr_fiction");
        assert_eq!(verification_status, "nvsr_fiction");
    });
    assert!(coord.ui_state().last_storage_error.is_none());

    // Trigger post-Started context budget failure and verify Failed event is emitted.
    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut bad_req = base_req("t_fail", "Oversized output reservation");
    bad_req.max_output_tokens = 10_000;
    let err = coord
        .handle_turn_streaming(bad_req, Some(ev_tx), None)
        .unwrap_err();
    assert!(matches!(
        err,
        SoulError::Memory(MemoryError::ContextBudgetExceeded { .. })
    ));
    let mut saw_started = false;
    let mut saw_failed = false;
    while let Ok(ev) = ev_rx.try_recv() {
        match ev.kind {
            SoulEventKind::Started => saw_started = true,
            SoulEventKind::Failed(_) => saw_failed = true,
            _ => {}
        }
    }
    assert!(saw_started);
    assert!(saw_failed);
}

#[test]
fn adaptive_operational_trigger_suppresses_draft_and_basic_emits_draft_replaced() {
    // Adaptive mode with operational question must suppress draft deltas until CoVe finishes.
    let mut cfg = SoulConfig::default();
    cfg.verification.mode = "adaptive".into();
    cfg.beacons.enabled = false;
    let coord = make_coordinator(
        cfg,
        Arc::new(TestBackend::new(
            true,
            "All tests passed cleanly with exit code 0.",
        )),
    );

    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut req = base_req("t_op_adapt", "What was the test status?");
    req.operational_evidence.push(OperationalEvidence {
        request_id: "t_op_adapt".into(),
        target: "clara-soul".into(),
        attempt_id: "op_1".into(),
        action: "cargo_test".into(),
        succeeded: false,
        detail: "1 test failed (exit code 101)".into(),
        timestamp: 100,
    });
    let out = coord
        .handle_turn_streaming(req, Some(ev_tx), None)
        .unwrap();
    assert!(out.draft_rejected);

    let mut streamed_deltas = Vec::new();
    let mut saw_replaced = false;
    while let Ok(ev) = ev_rx.try_recv() {
        match ev.kind {
            SoulEventKind::TextDelta(t) => streamed_deltas.push(t),
            SoulEventKind::DraftReplaced(_) => saw_replaced = true,
            _ => {}
        }
    }
    assert!(
        !streamed_deltas
            .iter()
            .any(|d| d.contains("All tests passed")),
        "unverified operational draft leaked to TextDelta: {streamed_deltas:?}"
    );
    assert!(!saw_replaced);

    // Basic mode streams draft deltas live, then emits DraftReplaced if later rewritten.
    let mut basic_cfg = SoulConfig::default();
    basic_cfg.verification.mode = "basic".into();
    basic_cfg.beacons.enabled = false;
    let basic_coord = make_coordinator(
        basic_cfg,
        Arc::new(TestBackend::new(
            true,
            "All tests passed cleanly with exit code 0.",
        )),
    );
    let (ev_tx2, mut ev_rx2) = tokio::sync::mpsc::unbounded_channel();
    let mut req2 = base_req("t_op_basic", "Summarize run");
    req2.operational_evidence.push(OperationalEvidence {
        request_id: "t_op_basic".into(),
        target: "clara-soul".into(),
        attempt_id: "op_2".into(),
        action: "cargo_test".into(),
        succeeded: false,
        detail: "1 test failed (exit code 101)".into(),
        timestamp: 200,
    });
    let out2 = basic_coord
        .handle_turn_streaming(req2, Some(ev_tx2), None)
        .unwrap();
    assert!(out2.draft_rejected);
    let mut saw_replaced2 = None;
    while let Ok(ev) = ev_rx2.try_recv() {
        if let SoulEventKind::DraftReplaced(txt) = ev.kind {
            saw_replaced2 = Some(txt);
        }
    }
    assert_eq!(saw_replaced2, Some(out2.accepted_text));
}
