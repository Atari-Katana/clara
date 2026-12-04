use std::fs;
use std::path::PathBuf;
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::time::Duration;

#[cfg(feature = "test-utils")]
use clara_soul::adapter::ScriptedTestBackend;
use clara_soul::adapter::{
    AdapterError, CancellationToken, DreadnoughtInferenceBackend, EventStreamGuard,
    InferenceBackend, InferencePriority, InferenceRequest, InferenceResponse,
    OpenAiCompatibleConfig, OpenAiCompatibleSseBackend, SharedInferenceScheduler, SoulEvent,
    SoulEventKind, SseUtf8Decoder,
};
use clara_soul::config::{PersonaManager, SoulConfig};
use clara_soul::coordinator::{SoulCoordinator, SoulError, SoulTurnRequest};
use clara_soul::embeddings::LexicalOnlyProvider;
#[cfg(feature = "test-utils")]
use clara_soul::memory::{LongTermMemory, StoredTurn};
use clara_soul::memory::{ContextMessage, CurrentMemory, MemoryScope, ShortTermMemory, TurnStatus};
use clara_soul::storage::SoulStore;
use dreadnought_rotorquant::Mode as RotorQuantMode;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("clara_io_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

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

#[test]
fn openai_compatible_sse_backend_streaming_reasoning_usage_cancellation_and_no_retry() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();

    // 1. Live SSE stream with split UTF-8, reasoning_content, and exact usage
    let addr = rt.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = vec![0u8; 4096];
            let _ = sock.read(&mut req_buf).await.unwrap();

            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            sock.write_all(header.as_bytes()).await.unwrap();

            let part1 = b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"internal chain\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"Hi \xF0\x9F";
            let part2 = b"\x9A\x80\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\" Clara\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":14,\"completion_tokens\":5}}\n\ndata: [DONE]\n\n";

            for chunk in [part1.as_slice(), part2.as_slice()] {
                let frame = format!("{:x}\r\n", chunk.len());
                sock.write_all(frame.as_bytes()).await.unwrap();
                sock.write_all(chunk).await.unwrap();
                sock.write_all(b"\r\n").await.unwrap();
                sock.flush().await.unwrap();
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            sock.write_all(b"0\r\n\r\n").await.unwrap();
        });
        addr
    });

    let backend = OpenAiCompatibleSseBackend::new(OpenAiCompatibleConfig {
        base_url: format!("http://{addr}/v1"),
        model: "qwen-test".into(),
        api_key: Some("secret-key".into()),
        context_window: 8192,
        connect_timeout_ms: 5000,
        request_timeout_ms: 10000,
        max_retries: 0,
    })
    .unwrap();

    let mut deltas = Vec::new();
    let mut reasoning = Vec::new();
    let resp = backend
        .infer_streaming(
            &InferenceRequest {
                request_id: "sse_1".into(),
                priority: InferencePriority::Interactive,
                messages: vec![ContextMessage {
                    role: "user".into(),
                    content: "Hello".into(),
                }],
                max_new_tokens: 32,
                temperature: 0.0,
                cancellation: CancellationToken::new(),
            },
            &mut |ev| match ev {
                SoulEventKind::TextDelta(t) => deltas.push(t),
                SoulEventKind::ReasoningMeta(r) => reasoning.push(r),
                _ => {}
            },
        )
        .unwrap();

    assert_eq!(resp.text, "Hi 🚀 Clara");
    assert_eq!(deltas.concat(), "Hi 🚀 Clara");
    assert_eq!(resp.reasoning_meta.as_deref(), Some("internal chain"));
    assert_eq!(reasoning, vec!["internal chain".to_string()]);
    assert!(resp.exact_token_counts);
    assert_eq!(resp.prompt_tokens, 14);
    assert_eq!(resp.completion_tokens, 5);

    // 2. Mid-stream cancellation
    let cancel_tok = CancellationToken::new();
    let cancel_clone = cancel_tok.clone();
    let addr_cancel = rt.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = vec![0u8; 4096];
            let _ = sock.read(&mut req_buf).await.unwrap();
            let resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"First\"}}]}\n\n";
            sock.write_all(resp.as_bytes()).await.unwrap();
            sock.flush().await.unwrap();
            tokio::time::sleep(Duration::from_millis(25)).await;
            cancel_clone.cancel();
            tokio::time::sleep(Duration::from_millis(500)).await;
        });
        addr
    });

    let cancel_backend = OpenAiCompatibleSseBackend::new(OpenAiCompatibleConfig {
        base_url: format!("http://{addr_cancel}/v1"),
        model: "qwen-test".into(),
        ..Default::default()
    })
    .unwrap();
    let err = cancel_backend
        .infer_streaming(
            &InferenceRequest {
                request_id: "sse_cancel".into(),
                priority: InferencePriority::Interactive,
                messages: vec![ContextMessage {
                    role: "user".into(),
                    content: "Hello".into(),
                }],
                max_new_tokens: 32,
                temperature: 0.0,
                cancellation: cancel_tok,
            },
            &mut |_| {},
        )
        .unwrap_err();
    assert_eq!(err, AdapterError::Cancelled);

    // 3. Side-effecting tool call stream EOF enforces zero automatic retries
    let addr_tool = rt.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut req_buf = vec![0u8; 4096];
            let _ = sock.read(&mut req_buf).await.unwrap();
            let resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_1\",\"function\":{\"name\":\"save_file\"}}]}}]}\n\n";
            sock.write_all(resp.as_bytes()).await.unwrap();
            sock.flush().await.unwrap();
        });
        addr
    });

    let no_retry_backend = OpenAiCompatibleSseBackend::new(OpenAiCompatibleConfig {
        base_url: format!("http://{addr_tool}/v1"),
        model: "qwen-test".into(),
        max_retries: 3,
        ..Default::default()
    })
    .unwrap();
    let tool_err = no_retry_backend
        .infer(&InferenceRequest {
            request_id: "sse_tool".into(),
            priority: InferencePriority::Interactive,
            messages: vec![ContextMessage {
                role: "tool".into(),
                content: "[tool_call id=call_1]".into(),
            }],
            max_new_tokens: 32,
            temperature: 0.0,
            cancellation: CancellationToken::new(),
        })
        .unwrap_err();
    assert!(matches!(tool_err, AdapterError::BackendFailure(_)));
    assert_eq!(no_retry_backend.requests_sent(), 1);
}

#[test]
fn shared_inference_scheduler_interactive_preempts_queued_background() {
    struct BlockingBackend {
        started: std_mpsc::Sender<()>,
        release: Mutex<Option<std_mpsc::Receiver<()>>>,
        order: Mutex<Vec<String>>,
    }

    impl InferenceBackend for BlockingBackend {
        fn backend_name(&self) -> &'static str {
            "BlockingBackend"
        }
        fn context_window(&self) -> usize {
            4096
        }
        fn count_tokens(&self, text: &str) -> Option<usize> {
            Some(text.len().max(1))
        }
        fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
            if let Some(rx) = self.release.lock().unwrap().take() {
                let _ = self.started.send(());
                let _ = rx.recv();
            }
            self.order.lock().unwrap().push(req.request_id.clone());
            Ok(InferenceResponse {
                backend: "BlockingBackend".into(),
                text: req.request_id.clone(),
                reasoning_meta: None,
                token_ids: vec![1],
                prompt_tokens: 1,
                completion_tokens: 1,
                exact_token_counts: true,
                ttft_ms: 0.1,
                total_ms: 0.2,
                kv_compression_ratio: None,
                prefix_cache_hits: 0,
                draft_acceptance_rate: None,
            })
        }
    }

    let (started_tx, started_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    let backend = Arc::new(BlockingBackend {
        started: started_tx,
        release: Mutex::new(Some(release_rx)),
        order: Mutex::new(Vec::new()),
    });
    let sched = Arc::new(SharedInferenceScheduler::new(backend.clone()));

    let mk = |id: &str, prio: InferencePriority| InferenceRequest {
        request_id: id.into(),
        priority: prio,
        messages: vec![ContextMessage {
            role: "user".into(),
            content: id.into(),
        }],
        max_new_tokens: 8,
        temperature: 0.0,
        cancellation: CancellationToken::new(),
    };

    let s0 = Arc::clone(&sched);
    let h0 = std::thread::spawn(move || s0.submit(&mk("bg_running", InferencePriority::Background)).unwrap());
    started_rx.recv().unwrap();

    let s1 = Arc::clone(&sched);
    let h1 = std::thread::spawn(move || s1.submit(&mk("bg_queued", InferencePriority::Background)).unwrap());
    while sched.queued_len() < 1 {
        std::thread::yield_now();
    }

    let s2 = Arc::clone(&sched);
    let h2 = std::thread::spawn(move || s2.submit(&mk("ver_queued", InferencePriority::Verification)).unwrap());
    while sched.queued_len() < 2 {
        std::thread::yield_now();
    }

    let s3 = Arc::clone(&sched);
    let h3 = std::thread::spawn(move || s3.submit(&mk("int_preempt", InferencePriority::Interactive)).unwrap());
    while sched.queued_len() < 3 {
        std::thread::yield_now();
    }

    assert!(sched.should_background_yield());
    release_tx.send(()).unwrap();
    for h in [h0, h1, h2, h3] {
        h.join().unwrap();
    }

    let order = backend.order.lock().unwrap().clone();
    assert_eq!(order, vec!["bg_running", "int_preempt", "ver_queued", "bg_queued"]);
}

#[test]
fn soul_coordinator_handle_turn_streaming_delivers_live_events_and_filters_voice() {
    let dir = temp_dir("stream_coord");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();

    // Server serves: (1) basic SSE stream with reasoning + deltas; (2) strict mode bad draft + bad JSON extract
    let addr = rt.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for call_idx in 0..3usize {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut req_buf = vec![0u8; 4096];
                let _ = sock.read(&mut req_buf).await.unwrap();
                let body = match call_idx {
                    0 => concat!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"SECRET_REASONING\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"world!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n",
                        "data: [DONE]\n\n"
                    ),
                    1 => concat!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"STRICT_REASONING\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"SECRET_UNVERIFIED_DRAFT\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":3}}\n\n",
                        "data: [DONE]\n\n"
                    ),
                    _ => concat!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"{not valid json\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":2}}\n\n",
                        "data: [DONE]\n\n"
                    ),
                };
                sock.write_all(body.as_bytes()).await.unwrap();
                sock.flush().await.unwrap();
            }
        });
        addr
    });

    let backend = Arc::new(
        OpenAiCompatibleSseBackend::new(OpenAiCompatibleConfig {
            base_url: format!("http://{addr}/v1"),
            model: "qwen-test".into(),
            ..Default::default()
        })
        .unwrap(),
    );
    let sched = Arc::new(SharedInferenceScheduler::new(backend));
    let embedder = Arc::new(LexicalOnlyProvider::new("test", "chk1"));

    // 1. Basic streaming turn
    let mut cfg_basic = SoulConfig::default();
    cfg_basic.verification.mode = "basic".into();
    let coord_basic = SoulCoordinator::new(
        cfg_basic,
        SoulStore::open_in_memory().unwrap(),
        PersonaManager::load(dir.clone(), "personality.toml", None),
        embedder.clone(),
        None,
        sched.clone(),
    );

    let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let (voice_tx, mut voice_rx) = tokio::sync::mpsc::unbounded_channel();
    let out1 = coord_basic
        .handle_turn_streaming(
            SoulTurnRequest {
                session_id: "s_stream".into(),
                request_id: "r_stream_1".into(),
                turn_id: "t_stream_1".into(),
                user_message: "Say hello".into(),
                allowed_scopes: vec![MemoryScope::Personal],
                active_project: None,
                is_nvsr_fiction: false,
                max_output_tokens: 32,
                cancellation: CancellationToken::new(),
                operational_evidence: Vec::new(),
            },
            Some(ev_tx),
            Some(voice_tx),
        )
        .unwrap();

    assert_eq!(out1.accepted_text, "Hello world!");
    let mut streamed_deltas = Vec::new();
    let mut saw_completed = false;
    while let Ok(ev) = ev_rx.try_recv() {
        match ev.kind {
            SoulEventKind::TextDelta(d) => streamed_deltas.push(d),
            SoulEventKind::Completed => saw_completed = true,
            _ => {}
        }
    }
    assert_eq!(streamed_deltas, vec!["Hello ".to_string(), "world!".to_string()]);
    assert!(saw_completed);
    let voiced1 = voice_rx.try_recv().unwrap();
    assert_eq!(voiced1, "Hello world!");
    assert!(!voiced1.contains("SECRET_REASONING"));
    assert!(voice_rx.try_recv().is_err());

    // 2. Strict mode rejects unverified draft -> neither event_tx nor voice_tx receives SECRET_UNVERIFIED_DRAFT
    let mut cfg_strict = SoulConfig::default();
    cfg_strict.verification.mode = "strict".into();
    let coord_strict = SoulCoordinator::new(
        cfg_strict,
        SoulStore::open_in_memory().unwrap(),
        PersonaManager::load(dir.clone(), "personality.toml", None),
        embedder,
        None,
        sched,
    );
    let (ev_tx2, mut ev_rx2) = tokio::sync::mpsc::unbounded_channel();
    let (voice_tx2, mut voice_rx2) = tokio::sync::mpsc::unbounded_channel();
    let out2 = coord_strict
        .handle_turn_streaming(
            SoulTurnRequest {
                session_id: "s_strict_stream".into(),
                request_id: "r_strict_1".into(),
                turn_id: "t_strict_1".into(),
                user_message: "Check strict draft filtering".into(),
                allowed_scopes: vec![MemoryScope::Personal],
                active_project: None,
                is_nvsr_fiction: false,
                max_output_tokens: 32,
                cancellation: CancellationToken::new(),
                operational_evidence: Vec::new(),
            },
            Some(ev_tx2),
            Some(voice_tx2),
        )
        .unwrap();

    assert!(out2.draft_rejected);
    assert!(!out2.accepted_text.contains("SECRET_UNVERIFIED_DRAFT"));
    while let Ok(ev) = ev_rx2.try_recv() {
        if let SoulEventKind::TextDelta(d) = ev.kind {
            assert!(!d.contains("SECRET_UNVERIFIED_DRAFT"));
        }
    }
    let voiced2 = voice_rx2.try_recv().unwrap();
    assert_eq!(voiced2, out2.accepted_text);
    assert!(!voiced2.contains("SECRET_UNVERIFIED_DRAFT"));
    assert!(!voiced2.contains("STRICT_REASONING"));

    let _ = fs::remove_dir_all(&dir);
}
