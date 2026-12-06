use std::fs;
use std::sync::Arc;
use std::time::Duration;

use clara_soul::adapter::{
    AdapterError, CancellationToken, InferenceBackend, InferencePriority, InferenceRequest,
    OpenAiCompatibleConfig, OpenAiCompatibleSseBackend, SharedInferenceScheduler, SoulEventKind,
};
use clara_soul::config::{PersonaManager, SoulConfig};
use clara_soul::coordinator::{SoulCoordinator, SoulTurnRequest};
use clara_soul::embeddings::LexicalOnlyProvider;
use clara_soul::memory::{ContextMessage, MemoryScope};
use clara_soul::storage::SoulStore;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::temp_dir;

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
