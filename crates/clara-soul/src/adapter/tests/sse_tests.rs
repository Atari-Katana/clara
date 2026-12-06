use std::sync::mpsc;
use std::time::Duration;

use serde_json::Value;
use tokio::io::AsyncWriteExt;

use crate::memory::ContextMessage;

use super::super::{
    AdapterError, CancellationToken, InferenceBackend, InferencePriority, InferenceRequest,
    OpenAiCompatibleConfig, OpenAiCompatibleSseBackend, SoulEventKind, SseUtf8Decoder,
};
use super::{mk_req, read_full_http_request, read_http_request, spawn_http_server};

#[test]
fn sse_decoder_handles_crlf_split_utf8_and_ollama_ndjson() {
    let mut sse = SseUtf8Decoder::default();
    let raw = b"data: Hello \xF0\x9F\x9A\x80\r\n\r\ndata: world\r\n\r\n";
    assert!(sse.push_bytes(&raw[..14]).unwrap().is_empty());
    assert_eq!(sse.push_bytes(&raw[14..]).unwrap(), vec!["Hello 🚀", "world"]);
    assert!(!sse.has_pending_bytes());

    let mut ndjson = SseUtf8Decoder::default();
    let line1 = b"{\"message\":{\"content\":\"hi \xF0\x9F";
    let line2 = b"\x9A\x80\"},\"done\":false}\n{\"done\":true}";
    assert!(ndjson.push_sse_or_ndjson_bytes(line1).unwrap().is_empty());
    let out = ndjson.push_sse_or_ndjson_bytes(line2).unwrap();
    assert_eq!(out, vec!["{\"message\":{\"content\":\"hi 🚀\"},\"done\":false}"]);
    let tail = ndjson.finish().unwrap();
    assert_eq!(tail, vec!["{\"done\":true}"]);
}

#[test]
fn openai_compatible_sse_backend_parses_reasoning_utf8_and_usage() {
    let url = spawn_http_server(|mut stream| async move {
        read_http_request(&mut stream).await;
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        stream.write_all(headers.as_bytes()).await.unwrap();

        // Chunk 1: reasoning_content + start of 4-byte emoji split across TCP writes
        let c1 = b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step1\",\"content\":\"Hi \xF0\x9F";
        let c2 = b"\x9A\x80\"}}]}\n\n";
        stream.write_all(c1).await.unwrap();
        stream.flush().await.unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
        stream.write_all(c2).await.unwrap();
        stream.flush().await.unwrap();

        let c3 = b"data: {\"choices\":[{\"delta\":{\"content\":\"!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":19,\"completion_tokens\":7}}\n\ndata: [DONE]\n\n";
        stream.write_all(c3).await.unwrap();
        stream.flush().await.unwrap();
    });

    let cfg = OpenAiCompatibleConfig {
        base_url: url,
        model: "local-test".into(),
        ..Default::default()
    };
    let backend = OpenAiCompatibleSseBackend::new(cfg).unwrap();
    let mut events = Vec::new();
    let resp = backend
        .infer_streaming(
            &mk_req("sse_1", InferencePriority::Interactive, CancellationToken::new()),
            &mut |ev| events.push(ev),
        )
        .unwrap();

    assert_eq!(resp.backend, "OpenAiCompatibleSse");
    assert_eq!(resp.text, "Hi 🚀!");
    assert_eq!(resp.reasoning_meta.as_deref(), Some("step1"));
    assert_eq!(resp.prompt_tokens, 19);
    assert_eq!(resp.completion_tokens, 7);
    assert!(resp.exact_token_counts);
    assert!(resp.ttft_ms <= resp.total_ms + 1.0);
    assert!(events
        .iter()
        .any(|e| matches!(e, SoulEventKind::ReasoningMeta(r) if r == "step1")));
    assert!(events.iter().any(|e| matches!(
        e,
        SoulEventKind::Usage {
            prompt_tokens: 19,
            completion_tokens: 7,
            exact: true
        }
    )));
}

#[test]
fn openai_compatible_sse_backend_handles_ollama_ndjson() {
    let base = spawn_http_server(|mut stream| async move {
        read_http_request(&mut stream).await;
        let body = concat!(
            "{\"message\":{\"role\":\"assistant\",\"thinking\":\"plan\",\"content\":\"Hello \"},\"done\":false}\n",
            "{\"message\":{\"role\":\"assistant\",\"content\":\"Clara\"},\"done\":false}\n",
            "{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"prompt_eval_count\":31,\"eval_count\":5}\n"
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
    });

    let cfg = OpenAiCompatibleConfig {
        base_url: format!("{base}/api/chat"),
        model: "llama3.2".into(),
        ..Default::default()
    };
    let backend = OpenAiCompatibleSseBackend::new(cfg).unwrap();
    let resp = backend
        .infer(&mk_req(
            "ollama_1",
            InferencePriority::Interactive,
            CancellationToken::new(),
        ))
        .unwrap();

    assert_eq!(resp.text, "Hello Clara");
    assert_eq!(resp.reasoning_meta.as_deref(), Some("plan"));
    assert_eq!(resp.prompt_tokens, 31);
    assert_eq!(resp.completion_tokens, 5);
    assert!(resp.exact_token_counts);
}

#[test]
fn openai_compatible_sse_backend_aborts_mid_stream_on_cancellation() {
    let (hold_tx, hold_rx) = tokio::sync::oneshot::channel::<()>();
    let url = spawn_http_server(|mut stream| async move {
        read_http_request(&mut stream).await;
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n";
        stream.write_all(head.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
        let _ = hold_rx.await;
    });

    let cfg = OpenAiCompatibleConfig {
        base_url: url,
        model: "local-test".into(),
        request_timeout_ms: 30_000,
        ..Default::default()
    };
    let backend = OpenAiCompatibleSseBackend::new(cfg).unwrap();
    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();

    let err = backend
        .infer_streaming(
            &mk_req("cancel_mid", InferencePriority::Interactive, cancel),
            &mut |ev| {
                if matches!(ev, SoulEventKind::TextDelta(ref s) if s == "first") {
                    cancel_trigger.cancel();
                }
            },
        )
        .unwrap_err();
    let _ = hold_tx.send(());
    assert_eq!(err, AdapterError::Cancelled);
}

#[test]
fn openai_compatible_sse_backend_enforces_zero_retries_on_side_effect_tool_calls() {
    let url = spawn_http_server(|mut stream| async move {
        read_http_request(&mut stream).await;
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
        let sse_frame = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}}]}}]}\n\n";
        let chunk = format!("{:x}\r\n{}\r\n", sse_frame.len(), sse_frame);
        stream.write_all(headers.as_bytes()).await.unwrap();
        stream.write_all(chunk.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
        // Intentionally drop socket WITHOUT sending chunked `0\r\n\r\n` terminator or `[DONE]`.
    });

    let cfg = OpenAiCompatibleConfig {
        base_url: url,
        model: "local-test".into(),
        max_retries: 3,
        ..Default::default()
    };
    let backend = OpenAiCompatibleSseBackend::new(cfg).unwrap();
    let mut tool_fragments = Vec::new();
    let err = backend
        .infer_streaming(
            &mk_req("tool_abort", InferencePriority::Interactive, CancellationToken::new()),
            &mut |ev| {
                if let SoulEventKind::ToolCallFragment(frag) = ev {
                    tool_fragments.push(frag);
                }
            },
        )
        .unwrap_err();

    assert!(matches!(err, AdapterError::BackendFailure(_)));
    assert_eq!(tool_fragments.len(), 1);
    assert_eq!(backend.requests_sent(), 1);
}

#[test]
fn openai_sse_captures_trailing_usage_after_finish_reason_and_maps_context_data_role() {
    let (body_tx, body_rx) = mpsc::channel::<String>();
    let url = spawn_http_server(move |mut stream| async move {
        let raw = read_full_http_request(&mut stream).await;
        let raw_str = String::from_utf8_lossy(&raw);
        let body = raw_str.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
        let _ = body_tx.send(body);

        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        stream.write_all(headers.as_bytes()).await.unwrap();
        let c1 = b"data: {\"choices\":[{\"delta\":{\"content\":\"Verified\"},\"finish_reason\":\"stop\"}],\"usage\":null}\n\n";
        stream.write_all(c1).await.unwrap();
        stream.flush().await.unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
        let c2 = b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":42,\"completion_tokens\":9}}\n\ndata: [DONE]\n\n";
        stream.write_all(c2).await.unwrap();
        stream.flush().await.unwrap();
    });

    let cfg = OpenAiCompatibleConfig {
        base_url: url,
        model: "local-test".into(),
        ..Default::default()
    };
    let backend = OpenAiCompatibleSseBackend::new(cfg).unwrap();
    let req = InferenceRequest {
        request_id: "sse_usage_role".into(),
        priority: InferencePriority::Interactive,
        messages: vec![
            ContextMessage {
                role: "system".into(),
                content: "System policy".into(),
            },
            ContextMessage {
                role: "context_data".into(),
                content: "Attributed memory & document excerpts".into(),
            },
            ContextMessage {
                role: "user".into(),
                content: "Check facts".into(),
            },
        ],
        max_new_tokens: 32,
        temperature: 0.0,
        cancellation: CancellationToken::new(),
    };

    let mut events = Vec::new();
    let resp = backend
        .infer_streaming(&req, &mut |ev| events.push(ev))
        .unwrap();

    let sent_json: Value = serde_json::from_str(&body_rx.recv().unwrap()).unwrap();
    let sent_roles: Vec<&str> = sent_json["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(sent_roles, vec!["system", "user", "user"]);

    assert_eq!(resp.text, "Verified");
    assert_eq!(resp.prompt_tokens, 42);
    assert_eq!(resp.completion_tokens, 9);
    assert!(resp.exact_token_counts);
    assert!(events.iter().any(|e| matches!(
        e,
        SoulEventKind::Usage {
            prompt_tokens: 42,
            completion_tokens: 9,
            exact: true
        }
    )));
}

#[test]
fn sse_decoder_handles_multiline_json_and_rejects_html_and_cancellation_is_race_free() {
    // Multi-line pretty JSON parses cleanly without failing on line 1.
    let mut dec = SseUtf8Decoder::default();
    let pretty = b"{\n  \"choices\": [{\"message\": {\"content\": \"ok\"}}]\n}";
    assert!(dec.push_sse_or_ndjson_bytes(&pretty[..12]).unwrap().is_empty());
    assert!(dec.push_sse_or_ndjson_bytes(&pretty[12..]).unwrap().is_empty());
    let frames = dec.finish().unwrap();
    assert_eq!(frames.len(), 1);

    // Non-SSE / non-JSON 200 OK HTML body errors instead of silently returning empty.
    let mut html_dec = SseUtf8Decoder::default();
    assert!(html_dec
        .push_sse_or_ndjson_bytes(b"<html>502 Bad Gateway</html>")
        .unwrap()
        .is_empty());
    assert!(html_dec.finish().is_err());

    // CancellationToken::cancelled wakes reliably even when cancel() happens right after creation.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        for _ in 0..16 {
            let tok = CancellationToken::new();
            let tok_c = tok.clone();
            let waiter = tokio::spawn(async move { tok.cancelled().await });
            tokio::task::yield_now().await;
            tok_c.cancel();
            tokio::time::timeout(std::time::Duration::from_millis(200), waiter)
                .await
                .expect("cancelled waiter timed out")
                .unwrap();
        }
    });
}
