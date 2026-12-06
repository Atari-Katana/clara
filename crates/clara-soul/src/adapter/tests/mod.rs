mod dreadnought_tests;
mod scheduler_tests;
mod sse_tests;

use std::future::Future;
use std::sync::{mpsc, Mutex};

use tokio::io::AsyncReadExt;
use tokio::net::TcpListener;
use tokio::runtime::Builder as RuntimeBuilder;

use crate::memory::ContextMessage;

use super::{
    AdapterError, CancellationToken, InferenceBackend, InferencePriority, InferenceRequest,
    InferenceResponse,
};

pub(super) struct BlockingOrderBackend {
    pub(super) started_first: mpsc::Sender<()>,
    pub(super) release_first: Mutex<Option<mpsc::Receiver<()>>>,
    pub(super) order: Mutex<Vec<String>>,
}

impl InferenceBackend for BlockingOrderBackend {
    fn backend_name(&self) -> &'static str {
        "BlockingOrderBackend"
    }

    fn context_window(&self) -> usize {
        4096
    }

    fn count_tokens(&self, text: &str) -> Option<usize> {
        Some(text.len().max(1))
    }

    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
        if let Some(rx) = self.release_first.lock().unwrap().take() {
            let _ = self.started_first.send(());
            let _ = rx.recv();
        }
        self.order.lock().unwrap().push(req.request_id.clone());
        Ok(InferenceResponse {
            backend: "BlockingOrderBackend".into(),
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

pub(super) fn mk_req(
    id: &str,
    priority: InferencePriority,
    cancel: CancellationToken,
) -> InferenceRequest {
    InferenceRequest {
        request_id: id.into(),
        priority,
        messages: vec![ContextMessage {
            role: "user".into(),
            content: id.into(),
        }],
        max_new_tokens: 16,
        temperature: 0.0,
        cancellation: cancel,
    }
}

pub(super) fn spawn_http_server<F, Fut>(handler: F) -> String
where
    F: FnOnce(tokio::net::TcpStream) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send,
{
    let rt = RuntimeBuilder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        rt.block_on(async move {
            if let Ok((stream, _)) = listener.accept().await {
                handler(stream).await;
            }
        });
    });
    format!("http://{addr}")
}

pub(super) async fn read_http_request(stream: &mut tokio::net::TcpStream) {
    let mut buf = [0u8; 4096];
    let mut total = Vec::new();
    loop {
        let n = stream.read(&mut buf).await.unwrap_or(0);
        if n == 0 {
            break;
        }
        total.extend_from_slice(&buf[..n]);
        if total.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
}

pub(super) async fn read_full_http_request(stream: &mut tokio::net::TcpStream) -> Vec<u8> {
    let mut buf = [0u8; 4096];
    let mut total = Vec::new();
    let mut header_end = None;
    let mut content_len = 0usize;
    loop {
        let n = stream.read(&mut buf).await.unwrap_or(0);
        if n == 0 {
            break;
        }
        total.extend_from_slice(&buf[..n]);
        if header_end.is_none() {
            if let Some(pos) = total.windows(4).position(|w| w == b"\r\n\r\n") {
                let end = pos + 4;
                header_end = Some(end);
                let hdr_str = String::from_utf8_lossy(&total[..end]);
                for line in hdr_str.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse::<usize>().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(end) = header_end {
            if total.len() >= end + content_len {
                break;
            }
        }
    }
    total
}
