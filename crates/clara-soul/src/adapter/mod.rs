//! Shared inference scheduler, versioned SoulEvent protocol, SSE/UTF-8 decoder,
//! OpenAI/llama.cpp/Ollama SSE streaming backend, and Dreadnought serving adapter
//! (`BpeTokenizer` + `RadixCache` + `RotorQuant` + `EAGLE-3`).

mod dreadnought;
#[cfg(feature = "cuda")]
mod dreadnought_cuda;
mod dreadnought_stream;
mod openai;
mod openai_stream;
mod scheduler;
mod sse;

#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use crate::memory::ContextMessage;
use crate::verification::EvidenceRef;

pub use self::dreadnought::DreadnoughtInferenceBackend;
pub use self::openai::{OpenAiCompatibleConfig, OpenAiCompatibleSseBackend};
#[cfg(any(test, feature = "test-utils"))]
pub use self::scheduler::ScriptedTestBackend;
pub use self::scheduler::{ScheduledVerificationClient, SharedInferenceScheduler};
pub use self::sse::SseUtf8Decoder;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum InferencePriority {
    Interactive = 0,
    Verification = 1,
    Background = 2,
}

impl InferencePriority {
    pub(super) fn rank(self) -> u8 {
        match self {
            InferencePriority::Interactive => 2,
            InferencePriority::Verification => 1,
            InferencePriority::Background => 0,
        }
    }
}

/// Cooperative cancellation token shared across scheduler, backends, and UI.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Asynchronously resolves when [`CancellationToken::cancel`] is triggered.
    pub async fn cancelled(&self) {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.is_cancelled() {
                return;
            }
            notified.await;
            if self.is_cancelled() {
                return;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub request_id: String,
    pub priority: InferencePriority,
    pub messages: Vec<ContextMessage>,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub cancellation: CancellationToken,
}

#[derive(Debug, Clone)]
pub struct InferenceResponse {
    pub backend: String,
    pub text: String,
    pub reasoning_meta: Option<String>,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub exact_token_counts: bool,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub kv_compression_ratio: Option<f64>,
    pub prefix_cache_hits: usize,
    pub draft_acceptance_rate: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdapterError {
    Cancelled,
    InvalidInput(String),
    BackendFailure(String),
    MalformedStructuredOutput(String),
}

impl std::fmt::Display for AdapterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AdapterError::Cancelled => write!(f, "inference request cancelled"),
            AdapterError::InvalidInput(msg) => write!(f, "invalid inference request: {msg}"),
            AdapterError::BackendFailure(msg) => write!(f, "inference backend failure: {msg}"),
            AdapterError::MalformedStructuredOutput(msg) => {
                write!(f, "malformed structured model output: {msg}")
            }
        }
    }
}

impl std::error::Error for AdapterError {}

/// Versioned runtime protocol event emitted during turn execution.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SoulEvent {
    pub schema_version: u16,
    pub seq: u64,
    pub session_id: String,
    pub request_id: String,
    pub turn_id: String,
    pub kind: SoulEventKind,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum SoulEventKind {
    Started,
    TextDelta(String),
    DraftReplaced(String),
    ReasoningMeta(String),
    ToolCallFragment(String),
    VerificationProgress(String),
    Citation(EvidenceRef),
    Usage {
        prompt_tokens: usize,
        completion_tokens: usize,
        exact: bool,
    },
    Completed,
    Cancelled,
    Failed(String),
}

/// Deduplicates and enforces strictly monotonic sequence numbers on streamed `SoulEvent`s.
#[derive(Debug, Default)]
pub struct EventStreamGuard {
    last_seq: Option<u64>,
    seen_seqs: HashSet<u64>,
    executed_side_effect_tools: HashSet<String>,
}

impl EventStreamGuard {
    pub fn accept(&mut self, event: &SoulEvent) -> bool {
        if self.seen_seqs.contains(&event.seq) {
            return false;
        }
        if let Some(prev) = self.last_seq {
            if event.seq <= prev {
                return false;
            }
        }
        self.seen_seqs.insert(event.seq);
        self.last_seq = Some(event.seq);
        true
    }

    /// Prevents re-executing a side-effecting tool call after a disconnect/retry.
    pub fn mark_side_effect_tool_once(&mut self, call_id: &str) -> bool {
        self.executed_side_effect_tools.insert(call_id.to_string())
    }
}

/// Normalizes internal context roles (`"context_data"`) to standard chat wire roles (`"user"`),
/// preserving explicit data framing without promoting untrusted excerpts to `"system"`.
pub(super) fn wire_role(role: &str) -> &str {
    match role {
        "context_data" => "user",
        other => other,
    }
}

/// Computes `PagedKvPool` page capacity for Dreadnought (`page_size = 4`) with headroom for
/// EAGLE-3 speculative draft lookahead and partial RadixCache prefix rounding.
pub(super) fn dreadnought_kv_max_pages(max_seq_len: usize) -> usize {
    (max_seq_len.min(4096).div_ceil(4) + 2).max(128)
}

/// Model transport abstraction executed behind [`SharedInferenceScheduler`].
pub trait InferenceBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn context_window(&self) -> usize;
    fn count_tokens(&self, text: &str) -> Option<usize>;
    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError>;

    /// Streaming inference entrypoint emitting live [`SoulEventKind`] deltas as tokens or HTTP SSE
    /// frames arrive. Default implementation delegates to [`InferenceBackend::infer`].
    fn infer_streaming(
        &self,
        req: &InferenceRequest,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) -> Result<InferenceResponse, AdapterError> {
        let resp = self.infer(req)?;
        if let Some(ref meta) = resp.reasoning_meta {
            on_event(SoulEventKind::ReasoningMeta(meta.clone()));
        }
        if !resp.text.is_empty() {
            on_event(SoulEventKind::TextDelta(resp.text.clone()));
        }
        on_event(SoulEventKind::Usage {
            prompt_tokens: resp.prompt_tokens,
            completion_tokens: resp.completion_tokens,
            exact: resp.exact_token_counts,
        });
        Ok(resp)
    }
}
