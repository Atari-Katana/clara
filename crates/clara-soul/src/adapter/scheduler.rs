use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashSet};
#[cfg(any(test, feature = "test-utils"))]
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
#[cfg(any(test, feature = "test-utils"))]
use std::time::Instant;

use crate::memory::ContextMessage;
use crate::retrieval::RetrievedEvidence;
use crate::verification::{
    ClaimCheckResult, ExtractedClaim, IndependentVerificationAnswer, VerificationModelClient,
};

use super::{
    AdapterError, CancellationToken, InferenceBackend, InferencePriority, InferenceRequest,
    InferenceResponse, SoulEventKind,
};

/// Deterministic test-only backend allowing scripted responses for CoVe, JSON errors,
/// and streaming/cancellation verification.
#[cfg(any(test, feature = "test-utils"))]
#[derive(Debug, Default)]
pub struct ScriptedTestBackend {
    pub context_limit: usize,
    pub responses: Mutex<VecDeque<Result<String, AdapterError>>>,
}

#[cfg(any(test, feature = "test-utils"))]
impl ScriptedTestBackend {
    pub fn new(context_limit: usize, scripted: Vec<Result<String, AdapterError>>) -> Self {
        Self {
            context_limit,
            responses: Mutex::new(scripted.into()),
        }
    }
}

#[cfg(any(test, feature = "test-utils"))]
impl InferenceBackend for ScriptedTestBackend {
    fn backend_name(&self) -> &'static str {
        "ScriptedTestBackend"
    }

    fn context_window(&self) -> usize {
        self.context_limit
    }

    fn count_tokens(&self, text: &str) -> Option<usize> {
        Some(text.chars().count().div_ceil(4) + 2)
    }

    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }
        let t0 = Instant::now();
        let next = self
            .responses
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Ok("Acknowledged.".to_string()))?;
        let completion_tokens = next.split_whitespace().count().max(1);
        Ok(InferenceResponse {
            backend: "ScriptedTestBackend".to_string(),
            text: next,
            reasoning_meta: Some("internal_test_reasoning_channel".to_string()),
            token_ids: (0..completion_tokens as u32).collect(),
            prompt_tokens: req.messages.iter().map(|m| m.content.len() / 4 + 2).sum(),
            completion_tokens,
            exact_token_counts: false,
            ttft_ms: t0.elapsed().as_secs_f64() * 1000.0,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            kv_compression_ratio: None,
            prefix_cache_hits: 0,
            draft_acceptance_rate: None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QueuedEntry {
    priority_rank: u8,
    seq: u64,
}

impl Ord for QueuedEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.priority_rank
            .cmp(&other.priority_rank)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for QueuedEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Default)]
struct SchedulerQueueState {
    active: bool,
    next_seq: u64,
    queue: BinaryHeap<QueuedEntry>,
    cancelled_seqs: HashSet<u64>,
}

impl SchedulerQueueState {
    fn prune_cancelled_top(&mut self) {
        while let Some(top) = self.queue.peek() {
            if self.cancelled_seqs.remove(&top.seq) {
                self.queue.pop();
            } else {
                break;
            }
        }
    }
}

struct InteractiveWaitingGuard<'a> {
    counter: &'a AtomicUsize,
    active: bool,
}

impl<'a> InteractiveWaitingGuard<'a> {
    fn new(counter: &'a AtomicUsize, is_interactive: bool) -> Self {
        if is_interactive {
            counter.fetch_add(1, Ordering::SeqCst);
        }
        Self {
            counter,
            active: is_interactive,
        }
    }

    fn release(&mut self) {
        if self.active {
            self.counter.fetch_sub(1, Ordering::SeqCst);
            self.active = false;
        }
    }
}

impl Drop for InteractiveWaitingGuard<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

struct ActiveDispatchGuard<'a> {
    state: &'a Mutex<SchedulerQueueState>,
    cv: &'a Condvar,
}

impl Drop for ActiveDispatchGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.active = false;
            guard.prune_cancelled_top();
            self.cv.notify_all();
        }
    }
}

/// Single shared inference scheduling authority for interactive, verification, and background work,
/// backed by a priority queue (`Interactive > Verification > Background`) with FIFO sequence
/// tie-breaking, condvar wakeups, and cooperative cancellation checks before and during queuing.
pub struct SharedInferenceScheduler {
    backend: Arc<dyn InferenceBackend>,
    queue_state: Mutex<SchedulerQueueState>,
    queue_cv: Condvar,
    interactive_waiting: AtomicUsize,
    total_dispatched: AtomicU64,
}

impl SharedInferenceScheduler {
    pub fn new(backend: Arc<dyn InferenceBackend>) -> Self {
        Self {
            backend,
            queue_state: Mutex::new(SchedulerQueueState::default()),
            queue_cv: Condvar::new(),
            interactive_waiting: AtomicUsize::new(0),
            total_dispatched: AtomicU64::new(0),
        }
    }

    pub fn backend(&self) -> &dyn InferenceBackend {
        &*self.backend
    }

    pub fn total_dispatched(&self) -> u64 {
        self.total_dispatched.load(Ordering::SeqCst)
    }

    /// Returns the number of requests currently waiting in the priority queue.
    pub fn queued_len(&self) -> usize {
        self.queue_state
            .lock()
            .map(|g| g.queue.len().saturating_sub(g.cancelled_seqs.len()))
            .unwrap_or(0)
    }

    /// Returns `true` when interactive chat work is waiting so background ingestion/summaries yield.
    pub fn should_background_yield(&self) -> bool {
        self.interactive_waiting.load(Ordering::SeqCst) > 0
    }

    /// Submits a request through the shared priority scheduler (`Interactive > Verification > Background`).
    pub fn submit(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
        self.submit_streaming(req, &mut |_| {})
    }

    /// Submits a streaming request through the shared priority scheduler, emitting live
    /// [`SoulEventKind`] deltas once dispatched.
    pub fn submit_streaming(
        &self,
        req: &InferenceRequest,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) -> Result<InferenceResponse, AdapterError> {
        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }

        let mut interactive_guard = InteractiveWaitingGuard::new(
            &self.interactive_waiting,
            req.priority == InferencePriority::Interactive,
        );

        let my_seq = {
            let _wait_span = tracing::info_span!(
                target: "clara_soul::adapter",
                "adapter.scheduler_wait"
            )
            .entered();
            let mut state = self
                .queue_state
                .lock()
                .map_err(|_| AdapterError::BackendFailure("scheduler lock poisoned".into()))?;
            if req.cancellation.is_cancelled() {
                return Err(AdapterError::Cancelled);
            }
            let seq = state.next_seq;
            state.next_seq = state.next_seq.wrapping_add(1);
            state.queue.push(QueuedEntry {
                priority_rank: req.priority.rank(),
                seq,
            });
            self.queue_cv.notify_all();

            loop {
                state.prune_cancelled_top();
                if req.cancellation.is_cancelled() {
                    state.cancelled_seqs.insert(seq);
                    state.prune_cancelled_top();
                    self.queue_cv.notify_all();
                    return Err(AdapterError::Cancelled);
                }

                let is_my_turn = !state.active
                    && state.queue.peek().map(|top| top.seq) == Some(seq);
                if is_my_turn {
                    state.queue.pop();
                    state.active = true;
                    break seq;
                }

                let (next_state, _) = self
                    .queue_cv
                    .wait_timeout(state, Duration::from_millis(5))
                    .map_err(|_| AdapterError::BackendFailure("scheduler lock poisoned".into()))?;
                state = next_state;
            }
        };

        interactive_guard.release();
        let _active_guard = ActiveDispatchGuard {
            state: &self.queue_state,
            cv: &self.queue_cv,
        };

        // Final pre-dispatch check after winning the queue slot.
        if req.cancellation.is_cancelled() {
            let _ = my_seq;
            return Err(AdapterError::Cancelled);
        }

        self.total_dispatched.fetch_add(1, Ordering::SeqCst);
        let _dispatch_span = tracing::info_span!(
            target: "clara_soul::adapter",
            "adapter.scheduler_dispatch"
        )
        .entered();
        self.backend.infer_streaming(req, on_event)
    }
}

/// Bridges [`SharedInferenceScheduler`] to [`VerificationModelClient`] so all CoVe
/// extraction, independent QA, and repair calls run through the single shared scheduler.
pub struct ScheduledVerificationClient {
    pub scheduler: Arc<SharedInferenceScheduler>,
    pub request_id: String,
    pub cancellation: CancellationToken,
}

impl VerificationModelClient for ScheduledVerificationClient {
    fn extract_claims(&self, candidate_answer: &str) -> Result<Vec<ExtractedClaim>, String> {
        let req = InferenceRequest {
            request_id: format!("{}:cove_extract", self.request_id),
            priority: InferencePriority::Verification,
            messages: vec![
                ContextMessage {
                    role: "system".into(),
                    content: "Extract checkable factual claims as a JSON array of ExtractedClaim objects.".into(),
                },
                ContextMessage {
                    role: "user".into(),
                    content: candidate_answer.to_string(),
                },
            ],
            max_new_tokens: 256,
            temperature: 0.0,
            cancellation: self.cancellation.clone(),
        };
        let resp = self.scheduler.submit(&req).map_err(|e| e.to_string())?;
        serde_json::from_str::<Vec<ExtractedClaim>>(&resp.text)
            .map_err(|e| format!("invalid JSON claims payload: {e}"))
    }

    fn verify_question_independently(
        &self,
        question: &str,
        attributed_evidence: &[RetrievedEvidence],
    ) -> Result<IndependentVerificationAnswer, String> {
        let ev_text: String = attributed_evidence
            .iter()
            .map(|e| format!("[{} rev={} loc={}] {}", e.source_id, e.source_revision, e.locator, e.text))
            .collect::<Vec<_>>()
            .join("\n");
        let req = InferenceRequest {
            request_id: format!("{}:cove_verify", self.request_id),
            priority: InferencePriority::Verification,
            messages: vec![
                ContextMessage {
                    role: "system".into(),
                    content: "Answer ONLY from the attributed evidence below as JSON {supported, contradicted, rationale}.".into(),
                },
                ContextMessage {
                    role: "user".into(),
                    content: format!("Question: {question}\n\nAttributed evidence:\n{ev_text}"),
                },
            ],
            max_new_tokens: 128,
            temperature: 0.0,
            cancellation: self.cancellation.clone(),
        };
        let resp = self.scheduler.submit(&req).map_err(|e| e.to_string())?;
        serde_json::from_str::<IndependentVerificationAnswer>(&resp.text)
            .map_err(|e| format!("invalid JSON verification answer: {e}"))
    }

    fn revise_answer(
        &self,
        candidate_answer: &str,
        checks: &[ClaimCheckResult],
    ) -> Result<String, String> {
        let summary = serde_json::to_string(checks).unwrap_or_else(|_| "[]".into());
        let req = InferenceRequest {
            request_id: format!("{}:cove_revise", self.request_id),
            priority: InferencePriority::Verification,
            messages: vec![
                ContextMessage {
                    role: "system".into(),
                    content: "Revise the answer to keep only supported claims and state uncertainty honestly.".into(),
                },
                ContextMessage {
                    role: "user".into(),
                    content: format!("Draft: {candidate_answer}\n\nChecks: {summary}"),
                },
            ],
            max_new_tokens: 256,
            temperature: 0.0,
            cancellation: self.cancellation.clone(),
        };
        let resp = self.scheduler.submit(&req).map_err(|e| e.to_string())?;
        Ok(resp.text)
    }
}
