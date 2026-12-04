//! Shared inference scheduler, versioned SoulEvent protocol, SSE/UTF-8 decoder,
//! and Dreadnought serving adapter (`RadixCache` + `RotorQuant` + `EAGLE-3`).

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use dreadnought::engine::fnv1a_logits_hash;
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::serving::{DreadnoughtServingEngine, RotorQuantPageCodec};
use dreadnought_rotorquant::Mode as RotorQuantMode;
use dreadnought_spec::eagle3::{Eagle3Config, Eagle3DraftHead};
use serde::{Deserialize, Serialize};

use crate::memory::ContextMessage;
use crate::retrieval::RetrievedEvidence;
use crate::verification::{
    ClaimCheckResult, EvidenceRef, ExtractedClaim, IndependentVerificationAnswer,
    VerificationModelClient,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum InferencePriority {
    Interactive = 0,
    Verification = 1,
    Background = 2,
}

/// Cooperative cancellation token shared across scheduler and UI.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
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

/// Stateful decoder handling partial multi-byte UTF-8 sequences and split SSE frames.
#[derive(Debug, Default)]
pub struct SseUtf8Decoder {
    utf8_buf: Vec<u8>,
    line_buf: String,
}

impl SseUtf8Decoder {
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<String>, AdapterError> {
        self.utf8_buf.extend_from_slice(chunk);
        let valid_up_to = match std::str::from_utf8(&self.utf8_buf) {
            Ok(s) => s.len(),
            Err(e) => {
                if e.error_len().is_some() {
                    return Err(AdapterError::BackendFailure("invalid UTF-8 sequence in stream".into()));
                }
                e.valid_up_to()
            }
        };

        if valid_up_to > 0 {
            let valid_str = std::str::from_utf8(&self.utf8_buf[..valid_up_to])
                .map_err(|e| AdapterError::BackendFailure(e.to_string()))?;
            self.line_buf.push_str(valid_str);
            self.utf8_buf.drain(..valid_up_to);
        }

        let mut frames = Vec::new();
        while let Some(pos) = self.line_buf.find("\n\n") {
            let block: String = self.line_buf.drain(..pos + 2).collect();
            let mut data_lines = Vec::new();
            for line in block.lines() {
                if let Some(rest) = line.strip_prefix("data:") {
                    data_lines.push(rest.trim_start());
                }
            }
            if !data_lines.is_empty() {
                frames.push(data_lines.join("\n"));
            }
        }
        Ok(frames)
    }

    pub fn has_pending_bytes(&self) -> bool {
        !self.utf8_buf.is_empty() || !self.line_buf.is_empty()
    }
}

/// Model transport abstraction executed behind [`SharedInferenceScheduler`].
pub trait InferenceBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn context_window(&self) -> usize;
    fn count_tokens(&self, text: &str) -> Option<usize>;
    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError>;
}

/// Concrete Dreadnought serving backend (`dreadnought-core` RadixCache +
/// `dreadnought-rotorquant` KV compression + `dreadnought-spec` EAGLE-3).
pub struct DreadnoughtInferenceBackend {
    config: TransformerConfig,
    rotor_mode: RotorQuantMode,
    serving: Mutex<DreadnoughtServingEngine<RotorQuantPageCodec>>,
    draft: Mutex<Eagle3DraftHead>,
    spec_cfg: Eagle3Config,
}

impl DreadnoughtInferenceBackend {
    pub fn new(rotor_mode: RotorQuantMode, model_seed: u64, rotor_seed: u64) -> Self {
        let cfg = TransformerConfig::tiny_test();
        let model = TransformerModel::new_deterministic(cfg.clone(), model_seed);
        let serving = DreadnoughtServingEngine::new_with_rotorquant(
            model,
            4,
            128,
            4,
            rotor_mode,
            rotor_seed,
            0,
        );
        let draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
        let spec_cfg = Eagle3Config {
            draft_steps: 3,
            fusion_layers: vec![0, 1, 3],
            temperature: 0.0,
            seed: 7,
        };
        Self {
            config: cfg,
            rotor_mode,
            serving: Mutex::new(serving),
            draft: Mutex::new(draft),
            spec_cfg,
        }
    }

    fn encode_prompt_tokens(&self, messages: &[ContextMessage]) -> Vec<u32> {
        let mut tokens = Vec::new();
        let vocab = self.config.vocab_size as u32;
        for m in messages {
            for b in m.role.bytes().chain([b':']).chain(m.content.bytes()) {
                tokens.push((b as u32) % vocab);
            }
        }
        if tokens.is_empty() {
            tokens.push(1);
        }
        let max_prompt = self.config.max_seq_len.saturating_sub(16).max(1);
        if tokens.len() > max_prompt {
            let start = tokens.len() - max_prompt;
            tokens = tokens[start..].to_vec();
        }
        tokens
    }
}

impl InferenceBackend for DreadnoughtInferenceBackend {
    fn backend_name(&self) -> &'static str {
        "Dreadnought"
    }

    fn context_window(&self) -> usize {
        self.config.max_seq_len * 4 // character-budget compatible wrapper over tiny_test window
    }

    fn count_tokens(&self, text: &str) -> Option<usize> {
        Some(text.bytes().len().min(self.config.max_seq_len).max(1))
    }

    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }
        let t0 = Instant::now();
        let prompt_tokens = self.encode_prompt_tokens(&req.messages);
        let max_new = req
            .max_new_tokens
            .min(self.config.max_seq_len.saturating_sub(prompt_tokens.len()))
            .max(1);

        let mut serving = self
            .serving
            .lock()
            .map_err(|_| AdapterError::BackendFailure("Dreadnought serving mutex poisoned".into()))?;
        let mut draft = self
            .draft
            .lock()
            .map_err(|_| AdapterError::BackendFailure("Dreadnought draft mutex poisoned".into()))?;

        let mut spec_cfg = self.spec_cfg.clone();
        spec_cfg.temperature = req.temperature;

        let (tokens, logits, stats) = serving.serve_speculative(
            &prompt_tokens,
            max_new,
            None,
            &mut *draft,
            &spec_cfg,
        );
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }

        let kv_ratio = serving.pool_compression_ratio();
        let prefix_hits = serving.inner().scheduler().radix().prefix_hits();
        let logits_hash = fnv1a_logits_hash(&logits);

        let text = format!(
            "[Dreadnought engine={} mode={} logits_hash=0x{:016x} tokens={:?} kv_ratio={:.2}x prefix_hits={} draft_acc={:.1}%]",
            "Dreadnought",
            self.rotor_mode.name(),
            logits_hash,
            tokens,
            kv_ratio,
            prefix_hits,
            stats.acceptance_rate() * 100.0
        );

        Ok(InferenceResponse {
            backend: "Dreadnought".to_string(),
            text,
            reasoning_meta: Some(format!(
                "Dreadnought verify_rounds={} drafted={} accepted={}",
                stats.verify_rounds, stats.total_drafted, stats.total_accepted
            )),
            completion_tokens: tokens.len(),
            token_ids: tokens,
            prompt_tokens: prompt_tokens.len(),
            exact_token_counts: true,
            ttft_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            kv_compression_ratio: Some(kv_ratio),
            prefix_cache_hits: prefix_hits,
            draft_acceptance_rate: Some(stats.acceptance_rate()),
        })
    }
}

/// Deterministic test-only backend allowing scripted responses for CoVe, JSON errors,
/// and streaming/cancellation verification.
#[derive(Debug, Default)]
pub struct ScriptedTestBackend {
    pub context_limit: usize,
    pub responses: Mutex<VecDeque<Result<String, AdapterError>>>,
}

impl ScriptedTestBackend {
    pub fn new(context_limit: usize, scripted: Vec<Result<String, AdapterError>>) -> Self {
        Self {
            context_limit,
            responses: Mutex::new(scripted.into()),
        }
    }
}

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

/// Single shared inference scheduling authority for interactive, verification, and background work.
pub struct SharedInferenceScheduler {
    backend: Arc<dyn InferenceBackend>,
    execution_lock: Mutex<()>,
    interactive_waiting: AtomicUsize,
    total_dispatched: AtomicU64,
}

impl SharedInferenceScheduler {
    pub fn new(backend: Arc<dyn InferenceBackend>) -> Self {
        Self {
            backend,
            execution_lock: Mutex::new(()),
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

    /// Returns `true` when interactive chat work is waiting so background ingestion/summaries yield.
    pub fn should_background_yield(&self) -> bool {
        self.interactive_waiting.load(Ordering::SeqCst) > 0
    }

    /// Submits a request through the shared scheduler, prioritizing interactive turns over
    /// background work and honoring cooperative cancellation.
    pub fn submit(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }
        if req.priority == InferencePriority::Interactive {
            self.interactive_waiting.fetch_add(1, Ordering::SeqCst);
        } else if req.priority == InferencePriority::Background && self.should_background_yield() {
            std::thread::yield_now();
        }

        let guard = self.execution_lock.lock();
        if req.priority == InferencePriority::Interactive {
            self.interactive_waiting.fetch_sub(1, Ordering::SeqCst);
        }
        let _guard = guard.map_err(|_| AdapterError::BackendFailure("scheduler lock poisoned".into()))?;
        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }
        self.total_dispatched.fetch_add(1, Ordering::SeqCst);
        self.backend.infer(req)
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
