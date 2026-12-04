//! Shared inference scheduler, versioned SoulEvent protocol, SSE/UTF-8 decoder,
//! OpenAI/llama.cpp/Ollama SSE streaming backend, and Dreadnought serving adapter
//! (`BpeTokenizer` + `RadixCache` + `RotorQuant` + `EAGLE-3`).

use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashSet};
#[cfg(any(test, feature = "test-utils"))]
use std::collections::VecDeque;
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use dreadnought::engine::fnv1a_logits_hash;
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::serving::{DreadnoughtServingEngine, RotorQuantPageCodec};
use dreadnought::tokenizer::BpeTokenizer;
use dreadnought_rotorquant::Mode as RotorQuantMode;
use dreadnought_spec::eagle3::{Eagle3Config, Eagle3DraftHead};
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::runtime::{Builder as RuntimeBuilder, Handle, Runtime, RuntimeFlavor};
use tokio::sync::Notify;

use crate::memory::{estimate_tokens, ContextMessage};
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

impl InferencePriority {
    fn rank(self) -> u8 {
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

/// Stateful decoder handling partial multi-byte UTF-8 sequences and split SSE / NDJSON frames.
#[derive(Debug, Default)]
pub struct SseUtf8Decoder {
    utf8_buf: Vec<u8>,
    line_buf: String,
    saw_sse_syntax: bool,
}

impl SseUtf8Decoder {
    fn decode_utf8_chunk(&mut self, chunk: &[u8]) -> Result<(), AdapterError> {
        self.utf8_buf.extend_from_slice(chunk);
        let valid_up_to = match std::str::from_utf8(&self.utf8_buf) {
            Ok(s) => s.len(),
            Err(e) => {
                if e.error_len().is_some() {
                    return Err(AdapterError::BackendFailure(
                        "invalid UTF-8 sequence in stream".into(),
                    ));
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
        Ok(())
    }

    fn next_sse_delimiter(buf: &str) -> Option<(usize, usize)> {
        let lf = buf.find("\n\n").map(|pos| (pos, 2));
        let crlf = buf.find("\r\n\r\n").map(|pos| (pos, 4));
        match (lf, crlf) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn extract_sse_block(block: &str) -> Option<String> {
        let mut data_lines = Vec::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim_start());
            }
        }
        if data_lines.is_empty() {
            None
        } else {
            Some(data_lines.join("\n"))
        }
    }

    /// Feeds raw HTTP chunk bytes and extracts completed SSE `data:` frames.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<String>, AdapterError> {
        self.decode_utf8_chunk(chunk)?;

        let mut frames = Vec::new();
        while let Some((pos, delim_len)) = Self::next_sse_delimiter(&self.line_buf) {
            let block: String = self.line_buf.drain(..pos + delim_len).collect();
            if let Some(data) = Self::extract_sse_block(&block) {
                frames.push(data);
            }
        }
        Ok(frames)
    }

    /// Feeds raw HTTP chunk bytes and extracts completed SSE `data:` frames or Ollama NDJSON lines.
    pub fn push_sse_or_ndjson_bytes(&mut self, chunk: &[u8]) -> Result<Vec<String>, AdapterError> {
        self.decode_utf8_chunk(chunk)?;

        let mut frames = Vec::new();
        loop {
            let trimmed = self.line_buf.trim_start_matches(['\r', '\n']);
            if trimmed.len() < self.line_buf.len() {
                let trim_offset = self.line_buf.len() - trimmed.len();
                self.line_buf.drain(..trim_offset);
            }
            if self.line_buf.is_empty() {
                break;
            }

            if !self.saw_sse_syntax && self.line_buf.starts_with('{') {
                if let Some(nl) = self.line_buf.find('\n') {
                    let line: String = self.line_buf.drain(..nl + 1).collect();
                    let json_line = line.trim();
                    if !json_line.is_empty() {
                        frames.push(json_line.to_string());
                    }
                    continue;
                }
                break;
            }

            if self.line_buf.starts_with("data:")
                || self.line_buf.starts_with("event:")
                || self.line_buf.starts_with("id:")
                || self.line_buf.starts_with("retry:")
                || self.line_buf.starts_with(':')
            {
                self.saw_sse_syntax = true;
            }

            if let Some((pos, delim_len)) = Self::next_sse_delimiter(&self.line_buf) {
                self.saw_sse_syntax = true;
                let block: String = self.line_buf.drain(..pos + delim_len).collect();
                if let Some(data) = Self::extract_sse_block(&block) {
                    frames.push(data);
                }
            } else {
                break;
            }
        }
        Ok(frames)
    }

    /// Flushes any remaining complete frame/line at EOF and rejects truncated trailing UTF-8.
    pub fn finish(&mut self) -> Result<Vec<String>, AdapterError> {
        if !self.utf8_buf.is_empty() {
            return Err(AdapterError::BackendFailure(
                "incomplete UTF-8 sequence at end of stream".into(),
            ));
        }
        let mut frames = Vec::new();
        let rem = self.line_buf.trim().to_string();
        self.line_buf.clear();
        if rem.is_empty() {
            return Ok(frames);
        }
        if let Some(data) = Self::extract_sse_block(&rem) {
            frames.push(data);
        } else if !self.saw_sse_syntax && rem.starts_with('{') {
            frames.push(rem);
        }
        Ok(frames)
    }

    pub fn has_pending_bytes(&self) -> bool {
        !self.utf8_buf.is_empty() || !self.line_buf.is_empty()
    }
}

/// Drains the longest valid UTF-8 prefix from `buf`, keeping any incomplete multi-byte trailing
/// sequence buffered for the next token while replacing invalid byte sequences with U+FFFD.
fn drain_valid_utf8_prefix(buf: &mut Vec<u8>) -> String {
    match std::str::from_utf8(buf) {
        Ok(s) => {
            let out = s.to_owned();
            buf.clear();
            out
        }
        Err(e) => {
            let valid_up_to = e.valid_up_to();
            let mut out = if valid_up_to > 0 {
                let s = std::str::from_utf8(&buf[..valid_up_to])
                    .expect("valid_up_to guarantees valid UTF-8")
                    .to_owned();
                buf.drain(..valid_up_to);
                s
            } else {
                String::new()
            };
            if let Some(err_len) = e.error_len() {
                let drain_len = err_len.min(buf.len());
                buf.drain(..drain_len);
                out.push('\u{FFFD}');
                if !buf.is_empty() {
                    out.push_str(&drain_valid_utf8_prefix(buf));
                }
            }
            out
        }
    }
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

/// Concrete Dreadnought serving backend (`dreadnought::tokenizer::BpeTokenizer` +
/// `dreadnought-core` RadixCache + `dreadnought-rotorquant` KV compression + `dreadnought-spec` EAGLE-3).
pub struct DreadnoughtInferenceBackend {
    config: TransformerConfig,
    tokenizer: BpeTokenizer,
    rotor_mode: RotorQuantMode,
    serving: Mutex<DreadnoughtServingEngine<RotorQuantPageCodec>>,
    draft: Mutex<Eagle3DraftHead>,
    spec_cfg: Eagle3Config,
}

impl DreadnoughtInferenceBackend {
    pub fn new(rotor_mode: RotorQuantMode, model_seed: u64, rotor_seed: u64) -> Self {
        let tokenizer = BpeTokenizer::default_byte_bpe();
        let cfg = TransformerConfig::tiny_byte_bpe(tokenizer.vocab_size());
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
            tokenizer,
            rotor_mode,
            serving: Mutex::new(serving),
            draft: Mutex::new(draft),
            spec_cfg,
        }
    }

    pub fn tokenizer(&self) -> &BpeTokenizer {
        &self.tokenizer
    }

    /// Constructs a [`DreadnoughtInferenceBackend`] from real F32/F16 Safetensors checkpoint bytes.
    pub fn from_safetensors(
        config: TransformerConfig,
        model_safetensors: &[u8],
        draft_safetensors: Option<&[u8]>,
        tokenizer: BpeTokenizer,
        rotor_mode: RotorQuantMode,
        rotor_seed: u64,
    ) -> Result<Self, AdapterError> {
        let model = TransformerModel::from_safetensors_bytes(config.clone(), model_safetensors)
            .map_err(|e| AdapterError::BackendFailure(format!("model safetensors load: {e}")))?;
        let fusion_layers = vec![
            0,
            config.num_layers / 2,
            config.num_layers.saturating_sub(1),
        ];
        let draft = match draft_safetensors {
            Some(bytes) => Eagle3DraftHead::from_safetensors_bytes(
                config.vocab_size,
                config.hidden_size,
                fusion_layers.len(),
                bytes,
                999,
            )
            .map_err(|e| AdapterError::BackendFailure(format!("draft safetensors load: {e}")))?,
            None => Eagle3DraftHead::new_deterministic(
                config.vocab_size,
                config.hidden_size,
                fusion_layers.len(),
                999,
            ),
        };
        let serving = DreadnoughtServingEngine::new_with_rotorquant(
            model,
            4,
            128,
            4,
            rotor_mode,
            rotor_seed,
            0,
        );
        let spec_cfg = Eagle3Config {
            draft_steps: 3,
            fusion_layers,
            temperature: 0.0,
            seed: 7,
        };
        Ok(Self {
            config,
            tokenizer,
            rotor_mode,
            serving: Mutex::new(serving),
            draft: Mutex::new(draft),
            spec_cfg,
        })
    }

    fn encode_prompt_tokens(&self, messages: &[ContextMessage]) -> Vec<u32> {
        let mut prompt = String::new();
        for m in messages {
            if !prompt.is_empty() {
                prompt.push('\n');
            }
            prompt.push_str(&m.role);
            prompt.push_str(": ");
            prompt.push_str(&m.content);
        }

        let mut tokens = self.tokenizer.encode(&prompt);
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
        self.config.max_seq_len * 4 // character-budget compatible wrapper over tiny_byte_bpe window
    }

    fn count_tokens(&self, text: &str) -> Option<usize> {
        Some(self.tokenizer.count_tokens(text).max(1))
    }

    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
        self.infer_streaming(req, &mut |_| {})
    }

    fn infer_streaming(
        &self,
        req: &InferenceRequest,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) -> Result<InferenceResponse, AdapterError> {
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

        let mut ttft_ms: Option<f64> = None;
        let mut pending_utf8: Vec<u8> = Vec::new();
        let tokenizer = &self.tokenizer;

        let (tokens, logits, stats) = serving.serve_speculative_streaming(
            &prompt_tokens,
            max_new,
            None,
            &mut *draft,
            &spec_cfg,
            &mut |tok_id, step| {
                if step == 0 || ttft_ms.is_none() {
                    ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                }
                if let Some(bytes) = tokenizer.token_bytes(tok_id) {
                    pending_utf8.extend_from_slice(bytes);
                    let delta = drain_valid_utf8_prefix(&mut pending_utf8);
                    if !delta.is_empty() {
                        on_event(SoulEventKind::TextDelta(delta));
                    }
                }
            },
        );
        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }

        if !pending_utf8.is_empty() {
            let tail = String::from_utf8_lossy(&pending_utf8).into_owned();
            pending_utf8.clear();
            if !tail.is_empty() {
                on_event(SoulEventKind::TextDelta(tail));
            }
        }

        let ttft_ms = ttft_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
        let text = self.tokenizer.decode(&tokens);
        let kv_ratio = serving.pool_compression_ratio();
        let prefix_hits = serving.inner().scheduler().radix().prefix_hits();
        let logits_hash = fnv1a_logits_hash(&logits);

        let reasoning_meta = format!(
            "Dreadnought mode={} logits_hash=0x{:016x} kv_ratio={:.2}x prefix_hits={} verify_rounds={} drafted={} accepted={}",
            self.rotor_mode.name(),
            logits_hash,
            kv_ratio,
            prefix_hits,
            stats.verify_rounds,
            stats.total_drafted,
            stats.total_accepted
        );
        on_event(SoulEventKind::ReasoningMeta(reasoning_meta.clone()));
        on_event(SoulEventKind::Usage {
            prompt_tokens: prompt_tokens.len(),
            completion_tokens: tokens.len(),
            exact: true,
        });

        Ok(InferenceResponse {
            backend: "Dreadnought".to_string(),
            text,
            reasoning_meta: Some(reasoning_meta),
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

/// Configuration for [`OpenAiCompatibleSseBackend`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OpenAiCompatibleConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub context_window: usize,
    pub connect_timeout_ms: u64,
    pub request_timeout_ms: u64,
    /// Optional retry limit for pre-response transport failures.
    /// Side-effecting tool calls and active streams always enforce zero automatic retries.
    pub max_retries: usize,
}

impl Default for OpenAiCompatibleConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:8080/v1".to_string(),
            model: "default".to_string(),
            api_key: None,
            context_window: 8192,
            connect_timeout_ms: 10_000,
            request_timeout_ms: 120_000,
            max_retries: 0,
        }
    }
}

impl OpenAiCompatibleConfig {
    /// Resolves the target chat completions endpoint URL for OpenAI, llama.cpp, or Ollama.
    pub fn endpoint_url(&self) -> String {
        let trimmed = self.base_url.trim().trim_end_matches('/');
        if trimmed.ends_with("/chat/completions") || trimmed.ends_with("/api/chat") {
            trimmed.to_string()
        } else if trimmed.ends_with("/v1") {
            format!("{trimmed}/chat/completions")
        } else {
            format!("{trimmed}/v1/chat/completions")
        }
    }
}

/// Live HTTP SSE / Ollama NDJSON streaming backend for OpenAI, llama.cpp, and Ollama servers.
pub struct OpenAiCompatibleSseBackend {
    config: OpenAiCompatibleConfig,
    client: Client,
    runtime: Option<Runtime>,
    requests_sent: AtomicU64,
}

impl Drop for OpenAiCompatibleSseBackend {
    fn drop(&mut self) {
        if let Some(rt) = self.runtime.take() {
            if Handle::try_current().is_ok() {
                rt.shutdown_background();
            }
        }
    }
}

impl OpenAiCompatibleSseBackend {
    pub fn new(config: OpenAiCompatibleConfig) -> Result<Self, AdapterError> {
        if config.base_url.trim().is_empty() {
            return Err(AdapterError::InvalidInput(
                "OpenAiCompatibleConfig.base_url cannot be empty".into(),
            ));
        }
        if config.model.trim().is_empty() {
            return Err(AdapterError::InvalidInput(
                "OpenAiCompatibleConfig.model cannot be empty".into(),
            ));
        }
        if config.context_window == 0 {
            return Err(AdapterError::InvalidInput(
                "OpenAiCompatibleConfig.context_window must be > 0".into(),
            ));
        }

        let mut builder = Client::builder()
            .connect_timeout(Duration::from_millis(config.connect_timeout_ms.max(100)));
        if config.request_timeout_ms > 0 {
            builder = builder.timeout(Duration::from_millis(config.request_timeout_ms));
        }
        let client = builder.build().map_err(|e| {
            AdapterError::BackendFailure(format!("failed to construct HTTP client: {e}"))
        })?;

        let runtime = RuntimeBuilder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .map_err(|e| {
                AdapterError::BackendFailure(format!("failed to construct Tokio runtime: {e}"))
            })?;

        Ok(Self {
            config,
            client,
            runtime: Some(runtime),
            requests_sent: AtomicU64::new(0),
        })
    }

    pub fn config(&self) -> &OpenAiCompatibleConfig {
        &self.config
    }

    pub fn requests_sent(&self) -> u64 {
        self.requests_sent.load(Ordering::SeqCst)
    }

    fn runtime_ref(&self) -> Result<&Runtime, AdapterError> {
        self.runtime
            .as_ref()
            .ok_or_else(|| AdapterError::BackendFailure("Tokio runtime unavailable".into()))
    }

    fn run_blocking<F, T>(&self, fut: F) -> Result<T, AdapterError>
    where
        F: Future<Output = Result<T, AdapterError>> + Send,
        T: Send,
    {
        match Handle::try_current() {
            Ok(handle) => match handle.runtime_flavor() {
                RuntimeFlavor::MultiThread => tokio::task::block_in_place(|| handle.block_on(fut)),
                RuntimeFlavor::CurrentThread => {
                    let rt = self.runtime_ref()?;
                    std::thread::scope(|s| {
                        s.spawn(|| rt.block_on(fut))
                            .join()
                            .map_err(|_| {
                                AdapterError::BackendFailure("SSE worker thread panicked".into())
                            })?
                    })
                }
                _ => self.runtime_ref()?.block_on(fut),
            },
            Err(_) => self.runtime_ref()?.block_on(fut),
        }
    }

    fn request_has_tool_context(req: &InferenceRequest) -> bool {
        req.messages.iter().any(|m| {
            m.role == "tool"
                || m.content.contains("[tool_call ")
                || m.content.contains("[tool_result ")
        })
    }

    async fn execute_streaming_request(
        &self,
        req: &InferenceRequest,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) -> Result<InferenceResponse, AdapterError> {
        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }

        let endpoint = self.config.endpoint_url();
        let is_ollama_native = endpoint.ends_with("/api/chat");
        let messages_json: Vec<Value> = req
            .messages
            .iter()
            .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
            .collect();

        let body = if is_ollama_native {
            serde_json::json!({
                "model": self.config.model,
                "messages": messages_json,
                "stream": true,
                "options": {
                    "num_predict": req.max_new_tokens,
                    "temperature": req.temperature,
                }
            })
        } else {
            serde_json::json!({
                "model": self.config.model,
                "messages": messages_json,
                "max_tokens": req.max_new_tokens,
                "temperature": req.temperature,
                "stream": true,
                "stream_options": { "include_usage": true },
            })
        };

        let retries_allowed = if Self::request_has_tool_context(req) {
            0
        } else {
            self.config.max_retries
        };

        let t0 = Instant::now();
        let mut attempt = 0usize;
        let response = loop {
            if req.cancellation.is_cancelled() {
                return Err(AdapterError::Cancelled);
            }
            self.requests_sent.fetch_add(1, Ordering::SeqCst);

            let mut http_req = self
                .client
                .post(&endpoint)
                .header("Accept", "text/event-stream, application/x-ndjson, application/json")
                .json(&body);
            if let Some(ref key) = self.config.api_key {
                if !key.trim().is_empty() {
                    http_req = http_req.bearer_auth(key.trim());
                }
            }

            let send_res = tokio::select! {
                biased;
                _ = req.cancellation.cancelled() => return Err(AdapterError::Cancelled),
                res = http_req.send() => res,
            };

            match send_res {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        break resp;
                    }
                    let err_body = tokio::select! {
                        biased;
                        _ = req.cancellation.cancelled() => return Err(AdapterError::Cancelled),
                        text = resp.text() => text.unwrap_or_default(),
                    };
                    let truncated: String = err_body.chars().take(512).collect();
                    if status.is_server_error() && attempt < retries_allowed {
                        attempt += 1;
                        continue;
                    }
                    return Err(AdapterError::BackendFailure(format!(
                        "HTTP {status}: {truncated}"
                    )));
                }
                Err(err) => {
                    if attempt < retries_allowed {
                        attempt += 1;
                        continue;
                    }
                    return Err(AdapterError::BackendFailure(format!(
                        "HTTP request failed: {err}"
                    )));
                }
            }
        };

        // Once streaming begins, zero automatic retries are permitted under any circumstance
        // (particularly after side-effecting tool_calls deltas).
        let mut state = StreamParseState {
            t0,
            ttft_ms: None,
            text: String::new(),
            reasoning: String::new(),
            exact_usage: None,
            saw_done_marker: false,
            saw_tool_call: false,
        };
        let mut decoder = SseUtf8Decoder::default();
        let mut byte_stream = response.bytes_stream();

        loop {
            let next_chunk = tokio::select! {
                biased;
                _ = req.cancellation.cancelled() => return Err(AdapterError::Cancelled),
                chunk = byte_stream.next() => chunk,
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };
            let chunk = chunk_res.map_err(|e| {
                AdapterError::BackendFailure(format!("HTTP stream interrupted: {e}"))
            })?;

            let frames = decoder.push_sse_or_ndjson_bytes(&chunk)?;
            for frame in frames {
                if req.cancellation.is_cancelled() {
                    return Err(AdapterError::Cancelled);
                }
                Self::process_payload_frame(&frame, &mut state, on_event)?;
                if state.saw_done_marker {
                    break;
                }
            }
            if state.saw_done_marker {
                break;
            }
        }

        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }

        if !state.saw_done_marker {
            let tail_frames = decoder.finish()?;
            for frame in tail_frames {
                Self::process_payload_frame(&frame, &mut state, on_event)?;
                if state.saw_done_marker {
                    break;
                }
            }
        }

        // If the stream emitted a tool_call fragment and dropped before a clean finish/done marker,
        // surface BackendFailure explicitly (with zero automatic retries).
        if state.saw_tool_call && !state.saw_done_marker {
            return Err(AdapterError::BackendFailure(
                "stream ended mid-tool-call without completion marker (zero retries enforced)"
                    .into(),
            ));
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = state.ttft_ms.unwrap_or(total_ms);
        let (prompt_tokens, completion_tokens, exact_token_counts) = match state.exact_usage {
            Some((p, c)) => (p, c, true),
            None => {
                let est_prompt = req
                    .messages
                    .iter()
                    .map(|m| estimate_tokens(&m.role) + estimate_tokens(&m.content))
                    .sum();
                let est_comp = estimate_tokens(&state.text);
                (est_prompt, est_comp, false)
            }
        };

        on_event(SoulEventKind::Usage {
            prompt_tokens,
            completion_tokens,
            exact: exact_token_counts,
        });

        Ok(InferenceResponse {
            backend: self.backend_name().to_string(),
            text: state.text,
            reasoning_meta: if state.reasoning.is_empty() {
                None
            } else {
                Some(state.reasoning)
            },
            token_ids: Vec::new(),
            prompt_tokens,
            completion_tokens,
            exact_token_counts,
            ttft_ms,
            total_ms,
            kv_compression_ratio: None,
            prefix_cache_hits: 0,
            draft_acceptance_rate: None,
        })
    }

    fn process_payload_frame(
        frame: &str,
        state: &mut StreamParseState,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) -> Result<(), AdapterError> {
        let trimmed = frame.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        if trimmed == "[DONE]" {
            state.saw_done_marker = true;
            return Ok(());
        }

        let v: Value = serde_json::from_str(trimmed).map_err(|e| {
            AdapterError::BackendFailure(format!("invalid JSON chunk in SSE stream: {e}"))
        })?;

        if let Some(err) = v.get("error") {
            if !err.is_null() {
                return Err(AdapterError::BackendFailure(format!(
                    "upstream model error: {err}"
                )));
            }
        }

        // 1. Capture exact usage token counts (OpenAI / llama.cpp `usage` or Ollama `eval_count`).
        if let Some(usage) = v.get("usage").and_then(Value::as_object) {
            if let (Some(p), Some(c)) = (
                usage.get("prompt_tokens").and_then(Value::as_u64),
                usage.get("completion_tokens").and_then(Value::as_u64),
            ) {
                state.exact_usage = Some((p as usize, c as usize));
            }
        } else if v.get("done").and_then(Value::as_bool) == Some(true) {
            state.saw_done_marker = true;
            if let (Some(p), Some(c)) = (
                v.get("prompt_eval_count").and_then(Value::as_u64),
                v.get("eval_count").and_then(Value::as_u64),
            ) {
                state.exact_usage = Some((p as usize, c as usize));
            }
        }

        // 2. OpenAI / llama.cpp `choices[0].delta` (or non-streaming `choices[0].message`).
        if let Some(choice0) = v.get("choices").and_then(Value::as_array).and_then(|a| a.first())
        {
            if let Some(finish) = choice0.get("finish_reason").and_then(Value::as_str) {
                if !finish.is_empty() {
                    state.saw_done_marker = true;
                }
            }
            if let Some(container) = choice0.get("delta").or_else(|| choice0.get("message")) {
                Self::extract_message_fields(container, state, on_event);
            }
            return Ok(());
        }

        // 3. Ollama `/api/chat` (`message`) or `/api/generate` (`response` + `thinking`).
        if let Some(msg) = v.get("message") {
            Self::extract_message_fields(msg, state, on_event);
        } else {
            Self::extract_message_fields(&v, state, on_event);
            if let Some(resp_text) = v.get("response").and_then(Value::as_str) {
                if !resp_text.is_empty() {
                    state.mark_first_token();
                    state.text.push_str(resp_text);
                    on_event(SoulEventKind::TextDelta(resp_text.to_string()));
                }
            }
        }

        Ok(())
    }

    fn extract_message_fields(
        obj: &Value,
        state: &mut StreamParseState,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) {
        if let Some(reasoning) = obj
            .get("reasoning_content")
            .or_else(|| obj.get("reasoning"))
            .or_else(|| obj.get("thinking"))
            .and_then(Value::as_str)
        {
            if !reasoning.is_empty() {
                state.mark_first_token();
                state.reasoning.push_str(reasoning);
                on_event(SoulEventKind::ReasoningMeta(reasoning.to_string()));
            }
        }

        if let Some(content) = obj.get("content").and_then(Value::as_str) {
            if !content.is_empty() {
                state.mark_first_token();
                state.text.push_str(content);
                on_event(SoulEventKind::TextDelta(content.to_string()));
            }
        }

        if let Some(tool_calls) = obj.get("tool_calls").and_then(Value::as_array) {
            for tc in tool_calls {
                state.mark_first_token();
                state.saw_tool_call = true;
                on_event(SoulEventKind::ToolCallFragment(tc.to_string()));
            }
        }
    }
}

struct StreamParseState {
    t0: Instant,
    ttft_ms: Option<f64>,
    text: String,
    reasoning: String,
    exact_usage: Option<(usize, usize)>,
    saw_done_marker: bool,
    saw_tool_call: bool,
}

impl StreamParseState {
    fn mark_first_token(&mut self) {
        if self.ttft_ms.is_none() {
            self.ttft_ms = Some(self.t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
}

impl InferenceBackend for OpenAiCompatibleSseBackend {
    fn backend_name(&self) -> &'static str {
        "OpenAiCompatibleSse"
    }

    fn context_window(&self) -> usize {
        self.config.context_window
    }

    fn count_tokens(&self, _text: &str) -> Option<usize> {
        None
    }

    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
        self.infer_streaming(req, &mut |_| {})
    }

    fn infer_streaming(
        &self,
        req: &InferenceRequest,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) -> Result<InferenceResponse, AdapterError> {
        self.run_blocking(self.execute_streaming_request(req, on_event))
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    struct BlockingOrderBackend {
        started_first: mpsc::Sender<()>,
        release_first: Mutex<Option<mpsc::Receiver<()>>>,
        order: Mutex<Vec<String>>,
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

    fn mk_req(id: &str, priority: InferencePriority, cancel: CancellationToken) -> InferenceRequest {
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

    #[test]
    fn scheduler_priority_ordering_and_fifo_tie_breaker() {
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let backend = Arc::new(BlockingOrderBackend {
            started_first: started_tx,
            release_first: Mutex::new(Some(release_rx)),
            order: Mutex::new(Vec::new()),
        });
        let sched = Arc::new(SharedInferenceScheduler::new(backend.clone()));

        let s0 = Arc::clone(&sched);
        let h0 = std::thread::spawn(move || {
            s0.submit(&mk_req("bg_0", InferencePriority::Background, CancellationToken::new()))
                .unwrap()
        });
        started_rx.recv().unwrap();

        let enqueue = |id: &'static str, prio: InferencePriority| {
            let s = Arc::clone(&sched);
            std::thread::spawn(move || {
                s.submit(&mk_req(id, prio, CancellationToken::new())).unwrap()
            })
        };

        let h_b1 = enqueue("bg_1", InferencePriority::Background);
        while sched.queued_len() < 1 {
            std::thread::yield_now();
        }
        let h_b2 = enqueue("bg_2", InferencePriority::Background);
        while sched.queued_len() < 2 {
            std::thread::yield_now();
        }
        let h_v1 = enqueue("ver_1", InferencePriority::Verification);
        while sched.queued_len() < 3 {
            std::thread::yield_now();
        }
        let h_i1 = enqueue("int_1", InferencePriority::Interactive);
        while sched.queued_len() < 4 {
            std::thread::yield_now();
        }
        let h_v2 = enqueue("ver_2", InferencePriority::Verification);
        while sched.queued_len() < 5 {
            std::thread::yield_now();
        }
        let h_i2 = enqueue("int_2", InferencePriority::Interactive);
        while sched.queued_len() < 6 {
            std::thread::yield_now();
        }
        assert!(sched.should_background_yield());

        release_tx.send(()).unwrap();
        for h in [h0, h_b1, h_b2, h_v1, h_i1, h_v2, h_i2] {
            let _ = h.join().unwrap();
        }

        let order = backend.order.lock().unwrap().clone();
        assert_eq!(
            order,
            vec!["bg_0", "int_1", "int_2", "ver_1", "ver_2", "bg_1", "bg_2"]
        );
        assert!(!sched.should_background_yield());
        assert_eq!(sched.total_dispatched(), 7);
    }

    #[test]
    fn scheduler_cancels_pre_dispatch_and_queued_requests_without_running() {
        let pre_cancel = CancellationToken::new();
        pre_cancel.cancel();

        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let backend = Arc::new(BlockingOrderBackend {
            started_first: started_tx,
            release_first: Mutex::new(Some(release_rx)),
            order: Mutex::new(Vec::new()),
        });
        let sched = Arc::new(SharedInferenceScheduler::new(backend.clone()));

        let pre_err = sched
            .submit(&mk_req("pre_cancelled", InferencePriority::Interactive, pre_cancel))
            .unwrap_err();
        assert_eq!(pre_err, AdapterError::Cancelled);

        let s0 = Arc::clone(&sched);
        let h0 = std::thread::spawn(move || {
            s0.submit(&mk_req("active", InferencePriority::Background, CancellationToken::new()))
                .unwrap()
        });
        started_rx.recv().unwrap();

        let queued_cancel = CancellationToken::new();
        let qc_clone = queued_cancel.clone();
        let s1 = Arc::clone(&sched);
        let h1 = std::thread::spawn(move || {
            s1.submit(&mk_req("queued_cancelled", InferencePriority::Interactive, qc_clone))
        });
        while sched.queued_len() < 1 {
            std::thread::yield_now();
        }

        let s2 = Arc::clone(&sched);
        let h2 = std::thread::spawn(move || {
            s2.submit(&mk_req("queued_valid", InferencePriority::Verification, CancellationToken::new()))
        });
        while sched.queued_len() < 2 {
            std::thread::yield_now();
        }

        queued_cancel.cancel();
        let cancelled_res = h1.join().unwrap();
        assert_eq!(cancelled_res.unwrap_err(), AdapterError::Cancelled);

        release_tx.send(()).unwrap();
        h0.join().unwrap();
        h2.join().unwrap().unwrap();

        let order = backend.order.lock().unwrap().clone();
        assert_eq!(order, vec!["active", "queued_valid"]);
        assert_eq!(sched.total_dispatched(), 2);
    }

    #[test]
    fn dreadnought_backend_uses_bpe_tokenizer_and_measures_ttft_streaming() {
        let backend = DreadnoughtInferenceBackend::new(RotorQuantMode::Rq3Iso, 42, 777);
        assert!(backend.tokenizer().vocab_size() > 256);

        let req = InferenceRequest {
            request_id: "dn_bpe_1".into(),
            priority: InferencePriority::Interactive,
            messages: vec![ContextMessage {
                role: "user".into(),
                content: "the quick brown fox and the lazy dog".into(),
            }],
            max_new_tokens: 10,
            temperature: 0.0,
            cancellation: CancellationToken::new(),
        };

        let mut events = Vec::new();
        let resp = backend
            .infer_streaming(&req, &mut |ev| events.push(ev))
            .unwrap();

        assert_eq!(resp.backend, "Dreadnought");
        assert!(!resp.text.contains("[Dreadnought"));
        assert!(!resp.text.contains("logits_hash="));
        assert!(resp.exact_token_counts);
        assert_eq!(resp.completion_tokens, resp.token_ids.len());
        assert!(resp.completion_tokens > 0);
        assert!(resp.ttft_ms >= 0.0);
        assert!(resp.ttft_ms <= resp.total_ms + 1.0);
        assert_eq!(resp.text, backend.tokenizer().decode(&resp.token_ids));

        let streamed_text: String = events
            .iter()
            .filter_map(|ev| match ev {
                SoulEventKind::TextDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(streamed_text, resp.text);
        assert!(events
            .iter()
            .any(|ev| matches!(ev, SoulEventKind::ReasoningMeta(_))));
        assert!(events
            .iter()
            .any(|ev| matches!(ev, SoulEventKind::Usage { exact: true, .. })));
    }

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

    fn spawn_http_server<F, Fut>(handler: F) -> String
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

    async fn read_http_request(stream: &mut tokio::net::TcpStream) {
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
    fn dreadnought_inference_backend_loads_safetensors_checkpoint() {
        let tok = BpeTokenizer::default_byte_bpe();
        let cfg = TransformerConfig::tiny_byte_bpe(tok.vocab_size());
        let model = TransformerModel::new_deterministic(cfg.clone(), 42);
        let draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);

        let model_bytes = model.to_safetensors_bytes();
        let draft_bytes = draft.to_safetensors_bytes();
        let backend = DreadnoughtInferenceBackend::from_safetensors(
            cfg,
            &model_bytes,
            Some(&draft_bytes),
            tok,
            RotorQuantMode::Rq3Iso,
            777,
        )
        .unwrap();

        let resp = backend
            .infer(&mk_req(
                "st_roundtrip",
                InferencePriority::Interactive,
                CancellationToken::new(),
            ))
            .unwrap();
        assert_eq!(resp.backend, "Dreadnought");
        assert!(resp.exact_token_counts);
        assert!(resp.completion_tokens > 0);
    }
}
