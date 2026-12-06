use std::time::Instant;

use dreadnought::engine::fnv1a_logits_hash;

use super::dreadnought::{ActiveEngine, DreadnoughtInferenceBackend};
use super::sse::drain_valid_utf8_prefix;
use super::{
    AdapterError, InferenceBackend, InferenceRequest, InferenceResponse, SoulEventKind,
};

impl InferenceBackend for DreadnoughtInferenceBackend {
    fn backend_name(&self) -> &'static str {
        "Dreadnought"
    }

    fn context_window(&self) -> usize {
        if !self.use_chatml && self.config.max_seq_len <= 128 {
            self.config.max_seq_len * 4 // character-budget compatible wrapper over tiny_byte_bpe window
        } else {
            self.config.max_seq_len.min(4096)
        }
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
        let _span = tracing::info_span!(
            target: "clara_soul::adapter",
            "adapter.dreadnought_infer",
            backend = "DreadnoughtNative"
        )
        .entered();
        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }
        let prompt_tokens = self.encode_prompt_tokens(&req.messages);

        match &self.engine {
            #[cfg(feature = "cuda")]
            ActiveEngine::Cuda(cuda_mutex) => {
                let mut state = cuda_mutex.lock().map_err(|_| {
                    AdapterError::BackendFailure("Dreadnought CUDA mutex poisoned".into())
                })?;
                state.infer_streaming(&self.tokenizer, &prompt_tokens, req, on_event)
            }
            ActiveEngine::Cpu {
                serving,
                draft,
                spec_cfg,
            } => {
                let t0 = Instant::now();
                let max_new = req
                    .max_new_tokens
                    .min(self.config.max_seq_len.min(4096).saturating_sub(prompt_tokens.len()))
                    .max(1);

                let mut serving = serving.lock().map_err(|_| {
                    AdapterError::BackendFailure("Dreadnought serving mutex poisoned".into())
                })?;
                let mut draft = draft.lock().map_err(|_| {
                    AdapterError::BackendFailure("Dreadnought draft mutex poisoned".into())
                })?;

                let mut spec_cfg = spec_cfg.clone();
                spec_cfg.temperature = req.temperature;

                let mut ttft_ms: Option<f64> = None;
                let mut pending_utf8: Vec<u8> = Vec::new();
                let tokenizer = &self.tokenizer;
                let eos_token_id = self.eos_token_id;

                let cancel_flag = req.cancellation.clone();
                let (tokens, logits, stats) = serving.serve_speculative_streaming(
                    &prompt_tokens,
                    max_new,
                    eos_token_id,
                    &mut *draft,
                    &spec_cfg,
                    &mut |tok_id, step| {
                        if cancel_flag.is_cancelled() {
                            return;
                        }
                        if step == 0 || ttft_ms.is_none() {
                            ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                        }
                        if eos_token_id == Some(tok_id) {
                            return;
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
                let text = match eos_token_id {
                    Some(eos) => {
                        let text_tokens: Vec<u32> =
                            tokens.iter().copied().filter(|&t| t != eos).collect();
                        self.tokenizer.decode(&text_tokens)
                    }
                    None => self.tokenizer.decode(&tokens),
                };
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
    }
}
