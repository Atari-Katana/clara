use std::path::Path;
use std::time::Instant;

use dreadnought::cuda::{CudaKvCache, CudaTransformerModel};
use dreadnought::engine::fnv1a_logits_hash;
use dreadnought::model::HfModelMetadata;
use dreadnought::sampler::{Sampler, SamplingParams};
use dreadnought::tokenizer::BpeTokenizer;

use super::sse::drain_valid_utf8_prefix;
use super::{AdapterError, InferenceRequest, InferenceResponse, SoulEventKind};

pub(super) struct CudaBackendState {
    model: CudaTransformerModel,
    kv: CudaKvCache,
    cached_tokens: Vec<u32>,
    stop_token_ids: Vec<u32>,
}

impl CudaBackendState {
    pub(super) fn from_hf_dir(
        model_dir: &Path,
        tokenizer: &BpeTokenizer,
        device_ordinal: usize,
    ) -> Result<(Self, HfModelMetadata), AdapterError> {
        let t_load = Instant::now();
        let (model, meta) = CudaTransformerModel::from_hf_dir(model_dir, device_ordinal)
            .map_err(|e| AdapterError::BackendFailure(format!("CUDA HF model load: {e}")))?;
        let max_ctx = meta.config.max_seq_len.min(4096);
        let kv = model
            .new_kv_cache(max_ctx)
            .map_err(|e| AdapterError::BackendFailure(format!("CUDA KV cache alloc: {e}")))?;

        let mut stop_token_ids = Vec::new();
        if let Some(eos) = meta.eos_token_id {
            stop_token_ids.push(eos);
        }
        for marker in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = tokenizer.token_id(marker) {
                if !stop_token_ids.contains(&id) {
                    stop_token_ids.push(id);
                }
            }
        }

        eprintln!(
            "Loaded Dreadnought CUDA BF16 model on '{}' (sm_{}{}, max_ctx={max_ctx}) in {:.2}s",
            model.device_info().name,
            model.device_info().compute_capability.0,
            model.device_info().compute_capability.1,
            t_load.elapsed().as_secs_f64()
        );

        Ok((
            Self {
                model,
                kv,
                cached_tokens: Vec::new(),
                stop_token_ids,
            },
            meta,
        ))
    }

    pub(super) fn device_label(&self) -> String {
        format!("{} (CUDA BF16)", self.model.device_info().name)
    }

    pub(super) fn infer_streaming(
        &mut self,
        tokenizer: &BpeTokenizer,
        prompt_tokens: &[u32],
        req: &InferenceRequest,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) -> Result<InferenceResponse, AdapterError> {
        if prompt_tokens.is_empty() {
            return Err(AdapterError::InvalidInput(
                "prompt_tokens cannot be empty".into(),
            ));
        }
        let max_ctx = self.kv.max_ctx();
        if prompt_tokens.len() >= max_ctx {
            return Err(AdapterError::InvalidInput(format!(
                "prompt length {} exceeds CUDA KV cache context {}",
                prompt_tokens.len(),
                max_ctx
            )));
        }

        let t0 = Instant::now();
        let common_len = self
            .cached_tokens
            .iter()
            .zip(prompt_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_tokens.len().saturating_sub(1))
            .min(self.kv.seq_len());

        self.kv.truncate(common_len);
        self.cached_tokens.truncate(common_len);

        let last_prompt_idx = prompt_tokens.len() - 1;
        for (idx, &tok) in prompt_tokens.iter().enumerate().skip(common_len) {
            if req.cancellation.is_cancelled() {
                self.kv.truncate(common_len);
                self.cached_tokens.truncate(common_len);
                return Err(AdapterError::Cancelled);
            }
            if idx < last_prompt_idx {
                self.model
                    .forward_token_prefill(tok, idx, &mut self.kv)
                    .map_err(|e| AdapterError::BackendFailure(format!("CUDA prefill: {e}")))?;
                self.cached_tokens.push(tok);
            }
        }

        let mut logits = self
            .model
            .forward_token(prompt_tokens[last_prompt_idx], last_prompt_idx, &mut self.kv)
            .map_err(|e| AdapterError::BackendFailure(format!("CUDA prefill last token: {e}")))?;
        self.cached_tokens.push(prompt_tokens[last_prompt_idx]);

        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let max_new = req
            .max_new_tokens
            .min(max_ctx.saturating_sub(prompt_tokens.len()))
            .max(1);
        let sampling = SamplingParams {
            temperature: req.temperature,
            top_k: if req.temperature > 0.0 { 20 } else { 0 },
            top_p: if req.temperature > 0.0 { 0.8 } else { 1.0 },
            seed: 2026,
        };
        let mut sampler = Sampler::new(sampling.seed);

        let mut generated = Vec::with_capacity(max_new);
        let mut pending_utf8 = Vec::new();
        let mut logits_hash = fnv1a_logits_hash(std::slice::from_ref(&logits));
        let mut pos = prompt_tokens.len();

        for step in 0..max_new {
            if req.cancellation.is_cancelled() {
                return Err(AdapterError::Cancelled);
            }
            let next_tok = sampler.sample(&logits, &sampling);
            generated.push(next_tok);

            let is_stop = self.stop_token_ids.contains(&next_tok);
            if !is_stop {
                if let Some(bytes) = tokenizer.token_bytes(next_tok) {
                    pending_utf8.extend_from_slice(bytes);
                    let delta = drain_valid_utf8_prefix(&mut pending_utf8);
                    if !delta.is_empty() {
                        on_event(SoulEventKind::TextDelta(delta));
                    }
                }
            }
            if is_stop || step + 1 >= max_new || pos + 1 >= max_ctx {
                break;
            }
            logits = self
                .model
                .forward_token(next_tok, pos, &mut self.kv)
                .map_err(|e| AdapterError::BackendFailure(format!("CUDA decode step: {e}")))?;
            self.cached_tokens.push(next_tok);
            logits_hash = fnv1a_logits_hash(std::slice::from_ref(&logits));
            pos += 1;
        }

        if !pending_utf8.is_empty() {
            let tail = String::from_utf8_lossy(&pending_utf8).into_owned();
            pending_utf8.clear();
            if !tail.is_empty() {
                on_event(SoulEventKind::TextDelta(tail));
            }
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(1e-3);
        let decode_tok_s = (generated.len().saturating_sub(1) as f64) / (decode_ms / 1000.0);

        let text_tokens: Vec<u32> = generated
            .iter()
            .copied()
            .filter(|id| !self.stop_token_ids.contains(id))
            .collect();
        let text = tokenizer.decode(&text_tokens);

        let reasoning_meta = format!(
            "Dreadnought CUDA ({}) | BF16 prefix_hits={} prompt={} gen={} ttft_ms={:.1} decode_tok_s={:.2} logits_hash=0x{:016x}",
            self.model.device_info().name,
            common_len,
            prompt_tokens.len(),
            generated.len(),
            ttft_ms,
            decode_tok_s,
            logits_hash
        );
        on_event(SoulEventKind::ReasoningMeta(reasoning_meta.clone()));
        on_event(SoulEventKind::Usage {
            prompt_tokens: prompt_tokens.len(),
            completion_tokens: generated.len(),
            exact: true,
        });

        Ok(InferenceResponse {
            backend: "Dreadnought".to_string(),
            text,
            reasoning_meta: Some(reasoning_meta),
            completion_tokens: generated.len(),
            token_ids: generated,
            prompt_tokens: prompt_tokens.len(),
            exact_token_counts: true,
            ttft_ms,
            total_ms,
            kv_compression_ratio: None,
            prefix_cache_hits: common_len,
            draft_acceptance_rate: None,
        })
    }
}
