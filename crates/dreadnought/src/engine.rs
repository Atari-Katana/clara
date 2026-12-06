//! Baseline single-sequence autoregressive generation engine for Dreadnought.

use crate::kv::{DenseKvCache, KvCache};
use crate::model::TransformerModel;
use crate::sampler::{softmax, Sampler, SamplingParams};

/// Canonical engine name displayed in all logs, metrics, and CLI output.
pub const ENGINE_NAME: &str = "Dreadnought";

/// Configuration for a single generation request.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub eos_token_id: Option<u32>,
}

/// Output produced by [`Engine::generate`].
#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub engine: &'static str,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub step_logits: Vec<Vec<f32>>,
}

/// Primary Dreadnought inference engine.
#[derive(Debug, Clone)]
pub struct Engine {
    model: TransformerModel,
}

impl Engine {
    /// Creates a new Dreadnought `Engine` wrapping `model`.
    pub fn new(model: TransformerModel) -> Self {
        Self { model }
    }

    /// Returns a reference to the underlying `TransformerModel`.
    pub fn model(&self) -> &TransformerModel {
        &self.model
    }

    /// Returns a human-readable Dreadnought status banner.
    pub fn banner(&self) -> String {
        let cfg = self.model.config();
        format!(
            "{ENGINE_NAME} (pure-Rust LLM engine) | layers={} heads={}/{} head_dim={} vocab={}",
            cfg.num_layers, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.vocab_size
        )
    }

    /// Runs the baseline single-sequence autoregressive generation loop using `DenseKvCache`.
    ///
    /// With all `dreadnought-*` feature flags disabled, this path is completely self-contained
    /// and deterministic.
    pub fn generate(&self, prompt: &[u32], config: &GenerationConfig) -> GenerationResult {
        self.generate_streaming(prompt, config, &mut |_, _| {})
    }

    /// Runs autoregressive generation with `DenseKvCache`, invoking `on_token(token_id, step)`
    /// immediately upon sampling each token (including step `0` for true TTFT measurement).
    pub fn generate_streaming(
        &self,
        prompt: &[u32],
        config: &GenerationConfig,
        on_token: &mut (impl FnMut(u32, usize) + ?Sized),
    ) -> GenerationResult {
        assert!(!prompt.is_empty(), "prompt must contain at least one token");
        let cfg = self.model.config();
        let mut kv = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
        self.generate_with_kv_streaming(prompt, config, &mut kv, on_token)
    }

    /// Runs autoregressive generation against an arbitrary [`KvCache`] implementation.
    pub fn generate_with_kv(
        &self,
        prompt: &[u32],
        config: &GenerationConfig,
        kv: &mut dyn KvCache,
    ) -> GenerationResult {
        self.generate_with_kv_streaming(prompt, config, kv, &mut |_, _| {})
    }

    /// Runs autoregressive generation against an arbitrary [`KvCache`] implementation, invoking
    /// `on_token(token_id, step)` immediately upon sampling each token (including step `0`).
    pub fn generate_with_kv_streaming(
        &self,
        prompt: &[u32],
        config: &GenerationConfig,
        kv: &mut dyn KvCache,
        on_token: &mut (impl FnMut(u32, usize) + ?Sized),
    ) -> GenerationResult {
        assert!(!prompt.is_empty(), "prompt must contain at least one token");
        let mut sampler = Sampler::new(config.sampling.seed);

        let base_len = kv.seq_len();
        let mut last_logits = Vec::new();
        for (i, &tok) in prompt.iter().enumerate() {
            last_logits = self.model.forward_token(tok, base_len + i, kv);
        }

        let mut generated_tokens = Vec::with_capacity(config.max_new_tokens);
        let mut step_logits = Vec::with_capacity(config.max_new_tokens);
        let mut pos = base_len + prompt.len();

        for step in 0..config.max_new_tokens {
            let next_token = sampler.sample(&last_logits, &config.sampling);
            step_logits.push(last_logits);
            generated_tokens.push(next_token);
            on_token(next_token, step);

            if config.eos_token_id == Some(next_token) || step + 1 == config.max_new_tokens {
                break;
            }

            last_logits = self.model.forward_token(next_token, pos, kv);
            pos += 1;
        }

        GenerationResult {
            engine: ENGINE_NAME,
            prompt_tokens: prompt.to_vec(),
            generated_tokens,
            step_logits,
        }
    }

    /// Runs autoregressive generation with a RotorQuant-compressed KV cache.
    #[cfg(feature = "dreadnought-rotorquant")]
    pub fn generate_with_rotorquant(
        &self,
        prompt: &[u32],
        config: &GenerationConfig,
        mode: dreadnought_rotorquant::Mode,
        rotor_seed: u64,
    ) -> (GenerationResult, f64) {
        let cfg = self.model.config();
        let mut kv = crate::kv::RotorQuantKvCache::new(
            cfg.num_layers,
            cfg.num_kv_heads,
            cfg.head_dim,
            mode,
            rotor_seed,
        );
        let res = self.generate_with_kv(prompt, config, &mut kv);
        let ratio = kv.compression_ratio();
        (res, ratio)
    }

    /// Runs EAGLE-3 speculative decoding against a `DenseKvCache`, preserving exact target distribution.
    #[cfg(feature = "dreadnought-spec")]
    pub fn generate_speculative<D: dreadnought_spec::eagle3::Eagle3DraftModel>(
        &self,
        prompt: &[u32],
        config: &GenerationConfig,
        draft: &mut D,
        spec_cfg: &dreadnought_spec::eagle3::Eagle3Config,
    ) -> (GenerationResult, dreadnought_spec::eagle3::SpeculativeStats) {
        let cfg = self.model.config();
        let mut kv = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
        self.generate_speculative_with_kv(prompt, config, &mut kv, draft, spec_cfg)
    }

    /// Runs EAGLE-3 speculative decoding against an arbitrary [`KvCache`].
    #[cfg(feature = "dreadnought-spec")]
    pub fn generate_speculative_with_kv<K: KvCache, D: dreadnought_spec::eagle3::Eagle3DraftModel>(
        &self,
        prompt: &[u32],
        config: &GenerationConfig,
        kv: &mut K,
        draft: &mut D,
        spec_cfg: &dreadnought_spec::eagle3::Eagle3Config,
    ) -> (GenerationResult, dreadnought_spec::eagle3::SpeculativeStats) {
        let mut target = ModelKvSpecTarget {
            model: &self.model,
            kv,
        };
        let (generated_tokens, step_logits, stats) = dreadnought_spec::eagle3::run_eagle3_loop(
            &mut target,
            draft,
            prompt,
            config.max_new_tokens,
            config.eos_token_id,
            spec_cfg,
        );
        (
            GenerationResult {
                engine: ENGINE_NAME,
                prompt_tokens: prompt.to_vec(),
                generated_tokens,
                step_logits,
            },
            stats,
        )
    }

    /// Runs EAGLE-3 speculative decoding against a `RotorQuantKvCache` at runtime `mode`.
    #[cfg(all(feature = "dreadnought-rotorquant", feature = "dreadnought-spec"))]
    pub fn generate_speculative_with_rotorquant<D: dreadnought_spec::eagle3::Eagle3DraftModel>(
        &self,
        prompt: &[u32],
        config: &GenerationConfig,
        mode: dreadnought_rotorquant::Mode,
        rotor_seed: u64,
        draft: &mut D,
        spec_cfg: &dreadnought_spec::eagle3::Eagle3Config,
    ) -> (
        GenerationResult,
        dreadnought_spec::eagle3::SpeculativeStats,
        f64,
    ) {
        let cfg = self.model.config();
        let mut kv = crate::kv::RotorQuantKvCache::new(
            cfg.num_layers,
            cfg.num_kv_heads,
            cfg.head_dim,
            mode,
            rotor_seed,
        );
        let (res, stats) =
            self.generate_speculative_with_kv(prompt, config, &mut kv, draft, spec_cfg);
        let ratio = kv.compression_ratio();
        (res, stats, ratio)
    }
}

/// Bridges a [`TransformerModel`] + [`KvCache`] to [`dreadnought_spec::eagle3::SpecTargetBackend`].
#[cfg(feature = "dreadnought-spec")]
pub struct ModelKvSpecTarget<'a, K: KvCache> {
    pub model: &'a TransformerModel,
    pub kv: &'a mut K,
}

#[cfg(feature = "dreadnought-spec")]
impl<'a, K: KvCache> dreadnought_spec::eagle3::SpecTargetBackend for ModelKvSpecTarget<'a, K> {
    fn forward_with_hidden(
        &mut self,
        token_id: u32,
        pos: usize,
        capture_layers: &[usize],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let out = self
            .model
            .forward_token_with_hidden(token_id, pos, self.kv, capture_layers);
        (out.logits, out.captured_hidden)
    }

    fn kv_len(&self) -> usize {
        self.kv.seq_len()
    }

    fn rollback_kv(&mut self, new_len: usize) {
        self.kv.truncate(new_len);
    }
}

/// Computes perplexity `exp(-mean(ln(p(target_token))))` over aligned logit steps.
pub fn compute_perplexity(logits_per_step: &[Vec<f32>], target_tokens: &[u32]) -> f64 {
    assert_eq!(logits_per_step.len(), target_tokens.len());
    if logits_per_step.is_empty() {
        return 1.0;
    }
    let mut nll_sum = 0.0f64;
    for (logits, &tok) in logits_per_step.iter().zip(target_tokens.iter()) {
        let probs = softmax(logits, 1.0);
        let p = (probs[tok as usize] as f64).max(1e-30);
        nll_sum -= p.ln();
    }
    (nll_sum / (logits_per_step.len() as f64)).exp()
}

/// Computes a deterministic 64-bit FNV-1a hash over the exact `f32::to_bits()` of all logits.
pub fn fnv1a_logits_hash(logits_per_step: &[Vec<f32>]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for step in logits_per_step {
        for &v in step {
            for b in v.to_bits().to_le_bytes() {
                hash ^= b as u64;
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::TransformerConfig;
    use crate::sampler::SamplingParams;

    #[test]
    fn generate_streaming_emits_token_zero_first_and_matches_generate_bit_identically() {
        let cfg = TransformerConfig::tiny_test();
        let model = TransformerModel::new_deterministic(cfg, 42);
        let engine = Engine::new(model);
        let prompt = [1u32, 5, 12, 3, 27, 8];
        let gen_cfg = GenerationConfig {
            max_new_tokens: 6,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        };

        let baseline = engine.generate(&prompt, &gen_cfg);
        let mut streamed = Vec::new();
        let streaming_res = engine.generate_streaming(&prompt, &gen_cfg, &mut |tok, step| {
            streamed.push((step, tok));
        });

        assert_eq!(streaming_res.generated_tokens, baseline.generated_tokens);
        assert_eq!(
            fnv1a_logits_hash(&streaming_res.step_logits),
            fnv1a_logits_hash(&baseline.step_logits)
        );
        assert_eq!(streamed.len(), baseline.generated_tokens.len());
        for (i, &(step, tok)) in streamed.iter().enumerate() {
            assert_eq!(step, i);
            assert_eq!(tok, baseline.generated_tokens[i]);
        }
    }

    #[test]
    fn generate_with_kv_resumes_from_prepopulated_cache_bit_identically() {
        let cfg = TransformerConfig::tiny_test();
        let model = TransformerModel::new_deterministic(cfg.clone(), 42);
        let engine = Engine::new(model);
        let full_prompt = [1u32, 5, 12, 3, 27, 8];
        let gen_cfg = GenerationConfig {
            max_new_tokens: 6,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        };

        let baseline = engine.generate(&full_prompt, &gen_cfg);

        let mut kv = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
        for (pos, &tok) in full_prompt[..3].iter().enumerate() {
            let _ = engine.model().forward_token(tok, pos, &mut kv);
        }
        assert_eq!(kv.seq_len(), 3);

        let resumed = engine.generate_with_kv(&full_prompt[3..], &gen_cfg, &mut kv);
        assert_eq!(resumed.generated_tokens, baseline.generated_tokens);
        assert_eq!(
            fnv1a_logits_hash(&resumed.step_logits),
            fnv1a_logits_hash(&baseline.step_logits)
        );
        assert_eq!(kv.seq_len(), full_prompt.len() + gen_cfg.max_new_tokens - 1);
    }
}
