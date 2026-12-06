/// Default Hugging Face target LLM paired with [`DEFAULT_DRAFT_MODEL_REPO`] (`7.49 GiB` BF16, Apache-2.0).
pub const DEFAULT_TARGET_MODEL_REPO: &str = "Qwen/Qwen3-4B-Instruct-2507";
/// Default Hugging Face EAGLE-3 draft model (`416.7 MiB` BF16, Apache-2.0, <1 GB VRAM).
pub const DEFAULT_DRAFT_MODEL_REPO: &str = "taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3";

/// Configuration for EAGLE-3 speculative decoding.
#[derive(Debug, Clone)]
pub struct Eagle3Config {
    pub draft_steps: usize,
    pub fusion_layers: Vec<usize>,
    pub temperature: f32,
    pub seed: u64,
}

impl Default for Eagle3Config {
    fn default() -> Self {
        Self {
            draft_steps: 4,
            fusion_layers: vec![0, 1, 3],
            temperature: 0.0,
            seed: 2026,
        }
    }
}

impl Eagle3Config {
    /// Preset EAGLE-3 speculative configuration paired with `Qwen/Qwen3-4B-Instruct-2507`
    /// (`36` layers) and `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3` (`3` fused layers).
    pub fn qwen3_4b_instruct_2507() -> Self {
        Self {
            draft_steps: 4,
            fusion_layers: vec![2, 17, 33],
            temperature: 0.0,
            seed: 2026,
        }
    }
}

/// Candidate draft tokens and their proposal distributions produced by a draft model.
#[derive(Debug, Clone)]
pub struct DraftProposal {
    pub tokens: Vec<u32>,
    pub draft_probs: Vec<Vec<f32>>,
}

/// Result of verifying a draft proposal against the target model's logits.
#[derive(Debug, Clone)]
pub struct VerifyResult {
    pub accepted_tokens: Vec<u32>,
    pub bonus_token: u32,
    pub num_drafted: usize,
    pub num_accepted: usize,
}

/// Cumulative speculative decoding telemetry.
#[derive(Debug, Clone, Default)]
pub struct SpeculativeStats {
    pub total_drafted: usize,
    pub total_accepted: usize,
    pub verify_rounds: usize,
}

impl SpeculativeStats {
    /// Fraction of drafted tokens accepted by the target model.
    pub fn acceptance_rate(&self) -> f64 {
        if self.total_drafted == 0 {
            0.0
        } else {
            (self.total_accepted as f64) / (self.total_drafted as f64)
        }
    }
}

/// Trait implemented by EAGLE-2/3 draft models/heads.
pub trait Eagle3DraftModel {
    /// Proposes up to `draft_steps` speculative tokens conditioned on `last_token` and `fused_hidden`.
    fn propose(
        &mut self,
        last_token: u32,
        fused_hidden: &[Vec<f32>],
        draft_steps: usize,
        temperature: f32,
    ) -> DraftProposal;
}

/// Target model + KV-cache contract consumed by [`super::run_eagle3_loop`].
pub trait SpecTargetBackend {
    /// Runs one token at `pos`, returning `(logits, captured_hidden_states)`.
    fn forward_with_hidden(
        &mut self,
        token_id: u32,
        pos: usize,
        capture_layers: &[usize],
    ) -> (Vec<f32>, Vec<Vec<f32>>);

    /// Returns the number of tokens currently stored in the target KV cache.
    fn kv_len(&self) -> usize;

    /// Rolls back the target KV cache to `new_len` tokens.
    fn rollback_kv(&mut self, new_len: usize);
}
