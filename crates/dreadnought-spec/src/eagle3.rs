//! EAGLE-2/3 speculative decoding draft head, verification, and rollback loop.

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

/// Target model + KV-cache contract consumed by [`run_eagle3_loop`].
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

#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn next_normal(&mut self) -> f32 {
        let u1 = (self.next_f32() as f64).max(1e-12);
        let u2 = self.next_f32() as f64;
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        (r * theta.cos()) as f32
    }
}

/// Computes numerically stable softmax probabilities from `logits`.
pub fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    let inv_t = if temperature > 0.0 {
        1.0 / temperature
    } else {
        1.0
    };
    let max_val = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, |a, b| a.max(b * inv_t));
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &l in logits {
        let e = (l * inv_t - max_val).exp();
        probs.push(e);
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    probs
}

/// Returns the argmax token ID.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx as u32
}

fn sample_from_probs(probs: &[f32], u: f32) -> u32 {
    let mut acc = 0.0f32;
    for (idx, &p) in probs.iter().enumerate() {
        acc += p;
        if u <= acc {
            return idx as u32;
        }
    }
    (probs.len().saturating_sub(1)) as u32
}

/// Lightweight EAGLE-3 draft head with multi-layer hidden-state feature fusion.
#[derive(Debug, Clone)]
pub struct Eagle3DraftHead {
    vocab_size: usize,
    hidden_size: usize,
    num_fusion_layers: usize,
    embed_tokens: Vec<f32>, // [vocab_size, hidden_size]
    fc_fusion: Vec<f32>,    // [hidden_size, num_fusion_layers * hidden_size]
    w_gate: Vec<f32>,       // [hidden_size, hidden_size]
    w_up: Vec<f32>,         // [hidden_size, hidden_size]
    w_down: Vec<f32>,       // [hidden_size, hidden_size]
    lm_head: Vec<f32>,      // [vocab_size, hidden_size]
    rng: SplitMix64,
}

impl Eagle3DraftHead {
    /// Creates a deterministic pure-Rust EAGLE-3 draft head for testing.
    pub fn new_deterministic(
        vocab_size: usize,
        hidden_size: usize,
        num_fusion_layers: usize,
        seed: u64,
    ) -> Self {
        let mut rng = SplitMix64(seed);
        let fusion_in = (num_fusion_layers.max(1)) * hidden_size;
        let sample_w = |rng: &mut SplitMix64, len: usize, fan_in: usize| -> Vec<f32> {
            let std = 1.0 / (fan_in as f32).sqrt();
            (0..len).map(|_| rng.next_normal() * std).collect()
        };
        Self {
            vocab_size,
            hidden_size,
            num_fusion_layers: num_fusion_layers.max(1),
            embed_tokens: sample_w(&mut rng, vocab_size * hidden_size, hidden_size),
            fc_fusion: sample_w(&mut rng, hidden_size * fusion_in, fusion_in),
            w_gate: sample_w(&mut rng, hidden_size * hidden_size, hidden_size),
            w_up: sample_w(&mut rng, hidden_size * hidden_size, hidden_size),
            w_down: sample_w(&mut rng, hidden_size * hidden_size, hidden_size),
            lm_head: sample_w(&mut rng, vocab_size * hidden_size, hidden_size),
            rng,
        }
    }

    /// Constructs an [`Eagle3DraftHead`] from explicit checkpoint weight slices.
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        vocab_size: usize,
        hidden_size: usize,
        num_fusion_layers: usize,
        embed_tokens: Vec<f32>,
        fc_fusion: Vec<f32>,
        w_gate: Vec<f32>,
        w_up: Vec<f32>,
        w_down: Vec<f32>,
        lm_head: Vec<f32>,
        seed: u64,
    ) -> Self {
        Self {
            vocab_size,
            hidden_size,
            num_fusion_layers: num_fusion_layers.max(1),
            embed_tokens,
            fc_fusion,
            w_gate,
            w_up,
            w_down,
            lm_head,
            rng: SplitMix64(seed),
        }
    }

    fn fuse_features(&self, fused_hidden: &[Vec<f32>]) -> Vec<f32> {
        let h = self.hidden_size;
        let fusion_in = self.num_fusion_layers * h;
        let mut concat = vec![0.0f32; fusion_in];
        for (i, layer_h) in fused_hidden.iter().take(self.num_fusion_layers).enumerate() {
            let copy_len = layer_h.len().min(h);
            concat[i * h..i * h + copy_len].copy_from_slice(&layer_h[..copy_len]);
        }
        let mut out = vec![0.0f32; h];
        matvec(&self.fc_fusion, &concat, h, fusion_in, &mut out);
        out
    }

    fn step_hidden(&self, state: &[f32], token_id: u32) -> Vec<f32> {
        let h = self.hidden_size;
        let tid = (token_id as usize).min(self.vocab_size - 1);
        let emb = &self.embed_tokens[tid * h..(tid + 1) * h];
        let mut combined = vec![0.0f32; h];
        for i in 0..h {
            combined[i] = 0.5 * (state[i] + emb[i]);
        }
        let mut gate = vec![0.0f32; h];
        let mut up = vec![0.0f32; h];
        matvec(&self.w_gate, &combined, h, h, &mut gate);
        matvec(&self.w_up, &combined, h, h, &mut up);
        for i in 0..h {
            let g = gate[i];
            gate[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
        let mut down = vec![0.0f32; h];
        matvec(&self.w_down, &gate, h, h, &mut down);
        for i in 0..h {
            combined[i] += down[i];
        }
        combined
    }
}

impl Eagle3DraftModel for Eagle3DraftHead {
    fn propose(
        &mut self,
        last_token: u32,
        fused_hidden: &[Vec<f32>],
        draft_steps: usize,
        temperature: f32,
    ) -> DraftProposal {
        let mut state = self.fuse_features(fused_hidden);
        let mut curr_tok = last_token;
        let mut tokens = Vec::with_capacity(draft_steps);
        let mut draft_probs = Vec::with_capacity(draft_steps);
        let mut logits = vec![0.0f32; self.vocab_size];

        for _ in 0..draft_steps {
            state = self.step_hidden(&state, curr_tok);
            matvec(
                &self.lm_head,
                &state,
                self.vocab_size,
                self.hidden_size,
                &mut logits,
            );
            let probs = softmax(&logits, if temperature > 0.0 { temperature } else { 1.0 });
            let next_tok = if temperature <= 0.0 {
                argmax(&logits)
            } else {
                sample_from_probs(&probs, self.rng.next_f32())
            };
            tokens.push(next_tok);
            draft_probs.push(probs);
            curr_tok = next_tok;
        }

        DraftProposal {
            tokens,
            draft_probs,
        }
    }
}

/// Verifies `draft_tokens` against `target_logits` using exact greedy or speculative rejection sampling.
///
/// Expects `target_logits.len() == draft_tokens.len() + 1` and `draft_probs.len() == draft_tokens.len()`.
pub fn verify_drafts(
    draft_tokens: &[u32],
    draft_probs: &[Vec<f32>],
    target_logits: &[Vec<f32>],
    temperature: f32,
    next_uniform: &mut impl FnMut() -> f32,
) -> VerifyResult {
    let k = draft_tokens.len();
    assert_eq!(draft_probs.len(), k, "draft_probs length mismatch");
    assert_eq!(
        target_logits.len(),
        k + 1,
        "target_logits must have draft_tokens.len() + 1 entries"
    );

    let mut accepted_tokens = Vec::with_capacity(k);

    if temperature <= 0.0 {
        for (i, &draft_tok) in draft_tokens.iter().enumerate() {
            let target_tok = argmax(&target_logits[i]);
            if draft_tok == target_tok {
                accepted_tokens.push(draft_tok);
            } else {
                return VerifyResult {
                    num_accepted: accepted_tokens.len(),
                    accepted_tokens,
                    bonus_token: target_tok,
                    num_drafted: k,
                };
            }
        }
        let bonus_token = argmax(&target_logits[k]);
        return VerifyResult {
            num_accepted: k,
            accepted_tokens,
            bonus_token,
            num_drafted: k,
        };
    }

    for i in 0..k {
        let p = softmax(&target_logits[i], temperature);
        let q = &draft_probs[i];
        let tok_idx = draft_tokens[i] as usize;
        let q_t = q[tok_idx];
        let alpha = if q_t <= 0.0 {
            1.0
        } else {
            (p[tok_idx] / q_t).min(1.0)
        };
        let u = next_uniform();
        if u < alpha {
            accepted_tokens.push(draft_tokens[i]);
        } else {
            let mut residual = vec![0.0f32; p.len()];
            let mut res_sum = 0.0f32;
            for v in 0..p.len() {
                let r = (p[v] - q[v]).max(0.0);
                residual[v] = r;
                res_sum += r;
            }
            let bonus_token = if res_sum > 1e-12 {
                let inv = 1.0 / res_sum;
                for r in &mut residual {
                    *r *= inv;
                }
                sample_from_probs(&residual, next_uniform())
            } else {
                sample_from_probs(&p, next_uniform())
            };
            return VerifyResult {
                num_accepted: accepted_tokens.len(),
                accepted_tokens,
                bonus_token,
                num_drafted: k,
            };
        }
    }

    let final_p = softmax(&target_logits[k], temperature);
    let bonus_token = sample_from_probs(&final_p, next_uniform());
    VerifyResult {
        num_accepted: k,
        accepted_tokens,
        bonus_token,
        num_drafted: k,
    }
}

/// Runs the EAGLE-3 draft-verify speculative decoding loop with exact KV rollback.
///
/// Feeds `prompt` starting at `target.kv_len()` (allowing pre-populated prefix caches),
/// then iteratively proposes `draft_steps` tokens, verifies them in one round, and rolls back
/// rejected KV entries via `target.rollback_kv`.
pub fn run_eagle3_loop<T: SpecTargetBackend, D: Eagle3DraftModel>(
    target: &mut T,
    draft: &mut D,
    prompt: &[u32],
    max_new_tokens: usize,
    eos_token_id: Option<u32>,
    config: &Eagle3Config,
) -> (Vec<u32>, Vec<Vec<f32>>, SpeculativeStats) {
    assert!(!prompt.is_empty(), "prompt must be non-empty");
    let mut rng = SplitMix64(config.seed);
    let mut stats = SpeculativeStats::default();

    if max_new_tokens == 0 {
        return (Vec::new(), Vec::new(), stats);
    }

    let mut pos = target.kv_len();
    let mut first_logits = Vec::new();
    let mut last_hidden = Vec::new();
    for (idx, &tok) in prompt.iter().enumerate() {
        let capture = if idx + 1 == prompt.len() {
            config.fusion_layers.as_slice()
        } else {
            &[]
        };
        let (logits, hidden) = target.forward_with_hidden(tok, pos, capture);
        pos += 1;
        if idx + 1 == prompt.len() {
            first_logits = logits;
            last_hidden = hidden;
        }
    }

    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut step_logits = Vec::with_capacity(max_new_tokens);

    let first_tok = if config.temperature <= 0.0 {
        argmax(&first_logits)
    } else {
        let p = softmax(&first_logits, config.temperature);
        sample_from_probs(&p, rng.next_f32())
    };
    step_logits.push(first_logits);
    generated.push(first_tok);
    if eos_token_id == Some(first_tok) || generated.len() >= max_new_tokens {
        return (generated, step_logits, stats);
    }

    let mut last_token = first_tok;

    while generated.len() < max_new_tokens {
        let base_len = target.kv_len();
        let remaining = max_new_tokens - generated.len();
        let k = config.draft_steps.min(remaining.saturating_sub(1));

        if k == 0 {
            let (logits, _) = target.forward_with_hidden(last_token, base_len, &[]);
            let tok = if config.temperature <= 0.0 {
                argmax(&logits)
            } else {
                let p = softmax(&logits, config.temperature);
                sample_from_probs(&p, rng.next_f32())
            };
            step_logits.push(logits);
            generated.push(tok);
            break;
        }

        let proposal = draft.propose(last_token, &last_hidden, k, config.temperature);
        let mut target_logits = Vec::with_capacity(k + 1);
        let mut step_hiddens = Vec::with_capacity(k + 1);

        let (l0, h0) =
            target.forward_with_hidden(last_token, base_len, &config.fusion_layers);
        target_logits.push(l0);
        step_hiddens.push(h0);

        for (i, &dtok) in proposal.tokens.iter().enumerate() {
            let (li, hi) = target.forward_with_hidden(
                dtok,
                base_len + 1 + i,
                &config.fusion_layers,
            );
            target_logits.push(li);
            step_hiddens.push(hi);
        }

        let res = verify_drafts(
            &proposal.tokens,
            &proposal.draft_probs,
            &target_logits,
            config.temperature,
            &mut || rng.next_f32(),
        );

        target.rollback_kv(base_len + 1 + res.num_accepted);

        stats.total_drafted += res.num_drafted;
        stats.total_accepted += res.num_accepted;
        stats.verify_rounds += 1;

        for i in 0..res.num_accepted {
            let tok = res.accepted_tokens[i];
            step_logits.push(target_logits[i].clone());
            generated.push(tok);
            if eos_token_id == Some(tok) || generated.len() >= max_new_tokens {
                return (generated, step_logits, stats);
            }
        }

        step_logits.push(target_logits[res.num_accepted].clone());
        generated.push(res.bonus_token);
        if eos_token_id == Some(res.bonus_token) || generated.len() >= max_new_tokens {
            return (generated, step_logits, stats);
        }

        last_token = res.bonus_token;
        last_hidden = step_hiddens[res.num_accepted].clone();
    }

    (generated, step_logits, stats)
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}
