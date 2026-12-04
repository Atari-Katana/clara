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

    /// Serializes the draft head weights into a pure-Rust F32 Safetensors byte buffer.
    pub fn to_safetensors_bytes(&self) -> Vec<u8> {
        let h = self.hidden_size;
        let fusion_in = self.num_fusion_layers * h;
        let tensors: [(&str, &[usize], &[f32]); 6] = [
            ("embed_tokens.weight", &[self.vocab_size, h], &self.embed_tokens),
            ("fc_fusion.weight", &[h, fusion_in], &self.fc_fusion),
            ("w_gate.weight", &[h, h], &self.w_gate),
            ("w_up.weight", &[h, h], &self.w_up),
            ("w_down.weight", &[h, h], &self.w_down),
            ("lm_head.weight", &[self.vocab_size, h], &self.lm_head),
        ];
        st_codec::serialize_f32(&tensors).expect("valid Eagle3DraftHead weights")
    }

    /// Deserializes an [`Eagle3DraftHead`] from F32/F16 Safetensors bytes, validating
    /// dimensions, tensor names, and shapes.
    pub fn from_safetensors_bytes(
        vocab_size: usize,
        hidden_size: usize,
        num_fusion_layers: usize,
        bytes: &[u8],
        seed: u64,
    ) -> Result<Self, String> {
        if vocab_size == 0 || hidden_size == 0 || num_fusion_layers == 0 {
            return Err(
                "vocab_size, hidden_size, and num_fusion_layers must all be > 0".to_string(),
            );
        }
        let fusion_in = num_fusion_layers
            .checked_mul(hidden_size)
            .ok_or_else(|| "num_fusion_layers * hidden_size overflow".to_string())?;
        let tensors = st_codec::deserialize(bytes)?;

        let embed_tokens =
            st_codec::take_f32(&tensors, "embed_tokens.weight", &[vocab_size, hidden_size])?;
        let fc_fusion =
            st_codec::take_f32(&tensors, "fc_fusion.weight", &[hidden_size, fusion_in])?;
        let w_gate = st_codec::take_f32(&tensors, "w_gate.weight", &[hidden_size, hidden_size])?;
        let w_up = st_codec::take_f32(&tensors, "w_up.weight", &[hidden_size, hidden_size])?;
        let w_down = st_codec::take_f32(&tensors, "w_down.weight", &[hidden_size, hidden_size])?;
        let lm_head = st_codec::take_f32(&tensors, "lm_head.weight", &[vocab_size, hidden_size])?;

        Ok(Self::from_weights(
            vocab_size,
            hidden_size,
            num_fusion_layers,
            embed_tokens,
            fc_fusion,
            w_gate,
            w_up,
            w_down,
            lm_head,
            seed,
        ))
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
    run_eagle3_loop_streaming(
        target,
        draft,
        prompt,
        max_new_tokens,
        eos_token_id,
        config,
        &mut |_, _| {},
    )
}

/// Runs the EAGLE-3 draft-verify speculative decoding loop with exact KV rollback, invoking
/// `on_token(token_id, step)` as each verified/committed token is accepted (starting with
/// step `0` immediately after prefill for accurate TTFT measurement).
pub fn run_eagle3_loop_streaming<T: SpecTargetBackend, D: Eagle3DraftModel>(
    target: &mut T,
    draft: &mut D,
    prompt: &[u32],
    max_new_tokens: usize,
    eos_token_id: Option<u32>,
    config: &Eagle3Config,
    on_token: &mut (impl FnMut(u32, usize) + ?Sized),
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
    on_token(first_tok, 0);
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
            let step_idx = generated.len();
            step_logits.push(logits);
            generated.push(tok);
            on_token(tok, step_idx);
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
            let step_idx = generated.len();
            step_logits.push(target_logits[i].clone());
            generated.push(tok);
            on_token(tok, step_idx);
            if eos_token_id == Some(tok) || generated.len() >= max_new_tokens {
                return (generated, step_logits, stats);
            }
        }

        let bonus_step_idx = generated.len();
        step_logits.push(target_logits[res.num_accepted].clone());
        generated.push(res.bonus_token);
        on_token(res.bonus_token, bonus_step_idx);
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

/// Self-contained pure-Rust Safetensors F32/F16 codec keeping `dreadnought-spec` dependency-free.
mod st_codec {
    use std::collections::BTreeMap;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum DType {
        F32,
        F16,
    }

    impl DType {
        fn byte_size(self) -> usize {
            match self {
                DType::F32 => 4,
                DType::F16 => 2,
            }
        }

        fn parse(s: &str) -> Result<Self, String> {
            match s {
                "F32" => Ok(DType::F32),
                "F16" => Ok(DType::F16),
                other => Err(format!("unsupported safetensors dtype '{other}'")),
            }
        }
    }

    pub struct TensorView<'a> {
        pub dtype: DType,
        pub shape: Vec<usize>,
        pub data: &'a [u8],
    }

    impl<'a> TensorView<'a> {
        fn to_f32_vec(&self) -> Result<Vec<f32>, String> {
            let count = checked_numel(&self.shape)?;
            let expected = count
                .checked_mul(self.dtype.byte_size())
                .ok_or_else(|| "tensor byte size overflow".to_string())?;
            if self.data.len() != expected {
                return Err(format!(
                    "tensor byte length mismatch: expected {expected}, got {}",
                    self.data.len()
                ));
            }
            let mut out = Vec::with_capacity(count);
            match self.dtype {
                DType::F32 => {
                    for chunk in self.data.chunks_exact(4) {
                        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                    }
                }
                DType::F16 => {
                    for chunk in self.data.chunks_exact(2) {
                        out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                    }
                }
            }
            Ok(out)
        }
    }

    pub fn f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits >> 15) as u32) << 31;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let mant = (bits & 0x03FF) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let mut m = mant;
            let mut f32_exp = 113u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                f32_exp -= 1;
            }
            return f32::from_bits(sign | (f32_exp << 23) | ((m & 0x03FF) << 13));
        }
        if exp == 31 {
            return if mant == 0 {
                f32::from_bits(sign | 0x7F80_0000)
            } else {
                f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
            };
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    pub fn serialize_f32(tensors: &[(&str, &[usize], &[f32])]) -> Result<Vec<u8>, String> {
        let mut ordered: BTreeMap<&str, (&[usize], &[f32])> = BTreeMap::new();
        for &(name, shape, values) in tensors {
            let numel = checked_numel(shape)?;
            if values.len() != numel {
                return Err(format!(
                    "tensor '{name}' length mismatch: expected {numel}, got {}",
                    values.len()
                ));
            }
            if ordered.insert(name, (shape, values)).is_some() {
                return Err(format!("duplicate tensor name '{name}'"));
            }
        }

        let mut header = String::from("{");
        let mut offset = 0usize;
        for (idx, (name, (shape, values))) in ordered.iter().enumerate() {
            if idx > 0 {
                header.push(',');
            }
            let byte_len = values.len() * 4;
            let end = offset
                .checked_add(byte_len)
                .ok_or_else(|| "safetensors payload overflow".to_string())?;
            push_json_string(&mut header, name);
            header.push_str(":{\"dtype\":\"F32\",\"shape\":[");
            for (s_idx, dim) in shape.iter().enumerate() {
                if s_idx > 0 {
                    header.push(',');
                }
                header.push_str(&dim.to_string());
            }
            header.push_str("],\"data_offsets\":[");
            header.push_str(&offset.to_string());
            header.push(',');
            header.push_str(&end.to_string());
            header.push_str("]}");
            offset = end;
        }
        header.push('}');
        let pad = (8 - (header.len() % 8)) % 8;
        for _ in 0..pad {
            header.push(' ');
        }

        let header_bytes = header.as_bytes();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(header_bytes);
        for (_, (_, values)) in ordered {
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(out)
    }

    pub fn deserialize(bytes: &[u8]) -> Result<BTreeMap<String, TensorView<'_>>, String> {
        if bytes.len() < 8 {
            return Err("safetensors buffer shorter than 8-byte header length".to_string());
        }
        let len_bytes: [u8; 8] = bytes[..8]
            .try_into()
            .map_err(|_| "failed to read safetensors header length".to_string())?;
        let header_len = usize::try_from(u64::from_le_bytes(len_bytes))
            .map_err(|_| "safetensors header length exceeds usize".to_string())?;
        let header_end = 8usize
            .checked_add(header_len)
            .ok_or_else(|| "safetensors header end overflow".to_string())?;
        if header_end > bytes.len() {
            return Err("safetensors header length exceeds file size".to_string());
        }
        let header_str = std::str::from_utf8(&bytes[8..header_end])
            .map_err(|e| format!("invalid UTF-8 in safetensors header: {e}"))?;
        let data = &bytes[header_end..];

        let mut parser = JsonParser::new(header_str);
        let root = parser.parse_value(0)?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err("trailing data after safetensors JSON header".to_string());
        }
        let entries = match root {
            JsonValue::Object(entries) => entries,
            _ => return Err("safetensors header root must be a JSON object".to_string()),
        };

        let mut out = BTreeMap::new();
        let mut intervals: Vec<(usize, usize)> = Vec::new();
        for (name, val) in entries {
            if name == "__metadata__" {
                continue;
            }
            if out.contains_key(&name) {
                return Err(format!("duplicate tensor key '{name}'"));
            }
            let obj = match val {
                JsonValue::Object(fields) => fields,
                _ => return Err(format!("tensor '{name}' metadata must be an object")),
            };
            let mut dtype_opt = None;
            let mut shape_opt = None;
            let mut offsets_opt = None;
            for (k, v) in obj {
                match k.as_str() {
                    "dtype" => {
                        let s = v
                            .as_str()
                            .ok_or_else(|| format!("tensor '{name}' dtype must be a string"))?;
                        dtype_opt = Some(DType::parse(s)?);
                    }
                    "shape" => {
                        let arr = v
                            .as_array()
                            .ok_or_else(|| format!("tensor '{name}' shape must be an array"))?;
                        let mut shape = Vec::with_capacity(arr.len());
                        for item in arr {
                            shape.push(item.as_usize().ok_or_else(|| {
                                format!("tensor '{name}' shape dims must be non-negative integers")
                            })?);
                        }
                        shape_opt = Some(shape);
                    }
                    "data_offsets" => {
                        let arr = v.as_array().ok_or_else(|| {
                            format!("tensor '{name}' data_offsets must be an array")
                        })?;
                        if arr.len() != 2 {
                            return Err(format!(
                                "tensor '{name}' data_offsets must have 2 elements"
                            ));
                        }
                        let start = arr[0].as_usize().ok_or_else(|| {
                            format!("tensor '{name}' data_offsets[0] must be non-negative integer")
                        })?;
                        let end = arr[1].as_usize().ok_or_else(|| {
                            format!("tensor '{name}' data_offsets[1] must be non-negative integer")
                        })?;
                        offsets_opt = Some((start, end));
                    }
                    _ => {}
                }
            }
            let dtype = dtype_opt.ok_or_else(|| format!("tensor '{name}' missing dtype"))?;
            let shape = shape_opt.ok_or_else(|| format!("tensor '{name}' missing shape"))?;
            let (start, end) =
                offsets_opt.ok_or_else(|| format!("tensor '{name}' missing data_offsets"))?;
            if start > end || end > data.len() {
                return Err(format!("tensor '{name}' data_offsets [{start}, {end}] out of bounds"));
            }
            let expected = checked_numel(&shape)?
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| format!("tensor '{name}' size overflow"))?;
            if end - start != expected {
                return Err(format!("tensor '{name}' byte span mismatch"));
            }
            intervals.push((start, end));
            out.insert(
                name,
                TensorView {
                    dtype,
                    shape,
                    data: &data[start..end],
                },
            );
        }
        intervals.sort_unstable();
        for pair in intervals.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err("overlapping safetensors data offsets".to_string());
            }
        }
        Ok(out)
    }

    pub fn take_f32(
        tensors: &BTreeMap<String, TensorView<'_>>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f32>, String> {
        let view = tensors
            .get(name)
            .ok_or_else(|| format!("missing required tensor '{name}'"))?;
        if view.shape.as_slice() != expected_shape {
            return Err(format!(
                "tensor '{name}' shape mismatch: expected {expected_shape:?}, got {:?}",
                view.shape
            ));
        }
        view.to_f32_vec()
    }

    fn checked_numel(shape: &[usize]) -> Result<usize, String> {
        let mut prod = 1usize;
        for &d in shape {
            prod = prod
                .checked_mul(d)
                .ok_or_else(|| "tensor shape overflow".to_string())?;
        }
        Ok(prod)
    }

    fn push_json_string(out: &mut String, s: &str) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    use std::fmt::Write as _;
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    enum JsonValue {
        Null,
        Bool,
        Uint(u64),
        OtherNumber,
        Str(String),
        Array(Vec<JsonValue>),
        Object(Vec<(String, JsonValue)>),
    }

    impl JsonValue {
        fn as_str(&self) -> Option<&str> {
            match self {
                JsonValue::Str(s) => Some(s.as_str()),
                _ => None,
            }
        }

        fn as_array(&self) -> Option<&[JsonValue]> {
            match self {
                JsonValue::Array(a) => Some(a.as_slice()),
                _ => None,
            }
        }

        fn as_usize(&self) -> Option<usize> {
            match self {
                JsonValue::Uint(v) => usize::try_from(*v).ok(),
                _ => None,
            }
        }
    }

    struct JsonParser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> JsonParser<'a> {
        fn new(s: &'a str) -> Self {
            Self {
                bytes: s.as_bytes(),
                pos: 0,
            }
        }

        fn is_eof(&self) -> bool {
            self.pos >= self.bytes.len()
        }

        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn skip_ws(&mut self) {
            while let Some(b) = self.peek() {
                if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
            match self.peek() {
                Some(b) if b == expected => {
                    self.pos += 1;
                    Ok(())
                }
                _ => Err(format!("expected '{}' at byte {}", expected as char, self.pos)),
            }
        }

        fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
            if depth > 64 {
                return Err("JSON nesting depth exceeded".to_string());
            }
            self.skip_ws();
            let b = self.peek().ok_or_else(|| "unexpected EOF in JSON".to_string())?;
            match b {
                b'{' => self.parse_object(depth + 1),
                b'[' => self.parse_array(depth + 1),
                b'"' => self.parse_string().map(JsonValue::Str),
                b't' => self.consume_literal(b"true", JsonValue::Bool),
                b'f' => self.consume_literal(b"false", JsonValue::Bool),
                b'n' => self.consume_literal(b"null", JsonValue::Null),
                b'-' | b'0'..=b'9' => self.parse_number(),
                other => Err(format!("unexpected JSON byte '{}'", other as char)),
            }
        }

        fn consume_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, String> {
            if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
                self.pos += lit.len();
                Ok(val)
            } else {
                Err("invalid JSON literal".to_string())
            }
        }

        fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
            self.expect_byte(b'{')?;
            self.skip_ws();
            let mut entries = Vec::new();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(JsonValue::Object(entries));
            }
            loop {
                self.skip_ws();
                let key = self.parse_string()?;
                self.skip_ws();
                self.expect_byte(b':')?;
                let val = self.parse_value(depth)?;
                entries.push((key, val));
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        break;
                    }
                    _ => return Err("expected ',' or '}' in JSON object".to_string()),
                }
            }
            Ok(JsonValue::Object(entries))
        }

        fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
            self.expect_byte(b'[')?;
            self.skip_ws();
            let mut items = Vec::new();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsonValue::Array(items));
            }
            loop {
                let val = self.parse_value(depth)?;
                items.push(val);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        break;
                    }
                    _ => return Err("expected ',' or ']' in JSON array".to_string()),
                }
            }
            Ok(JsonValue::Array(items))
        }

        fn parse_string(&mut self) -> Result<String, String> {
            self.expect_byte(b'"')?;
            let mut out = String::new();
            while let Some(b) = self.peek() {
                match b {
                    b'"' => {
                        self.pos += 1;
                        return Ok(out);
                    }
                    b'\\' => {
                        self.pos += 1;
                        let esc = self
                            .peek()
                            .ok_or_else(|| "unterminated JSON escape".to_string())?;
                        self.pos += 1;
                        match esc {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'b' => out.push('\u{0008}'),
                            b'f' => out.push('\u{000C}'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => {
                                let code = self.parse_hex4()?;
                                if (0xD800..=0xDBFF).contains(&code) {
                                    if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                        return Err("unpaired surrogate".to_string());
                                    }
                                    self.pos += 2;
                                    let low = self.parse_hex4()?;
                                    if !(0xDC00..=0xDFFF).contains(&low) {
                                        return Err("invalid low surrogate".to_string());
                                    }
                                    let combined = 0x10000
                                        + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                    let ch = char::from_u32(combined)
                                        .ok_or_else(|| "invalid unicode".to_string())?;
                                    out.push(ch);
                                } else {
                                    let ch = char::from_u32(code as u32)
                                        .ok_or_else(|| "invalid unicode".to_string())?;
                                    out.push(ch);
                                }
                            }
                            _ => return Err("invalid JSON escape".to_string()),
                        }
                    }
                    0x00..=0x1F => return Err("control char in JSON string".to_string()),
                    _ => {
                        let rest = std::str::from_utf8(&self.bytes[self.pos..])
                            .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                        let ch = rest.chars().next().ok_or_else(|| "EOF".to_string())?;
                        out.push(ch);
                        self.pos += ch.len_utf8();
                    }
                }
            }
            Err("unterminated JSON string".to_string())
        }

        fn parse_hex4(&mut self) -> Result<u16, String> {
            let slice = self
                .bytes
                .get(self.pos..self.pos + 4)
                .ok_or_else(|| "truncated \\uXXXX".to_string())?;
            let hex = std::str::from_utf8(slice).map_err(|_| "invalid hex".to_string())?;
            let val = u16::from_str_radix(hex, 16).map_err(|_| "invalid hex".to_string())?;
            self.pos += 4;
            Ok(val)
        }

        fn parse_number(&mut self) -> Result<JsonValue, String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            let dstart = self.pos;
            match self.peek() {
                Some(b'0') => self.pos += 1,
                Some(b'1'..=b'9') => {
                    while matches!(self.peek(), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                _ => return Err("invalid JSON number".to_string()),
            }
            let mut is_uint = self.bytes[start] != b'-';
            if self.peek() == Some(b'.') {
                is_uint = false;
                self.pos += 1;
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err("invalid JSON fraction".to_string());
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                is_uint = false;
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                if !matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err("invalid JSON exponent".to_string());
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if is_uint {
                let s = std::str::from_utf8(&self.bytes[dstart..self.pos])
                    .map_err(|_| "invalid UTF-8".to_string())?;
                Ok(JsonValue::Uint(
                    s.parse::<u64>().map_err(|_| "integer overflow".to_string())?,
                ))
            } else {
                Ok(JsonValue::OtherNumber)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eagle3_draft_head_safetensors_f32_roundtrip_is_bit_exact() {
        let mut orig = Eagle3DraftHead::new_deterministic(32, 16, 3, 77);
        let bytes = orig.to_safetensors_bytes();
        let mut reloaded = Eagle3DraftHead::from_safetensors_bytes(32, 16, 3, &bytes, 77).unwrap();

        let hidden = vec![vec![0.25f32; 16]; 3];
        let p1 = orig.propose(5, &hidden, 4, 0.0);
        let p2 = reloaded.propose(5, &hidden, 4, 0.0);
        assert_eq!(p1.tokens, p2.tokens);
        for (a, b) in p1.draft_probs.iter().zip(p2.draft_probs.iter()) {
            let ba: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
            let bb: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
            assert_eq!(ba, bb);
        }

        // Wrong shape and malformed inputs return Err without panicking
        assert!(Eagle3DraftHead::from_safetensors_bytes(31, 16, 3, &bytes, 77).is_err());
        assert!(Eagle3DraftHead::from_safetensors_bytes(32, 16, 3, &[1, 2, 3], 77).is_err());
    }

    #[test]
    fn eagle3_draft_head_safetensors_f16_tolerance_and_streaming_loop() {
        // Construct a minimal F16 safetensors payload directly
        let vocab = 8usize;
        let h = 4usize;
        let fusion = 2usize;
        let f16_one_bytes = 0x3C00u16.to_le_bytes(); // 1.0 in f16
        let mk_f16 = |len: usize| -> Vec<u8> {
            let mut v = Vec::with_capacity(len * 2);
            for _ in 0..len {
                v.extend_from_slice(&f16_one_bytes);
            }
            v
        };
        let specs = [
            ("embed_tokens.weight", vec![vocab, h], mk_f16(vocab * h)),
            ("fc_fusion.weight", vec![h, fusion * h], mk_f16(h * fusion * h)),
            ("w_gate.weight", vec![h, h], mk_f16(h * h)),
            ("w_up.weight", vec![h, h], mk_f16(h * h)),
            ("w_down.weight", vec![h, h], mk_f16(h * h)),
            ("lm_head.weight", vec![vocab, h], mk_f16(vocab * h)),
        ];
        let mut hdr = String::from("{");
        let mut off = 0usize;
        let mut body = Vec::new();
        for (idx, (name, shape, data)) in specs.iter().enumerate() {
            if idx > 0 {
                hdr.push(',');
            }
            let end = off + data.len();
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"F16\",\"shape\":{shape:?},\"data_offsets\":[{off},{end}]}}"
            ));
            off = end;
            body.extend_from_slice(data);
        }
        hdr.push('}');
        let mut buf = Vec::new();
        buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        buf.extend_from_slice(hdr.as_bytes());
        buf.extend_from_slice(&body);

        let mut head = Eagle3DraftHead::from_safetensors_bytes(vocab, h, fusion, &buf, 1).unwrap();
        let proposal = head.propose(0, &[vec![0.5; h], vec![0.5; h]], 2, 0.0);
        assert_eq!(proposal.tokens.len(), 2);

        // Verify streaming loop matches non-streaming loop
        struct ToyTarget {
            kv_len: usize,
            vocab: usize,
            h: usize,
        }
        impl SpecTargetBackend for ToyTarget {
            fn forward_with_hidden(
                &mut self,
                token_id: u32,
                _pos: usize,
                capture_layers: &[usize],
            ) -> (Vec<f32>, Vec<Vec<f32>>) {
                self.kv_len += 1;
                let mut logits = vec![-1.0f32; self.vocab];
                logits[((token_id as usize) + 1) % self.vocab] = 5.0;
                let h = capture_layers.iter().map(|_| vec![0.5f32; self.h]).collect();
                (logits, h)
            }
            fn kv_len(&self) -> usize {
                self.kv_len
            }
            fn rollback_kv(&mut self, new_len: usize) {
                self.kv_len = new_len;
            }
        }

        let cfg = Eagle3Config {
            draft_steps: 2,
            fusion_layers: vec![0, 1],
            temperature: 0.0,
            seed: 42,
        };
        let mut t1 = ToyTarget { kv_len: 0, vocab, h };
        let mut d1 = Eagle3DraftHead::new_deterministic(vocab, h, fusion, 9);
        let (g1, _, s1) = run_eagle3_loop(&mut t1, &mut d1, &[1, 2], 6, None, &cfg);

        let mut t2 = ToyTarget { kv_len: 0, vocab, h };
        let mut d2 = Eagle3DraftHead::new_deterministic(vocab, h, fusion, 9);
        let mut streamed = Vec::new();
        let (g2, _, s2) = run_eagle3_loop_streaming(
            &mut t2,
            &mut d2,
            &[1, 2],
            6,
            None,
            &cfg,
            &mut |tok, step| streamed.push((step, tok)),
        );

        assert_eq!(g1, g2);
        assert_eq!(s1.total_accepted, s2.total_accepted);
        assert_eq!(streamed.len(), g2.len());
        for (i, &(step, tok)) in streamed.iter().enumerate() {
            assert_eq!(step, i);
            assert_eq!(tok, g2[i]);
        }
    }
}
