use super::math::{argmax, matvec, sample_from_probs, softmax, SplitMix64};
use super::st_codec;
use super::types::{DraftProposal, Eagle3DraftModel};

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
            let next_tok = if temperature.is_nan() || temperature <= 0.0 {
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
