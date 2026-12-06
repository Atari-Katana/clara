use super::hf_config::Eagle3HfConfig;
use super::math::{
    apply_rope_neox, argmax, matvec, rms_norm, sample_from_probs, softmax, SplitMix64,
};
use super::st_codec;
use super::types::{DraftProposal, Eagle3DraftModel};

/// Full 1-layer Transformer EAGLE-3 draft model loaded from Hugging Face checkpoints
/// (`fc.weight`, `midlayer.*`, `norm.weight`, `lm_head.weight`, and optional `d2t` / `t2d` maps).
#[derive(Debug, Clone)]
pub struct Eagle3HfDraftModel {
    config: Eagle3HfConfig,
    embed_tokens: std::sync::Arc<[f32]>, // [vocab_size, hidden_size] shared from target model
    fc: Vec<f32>,                       // [hidden_size, num_fusion_layers * hidden_size]
    input_layernorm: Vec<f32>,
    hidden_norm: Vec<f32>,
    wq: Vec<f32>, // [q_dim, 2 * hidden_size]
    wk: Vec<f32>, // [kv_dim, 2 * hidden_size]
    wv: Vec<f32>, // [kv_dim, 2 * hidden_size]
    wo: Vec<f32>, // [hidden_size, q_dim]
    post_attn_norm: Vec<f32>,
    w_gate: Vec<f32>, // [intermediate_size, hidden_size]
    w_up: Vec<f32>,   // [intermediate_size, hidden_size]
    w_down: Vec<f32>, // [hidden_size, intermediate_size]
    norm: Vec<f32>,   // [hidden_size]
    lm_head: Vec<f32>,
    d2t: Option<Vec<i64>>, // [draft_vocab_size]: target_id = draft_id + d2t[draft_id]
    _t2d: Option<Vec<bool>>,
    rng: SplitMix64,
}

impl Eagle3HfDraftModel {
    /// Loads a Hugging Face EAGLE-3 checkpoint directory (`config.json` + `model.safetensors`)
    /// paired with the target model's `embed_tokens` table.
    pub fn from_hf_dir(
        dir: &std::path::Path,
        embed_tokens: impl Into<std::sync::Arc<[f32]>>,
        seed: u64,
    ) -> Result<Self, String> {
        let cfg_path = dir.join("config.json");
        let weights_path = dir.join("model.safetensors");
        let cfg_text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let cfg = Eagle3HfConfig::from_hf_config_json(&cfg_text)?;
        let bytes = std::fs::read(&weights_path)
            .map_err(|e| format!("failed to read {}: {e}", weights_path.display()))?;
        Self::from_safetensors_bytes(cfg, embed_tokens, &bytes, seed)
    }

    /// Parses an [`Eagle3HfDraftModel`] from F32/F16/BF16 Safetensors bytes.
    pub fn from_safetensors_bytes(
        mut config: Eagle3HfConfig,
        embed_tokens: impl Into<std::sync::Arc<[f32]>>,
        bytes: &[u8],
        seed: u64,
    ) -> Result<Self, String> {
        config.validate()?;
        let embed_tokens: std::sync::Arc<[f32]> = embed_tokens.into();
        let h = config.hidden_size;
        let expected_emb = config
            .vocab_size
            .checked_mul(h)
            .ok_or_else(|| "vocab_size * hidden_size overflow".to_string())?;
        if embed_tokens.len() != expected_emb {
            return Err(format!(
                "target embed_tokens length mismatch: expected {expected_emb}, got {}",
                embed_tokens.len()
            ));
        }
        let tensors = st_codec::deserialize(bytes)?;

        // Infer num_fusion_layers from `fc.weight` when config.json omits it
        let fc_view = tensors
            .get("fc.weight")
            .ok_or_else(|| "missing required tensor 'fc.weight'".to_string())?;
        if fc_view.shape.len() != 2 || fc_view.shape[0] != h || fc_view.shape[1] == 0 || fc_view.shape[1] % h != 0 {
            return Err(format!(
                "tensor 'fc.weight' incompatible with hidden_size={h}: got {:?}",
                fc_view.shape
            ));
        }
        config.num_fusion_layers = fc_view.shape[1] / h;
        let fc = fc_view.to_f32_vec()?;

        let q_dim = config
            .num_heads
            .checked_mul(config.head_dim)
            .ok_or_else(|| "num_heads * head_dim overflow".to_string())?;
        let kv_dim = config
            .num_kv_heads
            .checked_mul(config.head_dim)
            .ok_or_else(|| "num_kv_heads * head_dim overflow".to_string())?;
        let two_h = h
            .checked_mul(2)
            .ok_or_else(|| "hidden_size * 2 overflow".to_string())?;
        let inter = config.intermediate_size;
        let dv = config.draft_vocab_size;

        let input_layernorm = st_codec::take_f32(&tensors, "midlayer.input_layernorm.weight", &[h])?;
        let hidden_norm = st_codec::take_f32(&tensors, "midlayer.hidden_norm.weight", &[h])?;
        let wq = st_codec::take_f32(&tensors, "midlayer.self_attn.q_proj.weight", &[q_dim, two_h])?;
        let wk = st_codec::take_f32(&tensors, "midlayer.self_attn.k_proj.weight", &[kv_dim, two_h])?;
        let wv = st_codec::take_f32(&tensors, "midlayer.self_attn.v_proj.weight", &[kv_dim, two_h])?;
        let wo = st_codec::take_f32(&tensors, "midlayer.self_attn.o_proj.weight", &[h, q_dim])?;
        let post_attn_norm =
            st_codec::take_f32(&tensors, "midlayer.post_attention_layernorm.weight", &[h])?;
        let w_gate = st_codec::take_f32(&tensors, "midlayer.mlp.gate_proj.weight", &[inter, h])?;
        let w_up = st_codec::take_f32(&tensors, "midlayer.mlp.up_proj.weight", &[inter, h])?;
        let w_down = st_codec::take_f32(&tensors, "midlayer.mlp.down_proj.weight", &[h, inter])?;
        let norm = st_codec::take_f32(&tensors, "norm.weight", &[h])?;
        let lm_head = st_codec::take_f32(&tensors, "lm_head.weight", &[dv, h])?;

        let d2t = if let Some(view) = tensors.get("d2t") {
            if view.shape.as_slice() != [dv] {
                return Err(format!(
                    "tensor 'd2t' shape mismatch: expected [{dv}], got {:?}",
                    view.shape
                ));
            }
            Some(view.to_i64_vec()?)
        } else {
            None
        };
        let t2d = if let Some(view) = tensors.get("t2d") {
            if view.shape.as_slice() != [config.vocab_size] {
                return Err(format!(
                    "tensor 't2d' shape mismatch: expected [{}], got {:?}",
                    config.vocab_size, view.shape
                ));
            }
            Some(view.to_bool_vec()?)
        } else {
            None
        };

        Ok(Self {
            config,
            embed_tokens,
            fc,
            input_layernorm,
            hidden_norm,
            wq,
            wk,
            wv,
            wo,
            post_attn_norm,
            w_gate,
            w_up,
            w_down,
            norm,
            lm_head,
            d2t,
            _t2d: t2d,
            rng: SplitMix64(seed),
        })
    }

    pub fn config(&self) -> &Eagle3HfConfig {
        &self.config
    }

    fn fuse_features(&self, fused_hidden: &[Vec<f32>]) -> Vec<f32> {
        let h = self.config.hidden_size;
        let fusion_in = self.config.num_fusion_layers * h;
        let mut concat = vec![0.0f32; fusion_in];
        for (i, layer_h) in fused_hidden
            .iter()
            .take(self.config.num_fusion_layers)
            .enumerate()
        {
            let copy_len = layer_h.len().min(h);
            concat[i * h..i * h + copy_len].copy_from_slice(&layer_h[..copy_len]);
        }
        let mut out = vec![0.0f32; h];
        matvec(&self.fc, &concat, h, fusion_in, &mut out);
        out
    }

    fn map_draft_to_target(&self, draft_id: usize) -> u32 {
        let mapped = if let Some(ref d2t) = self.d2t {
            (draft_id as i64).saturating_add(d2t[draft_id])
        } else {
            draft_id as i64
        };
        mapped.clamp(0, (self.config.vocab_size.saturating_sub(1)) as i64) as u32
    }

    fn forward_draft_step(
        &self,
        state: &[f32],
        token_id: u32,
        pos: usize,
        k_hist: &mut Vec<f32>,
        v_hist: &mut Vec<f32>,
    ) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let tid = (token_id as usize).min(cfg.vocab_size - 1);
        let emb = &self.embed_tokens[tid * h..(tid + 1) * h];

        let mut concat = vec![0.0f32; 2 * h];
        rms_norm(emb, &self.input_layernorm, cfg.rms_norm_eps, &mut concat[..h]);
        rms_norm(state, &self.hidden_norm, cfg.rms_norm_eps, &mut concat[h..]);

        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        matvec(&self.wq, &concat, q_dim, 2 * h, &mut q);
        matvec(&self.wk, &concat, kv_dim, 2 * h, &mut k);
        matvec(&self.wv, &concat, kv_dim, 2 * h, &mut v);

        apply_rope_neox(&mut q, cfg.num_heads, cfg.head_dim, pos, cfg.rope_theta);
        apply_rope_neox(&mut k, cfg.num_kv_heads, cfg.head_dim, pos, cfg.rope_theta);

        k_hist.extend_from_slice(&k);
        v_hist.extend_from_slice(&v);
        let total_len = k_hist.len() / kv_dim;
        let group_size = cfg.num_heads / cfg.num_kv_heads;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();

        let mut attn_out = vec![0.0f32; q_dim];
        for head in 0..cfg.num_heads {
            let kv_head = head / group_size;
            let q_head = &q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
            let mut scores = vec![0.0f32; total_len];
            let mut max_score = f32::NEG_INFINITY;
            for (t, score) in scores.iter_mut().enumerate().take(total_len) {
                let k_off = t * kv_dim + kv_head * cfg.head_dim;
                let k_vec = &k_hist[k_off..k_off + cfg.head_dim];
                let mut dot = 0.0f32;
                for d in 0..cfg.head_dim {
                    dot += q_head[d] * k_vec[d];
                }
                let s = dot * scale;
                *score = s;
                if s > max_score {
                    max_score = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                let e = (*s - max_score).exp();
                *s = e;
                sum_exp += e;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let out_head = &mut attn_out[head * cfg.head_dim..(head + 1) * cfg.head_dim];
            for (t, &score) in scores.iter().enumerate().take(total_len) {
                let w = score * inv_sum;
                let v_off = t * kv_dim + kv_head * cfg.head_dim;
                let v_vec = &v_hist[v_off..v_off + cfg.head_dim];
                for d in 0..cfg.head_dim {
                    out_head[d] += w * v_vec[d];
                }
            }
        }

        let mut o_proj = vec![0.0f32; h];
        matvec(&self.wo, &attn_out, h, q_dim, &mut o_proj);
        let mut hidden = vec![0.0f32; h];
        for i in 0..h {
            hidden[i] = state[i] + o_proj[i];
        }

        let mut ffn_in = vec![0.0f32; h];
        rms_norm(&hidden, &self.post_attn_norm, cfg.rms_norm_eps, &mut ffn_in);
        let mut gate = vec![0.0f32; cfg.intermediate_size];
        let mut up = vec![0.0f32; cfg.intermediate_size];
        matvec(&self.w_gate, &ffn_in, cfg.intermediate_size, h, &mut gate);
        matvec(&self.w_up, &ffn_in, cfg.intermediate_size, h, &mut up);
        for i in 0..cfg.intermediate_size {
            let g = gate[i];
            gate[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
        let mut down = vec![0.0f32; h];
        matvec(&self.w_down, &gate, h, cfg.intermediate_size, &mut down);
        for i in 0..h {
            hidden[i] += down[i];
        }

        let mut normed = vec![0.0f32; h];
        rms_norm(&hidden, &self.norm, cfg.rms_norm_eps, &mut normed);
        let mut draft_logits = vec![0.0f32; cfg.draft_vocab_size];
        matvec(
            &self.lm_head,
            &normed,
            cfg.draft_vocab_size,
            h,
            &mut draft_logits,
        );
        (draft_logits, hidden)
    }
}

impl Eagle3DraftModel for Eagle3HfDraftModel {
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
        let mut k_hist = Vec::new();
        let mut v_hist = Vec::new();

        for step in 0..draft_steps {
            let (draft_logits, next_state) =
                self.forward_draft_step(&state, curr_tok, step, &mut k_hist, &mut v_hist);
            state = next_state;

            let d_probs = softmax(&draft_logits, if temperature > 0.0 { temperature } else { 1.0 });
            let draft_idx = if temperature.is_nan() || temperature <= 0.0 {
                argmax(&draft_logits) as usize
            } else {
                sample_from_probs(&d_probs, self.rng.next_f32()) as usize
            };
            let target_tok = self.map_draft_to_target(draft_idx);

            let mut full_probs = vec![0.0f32; self.config.vocab_size];
            for (d_id, &p) in d_probs.iter().enumerate() {
                let tid = self.map_draft_to_target(d_id) as usize;
                full_probs[tid] += p;
            }
            tokens.push(target_tok);
            draft_probs.push(full_probs);
            curr_tok = target_tok;
        }

        DraftProposal {
            tokens,
            draft_probs,
        }
    }
}
