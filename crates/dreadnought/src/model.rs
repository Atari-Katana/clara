//! Pure-Rust decoder-only Transformer forward pass (RMSNorm, RoPE, GQA, SwiGLU).

use crate::kv::KvCache;
use crate::rng::Rng;

/// Architectural configuration for a decoder-only Transformer.
#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

impl TransformerConfig {
    /// Small deterministic configuration for fast pure-Rust tests.
    pub fn tiny_test() -> Self {
        Self {
            vocab_size: 128,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            intermediate_size: 128,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
        }
    }
}

/// Output of a single-token forward pass with optional intermediate hidden captures.
#[derive(Debug, Clone)]
pub struct ForwardOutput {
    pub logits: Vec<f32>,
    pub captured_hidden: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
struct TransformerLayer {
    attn_norm: Vec<f32>,
    wq: Vec<f32>, // [num_heads * head_dim, hidden_size]
    wk: Vec<f32>, // [num_kv_heads * head_dim, hidden_size]
    wv: Vec<f32>, // [num_kv_heads * head_dim, hidden_size]
    wo: Vec<f32>, // [hidden_size, num_heads * head_dim]
    ffn_norm: Vec<f32>,
    w_gate: Vec<f32>, // [intermediate_size, hidden_size]
    w_up: Vec<f32>,   // [intermediate_size, hidden_size]
    w_down: Vec<f32>, // [hidden_size, intermediate_size]
}

/// Pure-Rust decoder-only Transformer model.
#[derive(Debug, Clone)]
pub struct TransformerModel {
    config: TransformerConfig,
    embed_tokens: Vec<f32>, // [vocab_size, hidden_size]
    layers: Vec<TransformerLayer>,
    final_norm: Vec<f32>, // [hidden_size]
    lm_head: Vec<f32>,    // [vocab_size, hidden_size]
}

impl TransformerModel {
    /// Builds a deterministic Transformer model with Xavier/normal-scaled weights.
    pub fn new_deterministic(config: TransformerConfig, seed: u64) -> Self {
        assert_eq!(config.num_heads * config.head_dim, config.hidden_size);
        assert_eq!(config.num_heads % config.num_kv_heads, 0);
        assert_eq!(config.head_dim % 2, 0);

        let mut rng = Rng::new(seed);
        let h = config.hidden_size;
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let inter = config.intermediate_size;

        let embed_tokens = sample_matrix(&mut rng, config.vocab_size * h, h);
        let mut layers = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            layers.push(TransformerLayer {
                attn_norm: vec![1.0; h],
                wq: sample_matrix(&mut rng, q_dim * h, h),
                wk: sample_matrix(&mut rng, kv_dim * h, h),
                wv: sample_matrix(&mut rng, kv_dim * h, h),
                wo: sample_matrix(&mut rng, h * q_dim, q_dim),
                ffn_norm: vec![1.0; h],
                w_gate: sample_matrix(&mut rng, inter * h, h),
                w_up: sample_matrix(&mut rng, inter * h, h),
                w_down: sample_matrix(&mut rng, h * inter, inter),
            });
        }
        let final_norm = vec![1.0; h];
        let lm_head = sample_matrix(&mut rng, config.vocab_size * h, h);

        Self {
            config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        }
    }

    /// Returns the model configuration.
    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    /// Returns a slice of the embedding table `[vocab_size, hidden_size]`.
    pub fn embed_tokens(&self) -> &[f32] {
        &self.embed_tokens
    }

    /// Returns a slice of the LM head matrix `[vocab_size, hidden_size]`.
    pub fn lm_head(&self) -> &[f32] {
        &self.lm_head
    }

    /// Runs a single-token causal forward pass updating `kv` in place.
    pub fn forward_token(&self, token_id: u32, pos: usize, kv: &mut dyn KvCache) -> Vec<f32> {
        self.forward_token_with_hidden(token_id, pos, kv, &[])
            .logits
    }

    /// Runs a single-token causal forward pass and optionally captures post-layer hidden states.
    pub fn forward_token_with_hidden(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut dyn KvCache,
        capture_layers: &[usize],
    ) -> ForwardOutput {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let tid = token_id as usize;
        assert!(tid < cfg.vocab_size, "token_id {tid} >= vocab_size");
        assert!(pos < cfg.max_seq_len, "pos {pos} >= max_seq_len");

        let mut x = self.embed_tokens[tid * h..(tid + 1) * h].to_vec();
        let mut captured_hidden = vec![Vec::new(); capture_layers.len()];

        let mut norm_buf = vec![0.0f32; h];
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut all_k = Vec::new();
        let mut all_v = Vec::new();
        let mut attn_out = vec![0.0f32; q_dim];
        let mut o_proj = vec![0.0f32; h];
        let mut gate = vec![0.0f32; cfg.intermediate_size];
        let mut up = vec![0.0f32; cfg.intermediate_size];
        let mut ffn_proj = vec![0.0f32; h];

        let group_size = cfg.num_heads / cfg.num_kv_heads;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rms_norm(&x, &layer.attn_norm, cfg.rms_norm_eps, &mut norm_buf);

            matvec(&layer.wq, &norm_buf, q_dim, h, &mut q);
            matvec(&layer.wk, &norm_buf, kv_dim, h, &mut k);
            matvec(&layer.wv, &norm_buf, kv_dim, h, &mut v);

            apply_rope(&mut q, cfg.num_heads, cfg.head_dim, pos, cfg.rope_theta);
            apply_rope(&mut k, cfg.num_kv_heads, cfg.head_dim, pos, cfg.rope_theta);

            kv.append(layer_idx, &k, &v);
            kv.read_layer(layer_idx, &mut all_k, &mut all_v);

            let total_len = all_k.len() / kv_dim;
            attn_out.fill(0.0);

            for head in 0..cfg.num_heads {
                let kv_head = head / group_size;
                let q_head = &q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                let mut scores = vec![0.0f32; total_len];
                let mut max_score = f32::NEG_INFINITY;

                for t in 0..total_len {
                    let k_offset = t * kv_dim + kv_head * cfg.head_dim;
                    let k_vec = &all_k[k_offset..k_offset + cfg.head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..cfg.head_dim {
                        dot += q_head[d] * k_vec[d];
                    }
                    let s = dot * scale;
                    scores[t] = s;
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
                for t in 0..total_len {
                    let w = scores[t] * inv_sum;
                    let v_offset = t * kv_dim + kv_head * cfg.head_dim;
                    let v_vec = &all_v[v_offset..v_offset + cfg.head_dim];
                    for d in 0..cfg.head_dim {
                        out_head[d] += w * v_vec[d];
                    }
                }
            }

            matvec(&layer.wo, &attn_out, h, q_dim, &mut o_proj);
            for i in 0..h {
                x[i] += o_proj[i];
            }

            rms_norm(&x, &layer.ffn_norm, cfg.rms_norm_eps, &mut norm_buf);
            matvec(&layer.w_gate, &norm_buf, cfg.intermediate_size, h, &mut gate);
            matvec(&layer.w_up, &norm_buf, cfg.intermediate_size, h, &mut up);
            for i in 0..cfg.intermediate_size {
                let g = gate[i];
                let silu = g / (1.0 + (-g).exp());
                gate[i] = silu * up[i];
            }
            matvec(&layer.w_down, &gate, h, cfg.intermediate_size, &mut ffn_proj);
            for i in 0..h {
                x[i] += ffn_proj[i];
            }

            for (cap_idx, &target_layer) in capture_layers.iter().enumerate() {
                if target_layer == layer_idx {
                    captured_hidden[cap_idx] = x.clone();
                }
            }
        }

        rms_norm(&x, &self.final_norm, cfg.rms_norm_eps, &mut norm_buf);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        matvec(&self.lm_head, &norm_buf, cfg.vocab_size, h, &mut logits);

        ForwardOutput {
            logits,
            captured_hidden,
        }
    }
}

fn sample_matrix(rng: &mut Rng, len: usize, fan_in: usize) -> Vec<f32> {
    let std = 1.0 / (fan_in as f32).sqrt();
    let mut w = Vec::with_capacity(len);
    for _ in 0..len {
        w.push(rng.next_normal_f32() * std);
    }
    w
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mut sq_sum = 0.0f32;
    for &v in x {
        sq_sum += v * v;
    }
    let inv_rms = 1.0 / (sq_sum / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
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

fn apply_rope(x: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for head in 0..num_heads {
        let slice = &mut x[head * head_dim..(head + 1) * head_dim];
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = (pos as f32) * freq;
            let (sin, cos) = angle.sin_cos();
            let x0 = slice[2 * i];
            let x1 = slice[2 * i + 1];
            slice[2 * i] = x0 * cos - x1 * sin;
            slice[2 * i + 1] = x0 * sin + x1 * cos;
        }
    }
}
