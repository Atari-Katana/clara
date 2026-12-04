//! Pure-Rust decoder-only Transformer forward pass (RMSNorm, RoPE, GQA, SwiGLU).

use crate::kv::KvCache;
use crate::rng::Rng;
use crate::safetensors::{deserialize_safetensors, serialize_f32_safetensors, TensorView};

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

    /// Compact configuration sized for byte-level BPE (`vocab_size >= 256`).
    pub fn tiny_byte_bpe(vocab_size: usize) -> Self {
        Self {
            vocab_size: vocab_size.max(256),
            ..Self::tiny_test()
        }
    }

    /// Returns a copy of this configuration with an updated `vocab_size`.
    pub fn with_vocab_size(mut self, vocab_size: usize) -> Self {
        self.vocab_size = vocab_size;
        self
    }

    /// Validates architectural invariants for Transformer construction.
    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0 {
            return Err("TransformerConfig.vocab_size must be > 0".to_string());
        }
        if self.hidden_size == 0 {
            return Err("TransformerConfig.hidden_size must be > 0".to_string());
        }
        if self.num_layers == 0 {
            return Err("TransformerConfig.num_layers must be > 0".to_string());
        }
        if self.num_heads == 0 {
            return Err("TransformerConfig.num_heads must be > 0".to_string());
        }
        if self.num_kv_heads == 0 {
            return Err("TransformerConfig.num_kv_heads must be > 0".to_string());
        }
        if self.head_dim == 0 || self.head_dim % 2 != 0 {
            return Err("TransformerConfig.head_dim must be a non-zero even integer".to_string());
        }
        if self.intermediate_size == 0 {
            return Err("TransformerConfig.intermediate_size must be > 0".to_string());
        }
        if self.max_seq_len == 0 {
            return Err("TransformerConfig.max_seq_len must be > 0".to_string());
        }
        if self.num_heads * self.head_dim != self.hidden_size {
            return Err(format!(
                "TransformerConfig invariant violated: num_heads ({}) * head_dim ({}) != hidden_size ({})",
                self.num_heads, self.head_dim, self.hidden_size
            ));
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return Err(format!(
                "TransformerConfig invariant violated: num_heads ({}) not divisible by num_kv_heads ({})",
                self.num_heads, self.num_kv_heads
            ));
        }
        Ok(())
    }
}

/// Output of a single-token forward pass with optional intermediate hidden captures.
#[derive(Debug, Clone)]
pub struct ForwardOutput {
    pub logits: Vec<f32>,
    pub captured_hidden: Vec<Vec<f32>>,
}

/// Explicit FP32 weight tensors for a single Transformer decoder layer.
#[derive(Debug, Clone)]
pub struct TransformerLayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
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

    /// Constructs a [`TransformerModel`] from explicit weights, validating config invariants
    /// and every tensor length.
    pub fn from_weights(
        config: TransformerConfig,
        embed_tokens: Vec<f32>,
        layers: Vec<TransformerLayerWeights>,
        final_norm: Vec<f32>,
        lm_head: Vec<f32>,
    ) -> Result<Self, String> {
        config.validate()?;
        let h = config.hidden_size;
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let inter = config.intermediate_size;

        check_len("embed_tokens", embed_tokens.len(), config.vocab_size * h)?;
        if layers.len() != config.num_layers {
            return Err(format!(
                "layer count mismatch: expected {}, got {}",
                config.num_layers,
                layers.len()
            ));
        }

        let mut converted_layers = Vec::with_capacity(config.num_layers);
        for (i, lw) in layers.into_iter().enumerate() {
            check_len(&format!("layers[{i}].attn_norm"), lw.attn_norm.len(), h)?;
            check_len(&format!("layers[{i}].wq"), lw.wq.len(), q_dim * h)?;
            check_len(&format!("layers[{i}].wk"), lw.wk.len(), kv_dim * h)?;
            check_len(&format!("layers[{i}].wv"), lw.wv.len(), kv_dim * h)?;
            check_len(&format!("layers[{i}].wo"), lw.wo.len(), h * q_dim)?;
            check_len(&format!("layers[{i}].ffn_norm"), lw.ffn_norm.len(), h)?;
            check_len(&format!("layers[{i}].w_gate"), lw.w_gate.len(), inter * h)?;
            check_len(&format!("layers[{i}].w_up"), lw.w_up.len(), inter * h)?;
            check_len(&format!("layers[{i}].w_down"), lw.w_down.len(), h * inter)?;
            converted_layers.push(TransformerLayer {
                attn_norm: lw.attn_norm,
                wq: lw.wq,
                wk: lw.wk,
                wv: lw.wv,
                wo: lw.wo,
                ffn_norm: lw.ffn_norm,
                w_gate: lw.w_gate,
                w_up: lw.w_up,
                w_down: lw.w_down,
            });
        }

        check_len("final_norm", final_norm.len(), h)?;
        check_len("lm_head", lm_head.len(), config.vocab_size * h)?;

        Ok(Self {
            config,
            embed_tokens,
            layers: converted_layers,
            final_norm,
            lm_head,
        })
    }

    /// Serializes all model weights to a Safetensors F32 byte buffer.
    pub fn to_safetensors_bytes(&self) -> Vec<u8> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;

        let mut named: Vec<(String, Vec<usize>, &[f32])> =
            Vec::with_capacity(3 + self.layers.len() * 9);
        named.push((
            "model.embed_tokens.weight".to_string(),
            vec![cfg.vocab_size, h],
            &self.embed_tokens,
        ));
        for (i, layer) in self.layers.iter().enumerate() {
            named.push((
                format!("model.layers.{i}.input_layernorm.weight"),
                vec![h],
                &layer.attn_norm,
            ));
            named.push((
                format!("model.layers.{i}.self_attn.q_proj.weight"),
                vec![q_dim, h],
                &layer.wq,
            ));
            named.push((
                format!("model.layers.{i}.self_attn.k_proj.weight"),
                vec![kv_dim, h],
                &layer.wk,
            ));
            named.push((
                format!("model.layers.{i}.self_attn.v_proj.weight"),
                vec![kv_dim, h],
                &layer.wv,
            ));
            named.push((
                format!("model.layers.{i}.self_attn.o_proj.weight"),
                vec![h, q_dim],
                &layer.wo,
            ));
            named.push((
                format!("model.layers.{i}.post_attention_layernorm.weight"),
                vec![h],
                &layer.ffn_norm,
            ));
            named.push((
                format!("model.layers.{i}.mlp.gate_proj.weight"),
                vec![inter, h],
                &layer.w_gate,
            ));
            named.push((
                format!("model.layers.{i}.mlp.up_proj.weight"),
                vec![inter, h],
                &layer.w_up,
            ));
            named.push((
                format!("model.layers.{i}.mlp.down_proj.weight"),
                vec![h, inter],
                &layer.w_down,
            ));
        }
        named.push(("model.norm.weight".to_string(), vec![h], &self.final_norm));
        named.push((
            "lm_head.weight".to_string(),
            vec![cfg.vocab_size, h],
            &self.lm_head,
        ));

        let refs: Vec<(&str, &[usize], &[f32])> = named
            .iter()
            .map(|(name, shape, data)| (name.as_str(), shape.as_slice(), *data))
            .collect();
        serialize_f32_safetensors(&refs).expect("valid internal TransformerModel weights")
    }

    /// Deserializes a [`TransformerModel`] from F32/F16 Safetensors bytes, validating
    /// `config` invariants, tensor names, and tensor shapes.
    pub fn from_safetensors_bytes(config: TransformerConfig, bytes: &[u8]) -> Result<Self, String> {
        config.validate()?;
        let tensors = deserialize_safetensors(bytes)?;

        let h = config.hidden_size;
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let inter = config.intermediate_size;

        let embed_tokens = take_tensor(
            &tensors,
            "model.embed_tokens.weight",
            &[config.vocab_size, h],
        )?;
        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            layers.push(TransformerLayerWeights {
                attn_norm: take_tensor(
                    &tensors,
                    &format!("model.layers.{i}.input_layernorm.weight"),
                    &[h],
                )?,
                wq: take_tensor(
                    &tensors,
                    &format!("model.layers.{i}.self_attn.q_proj.weight"),
                    &[q_dim, h],
                )?,
                wk: take_tensor(
                    &tensors,
                    &format!("model.layers.{i}.self_attn.k_proj.weight"),
                    &[kv_dim, h],
                )?,
                wv: take_tensor(
                    &tensors,
                    &format!("model.layers.{i}.self_attn.v_proj.weight"),
                    &[kv_dim, h],
                )?,
                wo: take_tensor(
                    &tensors,
                    &format!("model.layers.{i}.self_attn.o_proj.weight"),
                    &[h, q_dim],
                )?,
                ffn_norm: take_tensor(
                    &tensors,
                    &format!("model.layers.{i}.post_attention_layernorm.weight"),
                    &[h],
                )?,
                w_gate: take_tensor(
                    &tensors,
                    &format!("model.layers.{i}.mlp.gate_proj.weight"),
                    &[inter, h],
                )?,
                w_up: take_tensor(
                    &tensors,
                    &format!("model.layers.{i}.mlp.up_proj.weight"),
                    &[inter, h],
                )?,
                w_down: take_tensor(
                    &tensors,
                    &format!("model.layers.{i}.mlp.down_proj.weight"),
                    &[h, inter],
                )?,
            });
        }
        let final_norm = take_tensor(&tensors, "model.norm.weight", &[h])?;
        let lm_head = take_tensor(&tensors, "lm_head.weight", &[config.vocab_size, h])?;

        Self::from_weights(config, embed_tokens, layers, final_norm, lm_head)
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

fn check_len(name: &str, actual: usize, expected: usize) -> Result<(), String> {
    if actual != expected {
        Err(format!(
            "tensor '{name}' length mismatch: expected {expected}, got {actual}"
        ))
    } else {
        Ok(())
    }
}

fn take_tensor(
    tensors: &std::collections::BTreeMap<String, TensorView<'_>>,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::DenseKvCache;
    use crate::safetensors::{f32_slice_to_f16_le_bytes, serialize_safetensors, DType};

    #[test]
    fn transformer_model_safetensors_f32_roundtrip_is_bit_exact() {
        let cfg = TransformerConfig::tiny_test();
        let model = TransformerModel::new_deterministic(cfg.clone(), 42);
        let bytes = model.to_safetensors_bytes();
        let reloaded = TransformerModel::from_safetensors_bytes(cfg.clone(), &bytes).unwrap();

        let mut kv1 = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
        let mut kv2 = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
        for (pos, &tok) in [1u32, 5, 12, 3].iter().enumerate() {
            let l1 = model.forward_token(tok, pos, &mut kv1);
            let l2 = reloaded.forward_token(tok, pos, &mut kv2);
            let bits1: Vec<u32> = l1.iter().map(|v| v.to_bits()).collect();
            let bits2: Vec<u32> = l2.iter().map(|v| v.to_bits()).collect();
            assert_eq!(bits1, bits2, "bit-exact logit mismatch at pos {pos}");
        }
    }

    #[test]
    fn transformer_model_safetensors_f16_loads_within_tolerance_and_rejects_bad_inputs() {
        let cfg = TransformerConfig::tiny_test();
        let model = TransformerModel::new_deterministic(cfg.clone(), 99);
        let f32_bytes = model.to_safetensors_bytes();
        let parsed = deserialize_safetensors(&f32_bytes).unwrap();

        let mut f16_owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for (name, view) in &parsed {
            let vals = view.to_f32_vec().unwrap();
            f16_owned.push((name.clone(), view.shape.clone(), f32_slice_to_f16_le_bytes(&vals)));
        }
        let f16_bytes = serialize_safetensors(f16_owned.iter().map(|(n, s, d)| {
            (
                n.as_str(),
                TensorView {
                    dtype: DType::F16,
                    shape: s.clone(),
                    data: d.as_slice(),
                },
            )
        }))
        .unwrap();

        let f16_model = TransformerModel::from_safetensors_bytes(cfg.clone(), &f16_bytes).unwrap();
        let mut kv_f32 = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
        let mut kv_f16 = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
        let l32 = model.forward_token(7, 0, &mut kv_f32);
        let l16 = f16_model.forward_token(7, 0, &mut kv_f16);
        let max_diff = l32
            .iter()
            .zip(l16.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 5e-2, "F16 logit drift too large: {max_diff}");

        // Reject wrong config shape
        let mut bad_cfg = cfg.clone();
        bad_cfg.vocab_size += 1;
        assert!(TransformerModel::from_safetensors_bytes(bad_cfg, &f32_bytes).is_err());

        // Reject invalid config invariants
        let mut bad_inv = cfg;
        bad_inv.head_dim = 15;
        assert!(TransformerModel::from_safetensors_bytes(bad_inv, &f32_bytes).is_err());
    }
}
