use std::sync::Arc;

use super::config::TransformerConfig;
use crate::rng::Rng;
use crate::safetensors::serialize_f32_safetensors;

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
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

#[derive(Debug, Clone)]
pub(super) struct TransformerLayer {
    pub(super) attn_norm: Vec<f32>,
    pub(super) wq: Vec<f32>, // [num_heads * head_dim, hidden_size]
    pub(super) wk: Vec<f32>, // [num_kv_heads * head_dim, hidden_size]
    pub(super) wv: Vec<f32>, // [num_kv_heads * head_dim, hidden_size]
    pub(super) wo: Vec<f32>, // [hidden_size, num_heads * head_dim]
    pub(super) q_norm: Option<Vec<f32>>, // [head_dim] (Qwen3 per-head Q RMSNorm)
    pub(super) k_norm: Option<Vec<f32>>, // [head_dim] (Qwen3 per-head K RMSNorm)
    pub(super) ffn_norm: Vec<f32>,
    pub(super) w_gate: Vec<f32>, // [intermediate_size, hidden_size]
    pub(super) w_up: Vec<f32>,   // [intermediate_size, hidden_size]
    pub(super) w_down: Vec<f32>, // [hidden_size, intermediate_size]
}

/// Pure-Rust decoder-only Transformer model.
#[derive(Debug, Clone)]
pub struct TransformerModel {
    pub(super) config: TransformerConfig,
    pub(super) embed_tokens: Arc<[f32]>, // [vocab_size, hidden_size]
    pub(super) layers: Vec<TransformerLayer>,
    pub(super) final_norm: Vec<f32>, // [hidden_size]
    pub(super) lm_head: Arc<[f32]>,  // [vocab_size, hidden_size]
}

impl TransformerModel {
    /// Builds a deterministic Transformer model with Xavier/normal-scaled weights.
    pub fn new_deterministic(config: TransformerConfig, seed: u64) -> Self {
        assert!(config.validate().is_ok(), "invalid TransformerConfig");

        let mut rng = Rng::new(seed);
        let h = config.hidden_size;
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let inter = config.intermediate_size;

        let embed_tokens: Arc<[f32]> = Arc::from(sample_matrix(&mut rng, config.vocab_size * h, h));
        let mut layers = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            layers.push(TransformerLayer {
                attn_norm: vec![1.0; h],
                wq: sample_matrix(&mut rng, q_dim * h, h),
                wk: sample_matrix(&mut rng, kv_dim * h, h),
                wv: sample_matrix(&mut rng, kv_dim * h, h),
                wo: sample_matrix(&mut rng, h * q_dim, q_dim),
                q_norm: None,
                k_norm: None,
                ffn_norm: vec![1.0; h],
                w_gate: sample_matrix(&mut rng, inter * h, h),
                w_up: sample_matrix(&mut rng, inter * h, h),
                w_down: sample_matrix(&mut rng, h * inter, inter),
            });
        }
        let final_norm = vec![1.0; h];
        let lm_head: Arc<[f32]> = Arc::from(sample_matrix(&mut rng, config.vocab_size * h, h));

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
        embed_tokens: impl Into<Arc<[f32]>>,
        layers: Vec<TransformerLayerWeights>,
        final_norm: Vec<f32>,
        lm_head: impl Into<Arc<[f32]>>,
    ) -> Result<Self, String> {
        let embed_tokens: Arc<[f32]> = embed_tokens.into();
        let lm_head: Arc<[f32]> = lm_head.into();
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
            if let Some(ref qn) = lw.q_norm {
                check_len(&format!("layers[{i}].q_norm"), qn.len(), config.head_dim)?;
            }
            if let Some(ref kn) = lw.k_norm {
                check_len(&format!("layers[{i}].k_norm"), kn.len(), config.head_dim)?;
            }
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
                q_norm: lw.q_norm,
                k_norm: lw.k_norm,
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
            if let Some(ref qn) = layer.q_norm {
                named.push((
                    format!("model.layers.{i}.self_attn.q_norm.weight"),
                    vec![cfg.head_dim],
                    qn,
                ));
            }
            if let Some(ref kn) = layer.k_norm {
                named.push((
                    format!("model.layers.{i}.self_attn.k_norm.weight"),
                    vec![cfg.head_dim],
                    kn,
                ));
            }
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

    /// Returns the model configuration.
    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    /// Returns a slice of the embedding table `[vocab_size, hidden_size]`.
    pub fn embed_tokens(&self) -> &[f32] {
        &self.embed_tokens
    }

    /// Returns a shared [`Arc<[f32]>`] handle to the embedding table so tied EAGLE-3 draft models
    /// do not duplicate multi-gigabyte embeddings in host memory.
    pub fn embed_tokens_arc(&self) -> Arc<[f32]> {
        Arc::clone(&self.embed_tokens)
    }

    /// Returns a slice of the LM head matrix `[vocab_size, hidden_size]`.
    pub fn lm_head(&self) -> &[f32] {
        &self.lm_head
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

fn sample_matrix(rng: &mut Rng, len: usize, fan_in: usize) -> Vec<f32> {
    let std = 1.0 / (fan_in as f32).sqrt();
    let mut w = Vec::with_capacity(len);
    for _ in 0..len {
        w.push(rng.next_normal_f32() * std);
    }
    w
}
