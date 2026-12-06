use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use super::config::{HfModelMetadata, TransformerConfig};
use super::weights::{TransformerLayerWeights, TransformerModel};
use crate::safetensors::{deserialize_safetensors, parse_json, JsonValue};

impl TransformerModel {
    /// Deserializes a [`TransformerModel`] from a single F32/F16/BF16 Safetensors payload.
    pub fn from_safetensors_bytes(config: TransformerConfig, bytes: &[u8]) -> Result<Self, String> {
        Self::from_safetensors_shards(config, &[bytes])
    }

    /// Deserializes a [`TransformerModel`] from one or more sharded F32/F16/BF16 Safetensors
    /// payloads, supporting Qwen3 `q_norm`/`k_norm` weights and tied `lm_head` embeddings.
    pub fn from_safetensors_shards(
        config: TransformerConfig,
        shards: &[&[u8]],
    ) -> Result<Self, String> {
        if shards.is_empty() {
            return Err("from_safetensors_shards requires at least one shard".to_string());
        }
        config.validate()?;

        let mut decoded: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        for (shard_idx, shard) in shards.iter().enumerate() {
            decode_shard_into_map(shard, &format!("shard {shard_idx}"), &mut decoded)?;
        }
        Self::from_decoded_tensors(config, &mut decoded, true)
    }

    fn from_decoded_tensors(
        config: TransformerConfig,
        tensors: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
        allow_tied_lm_head: bool,
    ) -> Result<Self, String> {
        config.validate()?;
        let h = config.hidden_size;
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let inter = config.intermediate_size;

        let embed_tokens: Arc<[f32]> = Arc::from(take_decoded_tensor(
            tensors,
            "model.embed_tokens.weight",
            &[config.vocab_size, h],
        )?);
        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            layers.push(TransformerLayerWeights {
                attn_norm: take_decoded_tensor(
                    tensors,
                    &format!("model.layers.{i}.input_layernorm.weight"),
                    &[h],
                )?,
                wq: take_decoded_tensor(
                    tensors,
                    &format!("model.layers.{i}.self_attn.q_proj.weight"),
                    &[q_dim, h],
                )?,
                wk: take_decoded_tensor(
                    tensors,
                    &format!("model.layers.{i}.self_attn.k_proj.weight"),
                    &[kv_dim, h],
                )?,
                wv: take_decoded_tensor(
                    tensors,
                    &format!("model.layers.{i}.self_attn.v_proj.weight"),
                    &[kv_dim, h],
                )?,
                wo: take_decoded_tensor(
                    tensors,
                    &format!("model.layers.{i}.self_attn.o_proj.weight"),
                    &[h, q_dim],
                )?,
                q_norm: take_optional_decoded_tensor(
                    tensors,
                    &format!("model.layers.{i}.self_attn.q_norm.weight"),
                    &[config.head_dim],
                )?,
                k_norm: take_optional_decoded_tensor(
                    tensors,
                    &format!("model.layers.{i}.self_attn.k_norm.weight"),
                    &[config.head_dim],
                )?,
                ffn_norm: take_decoded_tensor(
                    tensors,
                    &format!("model.layers.{i}.post_attention_layernorm.weight"),
                    &[h],
                )?,
                w_gate: take_decoded_tensor(
                    tensors,
                    &format!("model.layers.{i}.mlp.gate_proj.weight"),
                    &[inter, h],
                )?,
                w_up: take_decoded_tensor(
                    tensors,
                    &format!("model.layers.{i}.mlp.up_proj.weight"),
                    &[inter, h],
                )?,
                w_down: take_decoded_tensor(
                    tensors,
                    &format!("model.layers.{i}.mlp.down_proj.weight"),
                    &[h, inter],
                )?,
            });
        }
        let final_norm = take_decoded_tensor(tensors, "model.norm.weight", &[h])?;
        let lm_head: Arc<[f32]> = match tensors.contains_key("lm_head.weight") {
            true => Arc::from(take_decoded_tensor(
                tensors,
                "lm_head.weight",
                &[config.vocab_size, h],
            )?),
            false if allow_tied_lm_head => Arc::clone(&embed_tokens),
            false => {
                return Err(
                    "missing required tensor 'lm_head.weight' (tie_word_embeddings is false)"
                        .to_string(),
                )
            }
        };

        Self::from_weights(config, embed_tokens, layers, final_norm, lm_head)
    }

    /// Loads a [`TransformerModel`] and [`HfModelMetadata`] from a local Hugging Face directory
    /// containing `config.json` plus either `model.safetensors.index.json` + shards (streamed one
    /// shard at a time to bound peak host RAM) or a single `model.safetensors` file.
    pub fn from_hf_dir(dir: &Path) -> Result<(Self, HfModelMetadata), String> {
        let cfg_path = dir.join("config.json");
        let cfg_text = fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let meta = TransformerConfig::from_hf_config_json_with_meta(&cfg_text)?;

        let index_path = dir.join("model.safetensors.index.json");
        let single_path = dir.join("model.safetensors");
        let model = if index_path.exists() {
            let idx_text = fs::read_to_string(&index_path)
                .map_err(|e| format!("failed to read {}: {e}", index_path.display()))?;
            let idx_json = parse_json(&idx_text)?;
            let weight_map = idx_json
                .get("weight_map")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    format!(
                        "{} missing 'weight_map' object",
                        index_path.display()
                    )
                })?;

            let mut shard_names = BTreeSet::new();
            for (_, val) in weight_map {
                let fname = val.as_str().ok_or_else(|| {
                    format!("non-string shard filename in {}", index_path.display())
                })?;
                if fname.is_empty()
                    || fname.contains('/')
                    || fname.contains('\\')
                    || fname.contains("..")
                {
                    return Err(format!(
                        "unsafe shard filename '{fname}' in {}",
                        index_path.display()
                    ));
                }
                shard_names.insert(fname.to_string());
            }
            if shard_names.is_empty() {
                return Err(format!("empty 'weight_map' in {}", index_path.display()));
            }

            let mut decoded: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
            for fname in &shard_names {
                let path = dir.join(fname);
                let bytes = fs::read(&path)
                    .map_err(|e| format!("failed to read shard {}: {e}", path.display()))?;
                decode_shard_into_map(&bytes, fname, &mut decoded)?;
                // `bytes` drops here so multiple raw shards are never held simultaneously.
            }
            Self::from_decoded_tensors(meta.config.clone(), &mut decoded, meta.tie_word_embeddings)?
        } else if single_path.exists() {
            let bytes = fs::read(&single_path)
                .map_err(|e| format!("failed to read {}: {e}", single_path.display()))?;
            let mut decoded: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
            decode_shard_into_map(&bytes, "model.safetensors", &mut decoded)?;
            Self::from_decoded_tensors(meta.config.clone(), &mut decoded, meta.tie_word_embeddings)?
        } else {
            return Err(format!(
                "no model.safetensors or model.safetensors.index.json found in {}",
                dir.display()
            ));
        };

        Ok((model, meta))
    }
}

fn decode_shard_into_map(
    shard: &[u8],
    shard_label: &str,
    out: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
) -> Result<(), String> {
    let parsed = deserialize_safetensors(shard)?;
    for (name, view) in parsed {
        if out.contains_key(&name) {
            return Err(format!(
                "duplicate tensor '{name}' across safetensors {shard_label}"
            ));
        }
        let vals = view.to_f32_vec()?;
        out.insert(name, (view.shape, vals));
    }
    Ok(())
}

fn take_decoded_tensor(
    tensors: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, String> {
    let (shape, vals) = tensors
        .remove(name)
        .ok_or_else(|| format!("missing required tensor '{name}'"))?;
    if shape.as_slice() != expected_shape {
        return Err(format!(
            "tensor '{name}' shape mismatch: expected {expected_shape:?}, got {shape:?}"
        ));
    }
    Ok(vals)
}

fn take_optional_decoded_tensor(
    tensors: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Option<Vec<f32>>, String> {
    let Some((shape, vals)) = tensors.remove(name) else {
        return Ok(None);
    };
    if shape.as_slice() != expected_shape {
        return Err(format!(
            "tensor '{name}' shape mismatch: expected {expected_shape:?}, got {shape:?}"
        ));
    }
    Ok(Some(vals))
}
