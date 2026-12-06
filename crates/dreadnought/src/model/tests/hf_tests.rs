use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::*;
use crate::kv::DenseKvCache;
use crate::safetensors::{
    deserialize_safetensors, f32_slice_to_bf16_le_bytes, serialize_safetensors, DType, TensorView,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

#[test]
fn qwen3_4b_preset_and_sharded_bf16_qknorm_tied_embeddings_work() {
    let qwen_cfg = TransformerConfig::qwen3_4b_instruct_2507();
    assert!(qwen_cfg.validate().is_ok());
    assert_eq!(qwen_cfg.num_heads * qwen_cfg.head_dim, 4096);
    assert_ne!(qwen_cfg.num_heads * qwen_cfg.head_dim, qwen_cfg.hidden_size);

    // Miniature Qwen3-style config: q_dim (4 * 16 = 64) != hidden_size (32),
    // BF16 tensors, per-head q_norm/k_norm, tied lm_head omitted, split across 2 shards.
    let cfg = TransformerConfig {
        vocab_size: 48,
        hidden_size: 32,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 16,
        intermediate_size: 64,
        max_seq_len: 32,
        rope_theta: 5_000_000.0,
        rms_norm_eps: 1e-6,
        rope_neox: true,
    };
    assert!(cfg.validate().is_ok());

    let base = TransformerModel::new_deterministic(cfg.clone(), 123);
    let f32_bytes = base.to_safetensors_bytes();
    let parsed = deserialize_safetensors(&f32_bytes).unwrap();

    let mut shard0_data: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut shard1_data: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();

    for (idx, (name, view)) in parsed.iter().enumerate() {
        if name == "lm_head.weight" {
            continue; // omit to verify tie_word_embeddings fallback to embed_tokens
        }
        let vals = view.to_f32_vec().unwrap();
        let entry = (
            name.clone(),
            view.shape.clone(),
            f32_slice_to_bf16_le_bytes(&vals),
        );
        if idx % 2 == 0 {
            shard0_data.push(entry);
        } else {
            shard1_data.push(entry);
        }
    }

    // Add Qwen3 per-head q_norm / k_norm weights
    let norm_ones = f32_slice_to_bf16_le_bytes(&vec![1.0f32; cfg.head_dim]);
    for layer_idx in 0..cfg.num_layers {
        shard0_data.push((
            format!("model.layers.{layer_idx}.self_attn.q_norm.weight"),
            vec![cfg.head_dim],
            norm_ones.clone(),
        ));
        shard1_data.push((
            format!("model.layers.{layer_idx}.self_attn.k_norm.weight"),
            vec![cfg.head_dim],
            norm_ones.clone(),
        ));
    }

    let shard0 = serialize_safetensors(shard0_data.iter().map(|(n, s, d)| {
        (
            n.as_str(),
            TensorView {
                dtype: DType::BF16,
                shape: s.clone(),
                data: d.as_slice(),
            },
        )
    }))
    .unwrap();
    let shard1 = serialize_safetensors(shard1_data.iter().map(|(n, s, d)| {
        (
            n.as_str(),
            TensorView {
                dtype: DType::BF16,
                shape: s.clone(),
                data: d.as_slice(),
            },
        )
    }))
    .unwrap();

    let qwen_mini =
        TransformerModel::from_safetensors_shards(cfg.clone(), &[&shard0, &shard1]).unwrap();
    assert_eq!(qwen_mini.lm_head(), qwen_mini.embed_tokens());

    let mut kv = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let logits = qwen_mini.forward_token(3, 0, &mut kv);
    assert_eq!(logits.len(), cfg.vocab_size);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn hf_config_json_and_from_hf_dir_sharded_load_work() {
    let qwen3_config_json = r#"{
        "architectures": ["Qwen3ForCausalLM"],
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "head_dim": 128,
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "max_position_embeddings": 262144,
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_theta": 5000000,
        "tie_word_embeddings": true,
        "vocab_size": 151936
    }"#;
    let parsed_meta = TransformerConfig::from_hf_config_json_with_meta(qwen3_config_json).unwrap();
    assert_eq!(parsed_meta.config.vocab_size, 151_936);
    assert_eq!(parsed_meta.config.hidden_size, 2560);
    assert_eq!(parsed_meta.config.num_layers, 36);
    assert_eq!(parsed_meta.config.num_heads, 32);
    assert_eq!(parsed_meta.config.num_kv_heads, 8);
    assert_eq!(parsed_meta.config.head_dim, 128);
    assert!(parsed_meta.config.rope_neox);
    assert_eq!(parsed_meta.bos_token_id, Some(151_643));
    assert_eq!(parsed_meta.eos_token_id, Some(151_645));
    assert!(parsed_meta.tie_word_embeddings);

    // Build a miniature HF directory with config.json + model.safetensors.index.json + 2 BF16 shards
    let mini_json = r#"{
        "vocab_size": 48,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 64,
        "max_position_embeddings": 32,
        "rope_theta": 5000000,
        "rms_norm_eps": 1e-6,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": true
    }"#;
    let cfg = TransformerConfig::from_hf_config_json(mini_json).unwrap();
    let base = TransformerModel::new_deterministic(cfg.clone(), 321);
    let base_bytes = base.to_safetensors_bytes();
    let parsed = deserialize_safetensors(&base_bytes).unwrap();

    let mut shard0_data = Vec::new();
    let mut shard1_data = Vec::new();
    let mut weight_map_entries = Vec::new();
    for (idx, (name, view)) in parsed.iter().enumerate() {
        if name == "lm_head.weight" {
            continue;
        }
        let entry = (
            name.clone(),
            view.shape.clone(),
            f32_slice_to_bf16_le_bytes(&view.to_f32_vec().unwrap()),
        );
        let shard_file = if idx % 2 == 0 {
            shard0_data.push(entry);
            "model-00001-of-00002.safetensors"
        } else {
            shard1_data.push(entry);
            "model-00002-of-00002.safetensors"
        };
        weight_map_entries.push(format!("\"{name}\":\"{shard_file}\""));
    }

    let shard0 = serialize_safetensors(shard0_data.iter().map(|(n, s, d)| {
        (
            n.as_str(),
            TensorView {
                dtype: DType::BF16,
                shape: s.clone(),
                data: d.as_slice(),
            },
        )
    }))
    .unwrap();
    let shard1 = serialize_safetensors(shard1_data.iter().map(|(n, s, d)| {
        (
            n.as_str(),
            TensorView {
                dtype: DType::BF16,
                shape: s.clone(),
                data: d.as_slice(),
            },
        )
    }))
    .unwrap();

    let dir = std::env::temp_dir().join(format!("dreadnought_hf_dir_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), mini_json).unwrap();
    fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"weight_map\":{{{}}}}}", weight_map_entries.join(",")),
    )
    .unwrap();
    fs::write(dir.join("model-00001-of-00002.safetensors"), &shard0).unwrap();
    fs::write(dir.join("model-00002-of-00002.safetensors"), &shard1).unwrap();

    let (loaded, loaded_meta) = TransformerModel::from_hf_dir(&dir).unwrap();
    assert_eq!(loaded_meta.eos_token_id, Some(2));
    assert_eq!(loaded.lm_head(), loaded.embed_tokens());
    let mut kv = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let logits = loaded.forward_token(5, 0, &mut kv);
    assert!(logits.iter().all(|v| v.is_finite()));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn config_validation_and_hf_dir_tie_word_embeddings_enforcement() {
    let mut bad_theta = TransformerConfig::tiny_test();
    bad_theta.rope_theta = 0.0;
    assert!(bad_theta.validate().is_err());
    bad_theta.rope_theta = -10.0;
    assert!(bad_theta.validate().is_err());
    bad_theta.rope_theta = f32::NAN;
    assert!(bad_theta.validate().is_err());

    let mut bad_eps = TransformerConfig::tiny_test();
    bad_eps.rms_norm_eps = 0.0;
    assert!(bad_eps.validate().is_err());
    bad_eps.rms_norm_eps = -1e-5;
    assert!(bad_eps.validate().is_err());
    bad_eps.rms_norm_eps = f32::INFINITY;
    assert!(bad_eps.validate().is_err());

    let non_divisible_json = r#"{
        "vocab_size": 32,
        "hidden_size": 30,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "intermediate_size": 64
    }"#;
    assert!(TransformerConfig::from_hf_config_json(non_divisible_json).is_err());

    let malformed_head_dim_json = r#"{
        "vocab_size": 32,
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "head_dim": "bad",
        "intermediate_size": 64
    }"#;
    assert!(TransformerConfig::from_hf_config_json(malformed_head_dim_json).is_err());

    let null_head_dim_json = r#"{
        "vocab_size": 32,
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "head_dim": null,
        "intermediate_size": 64
    }"#;
    let parsed_null = TransformerConfig::from_hf_config_json(null_head_dim_json).unwrap();
    assert_eq!(parsed_null.head_dim, 8);

    // Build a single-file HF dir with tie_word_embeddings=false and omitted lm_head.weight
    let untied_json = r#"{
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 32,
        "max_position_embeddings": 16,
        "tie_word_embeddings": false
    }"#;
    let cfg = TransformerConfig::from_hf_config_json(untied_json).unwrap();
    let base = TransformerModel::new_deterministic(cfg, 7);
    let base_bytes = base.to_safetensors_bytes();
    let parsed = deserialize_safetensors(&base_bytes).unwrap();
    let without_lm_head: Vec<(String, Vec<usize>, Vec<u8>)> = parsed
        .iter()
        .filter(|(n, _)| n.as_str() != "lm_head.weight")
        .map(|(n, v)| (n.clone(), v.shape.clone(), v.data.to_vec()))
        .collect();
    let bytes = serialize_safetensors(without_lm_head.iter().map(|(n, s, d)| {
        (
            n.as_str(),
            TensorView {
                dtype: DType::F32,
                shape: s.clone(),
                data: d.as_slice(),
            },
        )
    }))
    .unwrap();

    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "dreadnought_untied_hf_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), untied_json).unwrap();
    fs::write(dir.join("model.safetensors"), &bytes).unwrap();

    let err = TransformerModel::from_hf_dir(&dir).unwrap_err();
    assert!(
        err.contains("lm_head.weight"),
        "expected missing lm_head.weight error, got: {err}"
    );

    // Also reject missing lm_head.weight when loaded via sharded index with tie_word_embeddings=false
    fs::remove_file(dir.join("model.safetensors")).unwrap();
    fs::write(dir.join("model-00001-of-00001.safetensors"), &bytes).unwrap();
    let weight_map_entries: Vec<String> = without_lm_head
        .iter()
        .map(|(n, _, _)| format!("\"{n}\":\"model-00001-of-00001.safetensors\""))
        .collect();
    fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"weight_map\":{{{}}}}}", weight_map_entries.join(",")),
    )
    .unwrap();
    let sharded_err = TransformerModel::from_hf_dir(&dir).unwrap_err();
    assert!(
        sharded_err.contains("lm_head.weight"),
        "expected missing lm_head.weight error for sharded HF dir, got: {sharded_err}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn config_validate_rejects_dimension_multiplication_overflow() {
    let mut cfg = TransformerConfig::tiny_test();
    cfg.vocab_size = 1usize << (usize::BITS - 1);
    cfg.hidden_size = 2;
    assert!(cfg.validate().is_err());

    let mut cfg2 = TransformerConfig::tiny_test();
    cfg2.num_heads = 1usize << (usize::BITS / 2);
    cfg2.head_dim = 1usize << (usize::BITS / 2);
    assert!(cfg2.validate().is_err());
}
