use std::fs;
use std::path::PathBuf;

use clara_soul::adapter::{
    CancellationToken, DreadnoughtInferenceBackend, InferenceBackend, InferencePriority,
    InferenceRequest, SoulEventKind,
};
use clara_soul::diagnostics::{run_diagnostics_with_llm, CheckStatus};
use clara_soul::memory::ContextMessage;
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::safetensors::{
    deserialize_safetensors, f32_slice_to_bf16_le_bytes, serialize_safetensors, DType, TensorView,
};
use dreadnought_rotorquant::Mode as RotorQuantMode;

use crate::temp_dir;

#[test]
fn dreadnought_loads_hf_qwen3_sharded_and_eagle3_draft_dirs_end_to_end() {
    let dir = temp_dir("hf_qwen3_eagle3_e2e");
    let llm_dir = dir.join("llm");
    let draft_dir = dir.join("draft");
    fs::create_dir_all(&llm_dir).unwrap();
    fs::create_dir_all(&draft_dir).unwrap();

    // 1. Miniature Qwen3-style target model (vocab=260, q_dim=32 != hidden=16, 2 layers, NeoX RoPE, QK-norm, tied lm_head, 2 BF16 shards)
    let vocab = 260usize;
    let h = 16usize;
    let layers = 2usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 8usize;
    let inter = 32usize;
    let draft_vocab = 64usize;

    let llm_cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": {vocab},
            "hidden_size": {h},
            "num_hidden_layers": {layers},
            "num_attention_heads": {num_heads},
            "num_key_value_heads": {num_kv_heads},
            "head_dim": {head_dim},
            "intermediate_size": {inter},
            "max_position_embeddings": 128,
            "rope_theta": 5000000,
            "rms_norm_eps": 1e-6,
            "bos_token_id": 256,
            "eos_token_id": 258,
            "tie_word_embeddings": true
        }}"#
    );
    fs::write(llm_dir.join("config.json"), &llm_cfg_json).unwrap();

    let cfg = TransformerConfig::from_hf_config_json(&llm_cfg_json).unwrap();
    let base_model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let base_bytes = base_model.to_safetensors_bytes();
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
        let shard_name = if idx % 2 == 0 {
            shard0_data.push(entry);
            "model-00001-of-00002.safetensors"
        } else {
            shard1_data.push(entry);
            "model-00002-of-00002.safetensors"
        };
        weight_map_entries.push(format!("\"{name}\":\"{shard_name}\""));
    }
    let norm_ones = f32_slice_to_bf16_le_bytes(&vec![1.0f32; head_dim]);
    for l in 0..layers {
        let qk = format!("model.layers.{l}.self_attn.q_norm.weight");
        let kk = format!("model.layers.{l}.self_attn.k_norm.weight");
        shard0_data.push((qk.clone(), vec![head_dim], norm_ones.clone()));
        weight_map_entries.push(format!("\"{qk}\":\"model-00001-of-00002.safetensors\""));
        shard1_data.push((kk.clone(), vec![head_dim], norm_ones.clone()));
        weight_map_entries.push(format!("\"{kk}\":\"model-00002-of-00002.safetensors\""));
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
    fs::write(
        llm_dir.join("model.safetensors.index.json"),
        format!("{{\"weight_map\":{{{}}}}}", weight_map_entries.join(",")),
    )
    .unwrap();
    fs::write(llm_dir.join("model-00001-of-00002.safetensors"), &shard0).unwrap();
    fs::write(llm_dir.join("model-00002-of-00002.safetensors"), &shard1).unwrap();

    // 2. GPT-2 ByteLevel tokenizer.json with ChatML special tokens
    let mut direct = [false; 256];
    for b in b'!'..=b'~' {
        direct[b as usize] = true;
    }
    for b in 161u8..=172u8 {
        direct[b as usize] = true;
    }
    for b in 174u8..=255u8 {
        direct[b as usize] = true;
    }
    let mut vocab_pairs = Vec::new();
    let mut next_cp = 256u32;
    for b in 0u16..=255 {
        let ch = if direct[b as usize] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(next_cp).unwrap();
            next_cp += 1;
            c
        };
        let escaped = match ch {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            c if (c as u32) < 0x20 || (c as u32) > 0x7E => format!("\\u{:04x}", c as u32),
            c => c.to_string(),
        };
        vocab_pairs.push(format!("\"{escaped}\":{b}"));
    }
    let tok_json = format!(
        r#"{{
            "version": "1.0",
            "added_tokens": [
                {{"id": 256, "content": "<|endoftext|>", "special": true}},
                {{"id": 257, "content": "<|im_start|>", "special": true}},
                {{"id": 258, "content": "<|im_end|>", "special": true}},
                {{"id": 259, "content": "hi", "special": false}}
            ],
            "model": {{
                "type": "BPE",
                "vocab": {{{}}},
                "merges": []
            }}
        }}"#,
        vocab_pairs.join(",")
    );
    fs::write(llm_dir.join("tokenizer.json"), tok_json).unwrap();

    // 3. Matching HF EAGLE-3 draft dir
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let fusion = 3usize;
    let bf16_val = |v: f32, len: usize| -> Vec<u8> { f32_slice_to_bf16_le_bytes(&vec![v; len]) };
    let d2t_bytes: Vec<u8> = (0..draft_vocab as i64)
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let t2d_bytes = vec![1u8; vocab];
    let draft_cfg_json = format!(
        r#"{{
            "architectures": ["LlamaForCausalLMEagle3"],
            "vocab_size": {vocab},
            "draft_vocab_size": {draft_vocab},
            "hidden_size": {h},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {num_heads},
            "num_key_value_heads": {num_kv_heads},
            "head_dim": {head_dim},
            "rope_theta": 1000000,
            "rms_norm_eps": 1e-6
        }}"#
    );
    fs::write(draft_dir.join("config.json"), draft_cfg_json).unwrap();
    let draft_buf = serialize_safetensors([
        ("fc.weight", TensorView { dtype: DType::BF16, shape: vec![h, fusion * h], data: &bf16_val(0.05, h * fusion * h) }),
        ("midlayer.input_layernorm.weight", TensorView { dtype: DType::BF16, shape: vec![h], data: &bf16_val(1.0, h) }),
        ("midlayer.hidden_norm.weight", TensorView { dtype: DType::BF16, shape: vec![h], data: &bf16_val(1.0, h) }),
        ("midlayer.self_attn.q_proj.weight", TensorView { dtype: DType::BF16, shape: vec![q_dim, 2 * h], data: &bf16_val(0.05, q_dim * 2 * h) }),
        ("midlayer.self_attn.k_proj.weight", TensorView { dtype: DType::BF16, shape: vec![kv_dim, 2 * h], data: &bf16_val(0.05, kv_dim * 2 * h) }),
        ("midlayer.self_attn.v_proj.weight", TensorView { dtype: DType::BF16, shape: vec![kv_dim, 2 * h], data: &bf16_val(0.05, kv_dim * 2 * h) }),
        ("midlayer.self_attn.o_proj.weight", TensorView { dtype: DType::BF16, shape: vec![h, q_dim], data: &bf16_val(0.05, h * q_dim) }),
        ("midlayer.post_attention_layernorm.weight", TensorView { dtype: DType::BF16, shape: vec![h], data: &bf16_val(1.0, h) }),
        ("midlayer.mlp.gate_proj.weight", TensorView { dtype: DType::BF16, shape: vec![inter, h], data: &bf16_val(0.05, inter * h) }),
        ("midlayer.mlp.up_proj.weight", TensorView { dtype: DType::BF16, shape: vec![inter, h], data: &bf16_val(0.05, inter * h) }),
        ("midlayer.mlp.down_proj.weight", TensorView { dtype: DType::BF16, shape: vec![h, inter], data: &bf16_val(0.05, h * inter) }),
        ("norm.weight", TensorView { dtype: DType::BF16, shape: vec![h], data: &bf16_val(1.0, h) }),
        ("lm_head.weight", TensorView { dtype: DType::BF16, shape: vec![draft_vocab, h], data: &bf16_val(0.05, draft_vocab * h) }),
        ("d2t", TensorView { dtype: DType::I64, shape: vec![draft_vocab], data: &d2t_bytes }),
        ("t2d", TensorView { dtype: DType::Bool, shape: vec![vocab], data: &t2d_bytes }),
    ])
    .unwrap();
    fs::write(draft_dir.join("model.safetensors"), &draft_buf).unwrap();

    // 4. Verify diagnostics validates both local HF dirs without loading weights into RAM
    let diag = run_diagnostics_with_llm(PathBuf::from("config").as_path(), None, Some(&llm_dir), Some(&draft_dir));
    assert!(!diag.has_failures());
    let model_chk = diag
        .checks
        .iter()
        .find(|c| c.name == "default_inference_models")
        .unwrap();
    assert_eq!(model_chk.status, CheckStatus::Pass);
    assert!(model_chk.detail.contains("local_llm=ready(L=2,H=16)"));
    assert!(model_chk.detail.contains("local_draft=ready(H=16,dV=64)"));

    // 5. Load end-to-end via DreadnoughtInferenceBackend::from_hf_dirs & stream
    let backend =
        DreadnoughtInferenceBackend::from_hf_dirs(&llm_dir, Some(&draft_dir), RotorQuantMode::Rq3Iso, 777)
            .unwrap();
    assert_eq!(backend.tokenizer().vocab_size(), vocab);
    let mut events = Vec::new();
    let resp = backend
        .infer_streaming(
            &InferenceRequest {
                request_id: "hf_e2e".into(),
                priority: InferencePriority::Interactive,
                messages: vec![ContextMessage {
                    role: "user".into(),
                    content: "Hello Clara!".into(),
                }],
                max_new_tokens: 6,
                temperature: 0.0,
                cancellation: CancellationToken::new(),
            },
            &mut |ev| events.push(ev),
        )
        .unwrap();
    assert_eq!(resp.backend, "Dreadnought");
    assert!(resp.exact_token_counts);
    assert!(resp.completion_tokens >= 1 && resp.completion_tokens <= 6);
    if backend.execution_device_label().contains("CUDA") {
        assert!(
            resp.reasoning_meta
                .as_deref()
                .unwrap_or("")
                .contains("Dreadnought CUDA"),
            "expected CUDA reasoning_meta, got {:?}",
            resp.reasoning_meta
        );
    } else {
        assert!(resp.kv_compression_ratio.unwrap_or(1.0) > 1.0);
    }
    assert!(events
        .iter()
        .any(|e| matches!(e, SoulEventKind::ReasoningMeta(_))));

    let _ = fs::remove_dir_all(&dir);
}
