use super::super::math::rms_norm;
use super::super::*;
use super::head_tests::RingTarget;

#[test]
fn eagle3_hf_draft_model_loads_from_hf_dir_and_runs_loop() {
    let vocab = 12usize;
    let draft_vocab = 6usize;
    let h = 8usize;
    let inter = 16usize;
    let num_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 4usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let fusion = 3usize;

    let bf16_val = |v: f32, len: usize| -> Vec<u8> {
        let bits = (v.to_bits() >> 16) as u16;
        let bytes = bits.to_le_bytes();
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            out.extend_from_slice(&bytes);
        }
        out
    };
    let d2t_bytes: Vec<u8> = [0i64, 1, 2, 3, 4, 5]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let t2d_bytes = vec![1u8; vocab];

    let specs: [(&str, &str, Vec<usize>, Vec<u8>); 15] = [
        ("fc.weight", "BF16", vec![h, fusion * h], bf16_val(0.05, h * fusion * h)),
        ("midlayer.input_layernorm.weight", "BF16", vec![h], bf16_val(1.0, h)),
        ("midlayer.hidden_norm.weight", "BF16", vec![h], bf16_val(1.0, h)),
        ("midlayer.self_attn.q_proj.weight", "BF16", vec![q_dim, 2 * h], bf16_val(0.05, q_dim * 2 * h)),
        ("midlayer.self_attn.k_proj.weight", "BF16", vec![kv_dim, 2 * h], bf16_val(0.05, kv_dim * 2 * h)),
        ("midlayer.self_attn.v_proj.weight", "BF16", vec![kv_dim, 2 * h], bf16_val(0.05, kv_dim * 2 * h)),
        ("midlayer.self_attn.o_proj.weight", "BF16", vec![h, q_dim], bf16_val(0.05, h * q_dim)),
        ("midlayer.post_attention_layernorm.weight", "BF16", vec![h], bf16_val(1.0, h)),
        ("midlayer.mlp.gate_proj.weight", "BF16", vec![inter, h], bf16_val(0.05, inter * h)),
        ("midlayer.mlp.up_proj.weight", "BF16", vec![inter, h], bf16_val(0.05, inter * h)),
        ("midlayer.mlp.down_proj.weight", "BF16", vec![h, inter], bf16_val(0.05, h * inter)),
        ("norm.weight", "BF16", vec![h], bf16_val(1.0, h)),
        ("lm_head.weight", "BF16", vec![draft_vocab, h], bf16_val(0.05, draft_vocab * h)),
        ("d2t", "I64", vec![draft_vocab], d2t_bytes),
        ("t2d", "BOOL", vec![vocab], t2d_bytes),
    ];

    let mut hdr = String::from("{");
    let mut off = 0usize;
    let mut body = Vec::new();
    for (idx, (name, dtype, shape, data)) in specs.iter().enumerate() {
        if idx > 0 {
            hdr.push(',');
        }
        let end = off + data.len();
        hdr.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape:?},\"data_offsets\":[{off},{end}]}}"
        ));
        off = end;
        body.extend_from_slice(data);
    }
    hdr.push('}');
    let mut st_buf = Vec::new();
    st_buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    st_buf.extend_from_slice(hdr.as_bytes());
    st_buf.extend_from_slice(&body);

    let dir = std::env::temp_dir().join(format!("dreadnought_eagle3_hf_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let cfg_json = format!(
        r#"{{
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
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();
    std::fs::write(dir.join("model.safetensors"), &st_buf).unwrap();

    let target_emb = vec![0.1f32; vocab * h];
    let mut hf_draft = Eagle3HfDraftModel::from_hf_dir(&dir, target_emb, 17).unwrap();
    let proposal = hf_draft.propose(1, &[vec![0.2; h], vec![0.3; h], vec![0.4; h]], 3, 0.0);
    let proposal_nan =
        hf_draft.propose(1, &[vec![0.2; h], vec![0.3; h], vec![0.4; h]], 3, f32::NAN);
    assert_eq!(proposal_nan.tokens, proposal.tokens);
    assert_eq!(proposal_nan.draft_probs, proposal.draft_probs);
    assert_eq!(proposal.tokens.len(), 3);
    assert_eq!(proposal.draft_probs.len(), 3);
    assert_eq!(proposal.draft_probs[0].len(), vocab);
    for &tok in &proposal.tokens {
        assert!((tok as usize) < vocab);
    }

    let mut target = RingTarget { kv_len: 0, vocab, h };
    let loop_cfg = Eagle3Config {
        draft_steps: 2,
        fusion_layers: vec![0, 1, 2],
        temperature: 0.0,
        seed: 5,
    };
    let (out_toks, _, _) = run_eagle3_loop(&mut target, &mut hf_draft, &[0, 1], 5, None, &loop_cfg);
    assert_eq!(out_toks.len(), 5);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn eagle3_hf_config_validate_rejects_invalid_manual_configs() {
    let valid = Eagle3HfConfig {
        vocab_size: 8,
        draft_vocab_size: 4,
        hidden_size: 4,
        intermediate_size: 8,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 2,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
        num_fusion_layers: 3,
    };
    assert!(valid.validate().is_ok());

    let mut zero_kv_heads = valid.clone();
    zero_kv_heads.num_kv_heads = 0;
    assert!(Eagle3HfDraftModel::from_safetensors_bytes(zero_kv_heads, vec![0.0; 32], &[], 1).is_err());

    let mut zero_vocab = valid.clone();
    zero_vocab.vocab_size = 0;
    assert!(Eagle3HfDraftModel::from_safetensors_bytes(zero_vocab, vec![], &[], 1).is_err());

    let mut zero_fusion = valid.clone();
    zero_fusion.num_fusion_layers = 0;
    assert!(Eagle3HfDraftModel::from_safetensors_bytes(zero_fusion, vec![0.0; 32], &[], 1).is_err());

    let mut bad_gqa = valid.clone();
    bad_gqa.num_heads = 3;
    bad_gqa.num_kv_heads = 2;
    assert!(Eagle3HfDraftModel::from_safetensors_bytes(bad_gqa, vec![0.0; 32], &[], 1).is_err());

    let mut zero_head_dim = valid.clone();
    zero_head_dim.head_dim = 0;
    assert!(Eagle3HfDraftModel::from_safetensors_bytes(zero_head_dim, vec![0.0; 32], &[], 1).is_err());

    let mut odd_head_dim = valid.clone();
    odd_head_dim.head_dim = 3;
    assert!(Eagle3HfDraftModel::from_safetensors_bytes(odd_head_dim, vec![0.0; 32], &[], 1).is_err());

    let mut overflow_vocab = valid.clone();
    overflow_vocab.vocab_size = usize::MAX;
    assert!(Eagle3HfDraftModel::from_safetensors_bytes(overflow_vocab, vec![], &[], 1).is_err());

    for bad_theta in [0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad = valid.clone();
        bad.rope_theta = bad_theta;
        assert!(bad.validate().is_err(), "rope_theta={bad_theta} should fail");
    }
    for bad_eps in [-1e-5f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad = valid.clone();
        bad.rms_norm_eps = bad_eps;
        assert!(bad.validate().is_err(), "rms_norm_eps={bad_eps} should fail");
    }
    let mut zero_eps = valid;
    zero_eps.rms_norm_eps = 0.0;
    assert!(zero_eps.validate().is_ok());
}

#[test]
fn hf_config_rejects_malformed_head_dim_and_non_divisible_heads_and_zero_rms_norm_is_finite() {
    let bad_head_dim = r#"{"vocab_size":32,"hidden_size":32,"intermediate_size":64,"num_attention_heads":4,"head_dim":"bad"}"#;
    assert!(Eagle3HfConfig::from_hf_config_json(bad_head_dim).is_err());

    let non_div = r#"{"vocab_size":32,"hidden_size":34,"intermediate_size":64,"num_attention_heads":4}"#;
    assert!(Eagle3HfConfig::from_hf_config_json(non_div).is_err());

    let mut out = [1.0f32; 4];
    rms_norm(&[0.0; 4], &[1.0; 4], 0.0, &mut out);
    assert_eq!(out, [0.0; 4]);
    assert_eq!(argmax(&[f32::NAN, f32::NEG_INFINITY]), 1);
}
