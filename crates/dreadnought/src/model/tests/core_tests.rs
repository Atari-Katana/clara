use super::super::forward::apply_rope;
use super::super::*;
use crate::kv::DenseKvCache;
use crate::safetensors::{
    deserialize_safetensors, f32_slice_to_f16_le_bytes, serialize_safetensors, DType, TensorView,
};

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

#[test]
fn apply_rope_preserves_norm_and_rotates_analytically_neox_and_interleaved() {
    let pos = 3usize;
    let theta = 10_000.0f32;
    let head_dim = 4usize;
    let num_heads = 2usize;
    let orig = vec![1.0f32, 2.0, -0.5, 0.25, -1.5, 0.5, 2.5, -0.75];

    for rope_neox in [true, false] {
        let mut x = orig.clone();
        apply_rope(&mut x, num_heads, head_dim, pos, theta, rope_neox);

        for h in 0..num_heads {
            let norm_before: f32 = orig[h * head_dim..(h + 1) * head_dim]
                .iter()
                .map(|v| v * v)
                .sum();
            let norm_after: f32 = x[h * head_dim..(h + 1) * head_dim]
                .iter()
                .map(|v| v * v)
                .sum();
            assert!(
                (norm_before - norm_after).abs() < 1e-5,
                "RoPE changed head norm (rope_neox={rope_neox}): {norm_before} vs {norm_after}"
            );
        }

        let angle0 = (pos as f32) / theta.powf(0.0);
        let angle1 = (pos as f32) / theta.powf(2.0 / 4.0);
        let (s0, c0) = angle0.sin_cos();
        let (s1, c1) = angle1.sin_cos();

        if rope_neox {
            assert!((x[0] - (orig[0] * c0 - orig[2] * s0)).abs() < 1e-6);
            assert!((x[2] - (orig[0] * s0 + orig[2] * c0)).abs() < 1e-6);
            assert!((x[1] - (orig[1] * c1 - orig[3] * s1)).abs() < 1e-6);
            assert!((x[3] - (orig[1] * s1 + orig[3] * c1)).abs() < 1e-6);
        } else {
            assert!((x[0] - (orig[0] * c0 - orig[1] * s0)).abs() < 1e-6);
            assert!((x[1] - (orig[0] * s0 + orig[1] * c0)).abs() < 1e-6);
            assert!((x[2] - (orig[2] * c1 - orig[3] * s1)).abs() < 1e-6);
            assert!((x[3] - (orig[2] * s1 + orig[3] * c1)).abs() < 1e-6);
        }
    }
}

#[test]
fn analytical_single_layer_forward_pass_matches_reference() {
    let cfg = TransformerConfig {
        vocab_size: 2,
        hidden_size: 2,
        num_layers: 1,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 2,
        intermediate_size: 2,
        max_seq_len: 4,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        rope_neox: true,
    };
    let embed_tokens = vec![1.0f32, 0.0, 0.0, 2.0];
    let layer = TransformerLayerWeights {
        attn_norm: vec![1.0, 1.0],
        wq: vec![
            1.0, 0.0, 0.0, 1.0, // head 0: identity
            0.0, 1.0, -1.0, 0.0, // head 1: 90-deg swap
        ],
        wk: vec![1.0, 0.0, 0.0, 1.0],
        wv: vec![1.0, 0.0, 0.0, 1.0],
        wo: vec![
            1.0, 0.0, 0.0, 1.0, //
            0.0, 1.0, 1.0, 0.0, //
        ],
        q_norm: Some(vec![1.0, 1.0]),
        k_norm: Some(vec![1.0, 1.0]),
        ffn_norm: vec![1.0, 1.0],
        w_gate: vec![1.0, 0.0, 0.0, 1.0],
        w_up: vec![1.0, 0.0, 0.0, 1.0],
        w_down: vec![1.0, 0.0, 0.0, 1.0],
    };
    let final_norm = vec![1.0, 1.0];
    let lm_head = vec![1.0, 0.0, 0.0, 1.0];
    let model = TransformerModel::from_weights(
        cfg.clone(),
        embed_tokens.clone(),
        vec![layer],
        final_norm,
        lm_head,
    )
    .unwrap();

    let ref_rmsnorm = |v: &[f32]| -> Vec<f32> {
        let ss: f32 = v.iter().map(|x| x * x).sum();
        let inv = 1.0 / (ss / (v.len() as f32) + cfg.rms_norm_eps).sqrt();
        v.iter().map(|&x| x * inv).collect()
    };
    let ref_rope2 = |v: &mut [f32], pos: usize| {
        let (s, c) = (pos as f32).sin_cos();
        let (x0, x1) = (v[0], v[1]);
        v[0] = x0 * c - x1 * s;
        v[1] = x0 * s + x1 * c;
    };

    let mut kv = DenseKvCache::new(1, 1, 2);
    let mut ref_k_hist: Vec<Vec<f32>> = Vec::new();
    let mut ref_v_hist: Vec<Vec<f32>> = Vec::new();

    for (pos, &tok) in [0u32, 1u32].iter().enumerate() {
        let actual = model.forward_token(tok, pos, &mut kv);

        let mut x = embed_tokens[(tok as usize) * 2..(tok as usize) * 2 + 2].to_vec();
        let xn = ref_rmsnorm(&x);
        let mut q0 = ref_rmsnorm(&[xn[0], xn[1]]);
        let mut q1 = ref_rmsnorm(&[xn[1], -xn[0]]);
        let mut k = ref_rmsnorm(&[xn[0], xn[1]]);
        let v = vec![xn[0], xn[1]];
        ref_rope2(&mut q0, pos);
        ref_rope2(&mut q1, pos);
        ref_rope2(&mut k, pos);
        ref_k_hist.push(k);
        ref_v_hist.push(v);

        let attend = |qh: &[f32]| -> Vec<f32> {
            let scale = 1.0 / 2.0f32.sqrt();
            let scores: Vec<f32> = ref_k_hist
                .iter()
                .map(|kh| (qh[0] * kh[0] + qh[1] * kh[1]) * scale)
                .collect();
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut out = vec![0.0f32; 2];
            for (t, &e) in exps.iter().enumerate() {
                let w = e / sum;
                out[0] += w * ref_v_hist[t][0];
                out[1] += w * ref_v_hist[t][1];
            }
            out
        };
        let a0 = attend(&q0);
        let a1 = attend(&q1);
        x[0] += a0[0] + a1[1];
        x[1] += a0[1] + a1[0];

        let fn_in = ref_rmsnorm(&x);
        for i in 0..2 {
            let g = fn_in[i];
            let silu = g / (1.0 + (-g).exp());
            x[i] += silu * g;
        }
        let expected = ref_rmsnorm(&x);

        for i in 0..2 {
            assert!(
                (actual[i] - expected[i]).abs() < 1e-5,
                "analytical mismatch at pos {pos} idx {i}: actual={} expected={}",
                actual[i],
                expected[i]
            );
        }
    }
}

#[test]
#[should_panic(expected = "KvCache num_kv_heads mismatch")]
fn forward_token_rejects_mismatched_kv_cache_geometry() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    // Same stride (2*16 == 4*8) but wrong num_kv_heads/head_dim
    let mut bad_kv = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads * 2, cfg.head_dim / 2);
    let _ = model.forward_token(1, 0, &mut bad_kv);
}

#[test]
#[should_panic(expected = "capture_layer 4 >= num_layers 4")]
fn forward_token_with_hidden_rejects_out_of_bounds_capture_layer() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let mut kv = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let _ = model.forward_token_with_hidden(1, 0, &mut kv, &[0, 4]);
}
