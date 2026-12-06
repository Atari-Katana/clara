use dreadnought::engine::{fnv1a_logits_hash, Engine, GenerationConfig, ENGINE_NAME};
use dreadnought::kv::{DenseKvCache, KvCache};
use dreadnought::model::{TransformerConfig, TransformerLayerWeights, TransformerModel};
use dreadnought::sampler::SamplingParams;

#[test]
fn dreadnought_identity_and_baseline_ar_characterization() {
    let model = TransformerModel::new_deterministic(TransformerConfig::tiny_test(), 42);
    let engine = Engine::new(model);

    assert_eq!(ENGINE_NAME, "Dreadnought");
    assert!(engine.banner().contains("Dreadnought"));

    let prompt = [1u32, 5, 12, 3, 27, 8];

    let greedy = engine.generate(
        &prompt,
        &GenerationConfig {
            max_new_tokens: 12,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        },
    );
    let greedy_hash = fnv1a_logits_hash(&greedy.step_logits);
    assert_eq!(
        greedy.generated_tokens,
        vec![101, 29, 92, 27, 57, 100, 92, 92, 29, 100, 92, 42]
    );
    assert_eq!(greedy_hash, 0x74a77e2242657941);

    let stochastic = engine.generate(
        &prompt,
        &GenerationConfig {
            max_new_tokens: 12,
            sampling: SamplingParams {
                temperature: 0.8,
                top_k: 16,
                top_p: 0.9,
                seed: 123,
            },
            eos_token_id: None,
        },
    );
    let stochastic_hash = fnv1a_logits_hash(&stochastic.step_logits);
    assert_eq!(
        stochastic.generated_tokens,
        vec![51, 20, 87, 101, 48, 84, 31, 17, 14, 100, 66, 65]
    );
    assert_eq!(stochastic_hash, 0x5cf33e5f69e3d2c6);

    assert_eq!(greedy.engine, "Dreadnought");
    assert_eq!(greedy.generated_tokens.len(), 12);
    assert_eq!(stochastic.generated_tokens.len(), 12);
}

#[test]
fn dreadnought_dense_kv_truncate_preserves_exact_logits() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);

    let mut kv_direct = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let prefix = [1u32, 5, 12];
    let mut direct_logits = Vec::new();
    for (pos, &tok) in prefix.iter().enumerate() {
        direct_logits = model.forward_token(tok, pos, &mut kv_direct);
    }

    let mut kv_trunc = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    for (pos, &tok) in [1u32, 5, 12, 9, 14, 22].iter().enumerate() {
        let _ = model.forward_token(tok, pos, &mut kv_trunc);
    }
    assert_eq!(kv_trunc.seq_len(), 6);
    kv_trunc.truncate(3);
    assert_eq!(kv_trunc.seq_len(), 3);

    let next_direct = model.forward_token(7, 3, &mut kv_direct);
    let next_trunc = model.forward_token(7, 3, &mut kv_trunc);
    assert_eq!(direct_logits.len(), next_direct.len());
    assert_eq!(
        fnv1a_logits_hash(&[next_direct]),
        fnv1a_logits_hash(&[next_trunc])
    );
}

#[test]
fn dreadnought_qwen3_neox_rope_and_qknorm_multistep_deterministic() {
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
    let h = cfg.hidden_size;
    let q_dim = cfg.num_heads * cfg.head_dim;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;
    let make_weights = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + 13) % 29) as f32 - 14.0) * scale)
            .collect()
    };
    let make_layers = || -> Vec<TransformerLayerWeights> {
        (0..cfg.num_layers)
            .map(|l| TransformerLayerWeights {
                attn_norm: vec![1.0; h],
                wq: make_weights(q_dim * h, 0.02 + l as f32 * 0.003),
                wk: make_weights(kv_dim * h, 0.02),
                wv: make_weights(kv_dim * h, 0.02),
                wo: make_weights(h * q_dim, 0.02),
                q_norm: Some(vec![1.1; cfg.head_dim]),
                k_norm: Some(vec![0.9; cfg.head_dim]),
                ffn_norm: vec![1.0; h],
                w_gate: make_weights(inter * h, 0.02),
                w_up: make_weights(inter * h, 0.02),
                w_down: make_weights(h * inter, 0.02),
            })
            .collect()
    };
    let embed = make_weights(cfg.vocab_size * h, 0.05);
    let final_norm = vec![1.0; h];
    let lm_head = make_weights(cfg.vocab_size * h, 0.05);

    let base = TransformerModel::from_weights(
        cfg.clone(),
        embed.clone(),
        make_layers(),
        final_norm.clone(),
        lm_head.clone(),
    )
    .unwrap();
    let mut cfg_interleaved = cfg.clone();
    cfg_interleaved.rope_neox = false;
    let interleaved = TransformerModel::from_weights(
        cfg_interleaved.clone(),
        embed,
        make_layers(),
        final_norm,
        lm_head,
    )
    .unwrap();

    let mut kv_neox = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let mut kv_inter = DenseKvCache::new(
        cfg_interleaved.num_layers,
        cfg_interleaved.num_kv_heads,
        cfg_interleaved.head_dim,
    );

    let mut logits_neox_pos2 = Vec::new();
    let mut logits_inter_pos2 = Vec::new();
    for (pos, &tok) in [3u32, 11, 25, 7, 19].iter().enumerate() {
        let ln = base.forward_token(tok, pos, &mut kv_neox);
        let li = interleaved.forward_token(tok, pos, &mut kv_inter);
        assert!(ln.iter().all(|v| v.is_finite()));
        assert!(li.iter().all(|v| v.is_finite()));
        if pos == 2 {
            logits_neox_pos2 = ln;
            logits_inter_pos2 = li;
        }
    }
    assert_ne!(
        fnv1a_logits_hash(&[logits_neox_pos2]),
        fnv1a_logits_hash(&[logits_inter_pos2]),
        "NeoX vs interleaved RoPE must diverge for pos > 0"
    );

    kv_neox.truncate(3);
    let cont_trunc = base.forward_token(7, 3, &mut kv_neox);
    let mut kv_fresh = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    for (pos, &tok) in [3u32, 11, 25].iter().enumerate() {
        let _ = base.forward_token(tok, pos, &mut kv_fresh);
    }
    let cont_fresh = base.forward_token(7, 3, &mut kv_fresh);
    assert_eq!(
        fnv1a_logits_hash(&[cont_trunc]),
        fnv1a_logits_hash(&[cont_fresh])
    );
}

#[test]
fn dreadnought_forward_token_with_hidden_captures_requested_layers_in_order() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);

    let mut kv_ref = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let mut kv_cap = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);

    let ref_logits = model.forward_token(9, 0, &mut kv_ref);
    let out = model.forward_token_with_hidden(9, 0, &mut kv_cap, &[3, 0, 2, 0]);

    assert_eq!(
        fnv1a_logits_hash(&[ref_logits]),
        fnv1a_logits_hash(&[out.logits])
    );
    assert_eq!(out.captured_hidden.len(), 4);
    for h in &out.captured_hidden {
        assert_eq!(h.len(), cfg.hidden_size);
        assert!(h.iter().all(|v| v.is_finite()));
    }
    assert_eq!(out.captured_hidden[1], out.captured_hidden[3]);
    assert_ne!(out.captured_hidden[0], out.captured_hidden[1]);
    assert_ne!(out.captured_hidden[0], out.captured_hidden[2]);
}
