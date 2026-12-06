use super::{cuda_device_info, CudaGenerationConfig, CudaTransformerModel};
use crate::kv::DenseKvCache;
use crate::model::{TransformerConfig, TransformerLayerWeights, TransformerModel};
use crate::rng::Rng;
use crate::sampler::{argmax, SamplingParams};

fn build_qk_norm_neox_cpu_model(seed: u64) -> TransformerModel {
    let cfg = TransformerConfig {
        vocab_size: 96,
        hidden_size: 64,
        num_layers: 3,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 16,
        intermediate_size: 128,
        max_seq_len: 64,
        rope_theta: 100_000.0,
        rms_norm_eps: 1e-6,
        rope_neox: true,
    };
    let mut rng = Rng::new(seed);
    let h = cfg.hidden_size;
    let q_dim = cfg.num_heads * cfg.head_dim;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;
    let mut sample = |len: usize, fan_in: usize| -> Vec<f32> {
        let std = 1.0 / (fan_in as f32).sqrt();
        (0..len).map(|_| rng.next_normal_f32() * std).collect()
    };

    let embed: Vec<f32> = sample(cfg.vocab_size * h, h);
    let mut layers = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        let qn = (0..cfg.head_dim)
            .map(|d| 0.9 + 0.02 * ((l + d) as f32))
            .collect();
        let kn = (0..cfg.head_dim)
            .map(|d| 1.05 - 0.01 * ((l + d) as f32))
            .collect();
        layers.push(TransformerLayerWeights {
            attn_norm: vec![1.0; h],
            wq: sample(q_dim * h, h),
            wk: sample(kv_dim * h, h),
            wv: sample(kv_dim * h, h),
            wo: sample(h * q_dim, q_dim),
            q_norm: Some(qn),
            k_norm: Some(kn),
            ffn_norm: vec![1.0; h],
            w_gate: sample(inter * h, h),
            w_up: sample(inter * h, h),
            w_down: sample(h * inter, inter),
        });
    }
    let final_norm = vec![1.0; h];
    let embed_arc: std::sync::Arc<[f32]> = std::sync::Arc::from(embed);
    TransformerModel::from_weights(cfg, embed_arc.clone(), layers, final_norm, embed_arc).unwrap()
}

#[test]
fn cuda_device_info_reports_gpu() {
    let info = cuda_device_info(0).expect("expected CUDA GPU device 0");
    assert!(!info.name.is_empty(), "GPU name should not be empty");
    assert!(
        info.compute_capability.0 >= 7,
        "unexpected compute capability {:?}",
        info.compute_capability
    );
    eprintln!(
        "Detected CUDA device 0: {} (sm_{}{})",
        info.name, info.compute_capability.0, info.compute_capability.1
    );
}

#[test]
fn cuda_forward_matches_cpu_with_qk_norm_neox_and_tied_embeddings() {
    let cpu_model = build_qk_norm_neox_cpu_model(2026);
    let gpu_model = CudaTransformerModel::from_cpu_model(&cpu_model, 0)
        .expect("CudaTransformerModel::from_cpu_model failed");

    let cfg = cpu_model.config();
    let mut cpu_kv = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let mut gpu_kv = gpu_model.new_kv_cache(cfg.max_seq_len).unwrap();

    let prompt = [3u32, 17, 42, 8, 91];
    for (pos, &tok) in prompt.iter().enumerate() {
        let cpu_logits = cpu_model.forward_token(tok, pos, &mut cpu_kv);
        let gpu_logits = gpu_model.forward_token(tok, pos, &mut gpu_kv).unwrap();
        assert_eq!(cpu_logits.len(), gpu_logits.len());
        assert!(gpu_logits.iter().all(|v| v.is_finite()));

        let max_abs_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_diff < 0.08,
            "step {pos}: GPU vs CPU BF16 max_abs_diff={max_abs_diff} exceeded 0.08"
        );
        assert_eq!(
            argmax(&cpu_logits),
            argmax(&gpu_logits),
            "step {pos}: greedy top-1 token diverged (max_abs_diff={max_abs_diff})"
        );
    }
}

#[test]
fn cuda_kv_cache_truncate_and_reset_reproduces_logits() {
    let cpu_model = build_qk_norm_neox_cpu_model(77);
    let gpu_model = CudaTransformerModel::from_cpu_model(&cpu_model, 0).unwrap();
    let mut kv = gpu_model.new_kv_cache(32).unwrap();

    gpu_model.forward_token_prefill(1, 0, &mut kv).unwrap();
    gpu_model.forward_token_prefill(5, 1, &mut kv).unwrap();
    let logits_a = gpu_model.forward_token(9, 2, &mut kv).unwrap();
    assert_eq!(kv.seq_len(), 3);

    kv.truncate(2);
    assert_eq!(kv.seq_len(), 2);
    let logits_b = gpu_model.forward_token(9, 2, &mut kv).unwrap();
    assert_eq!(logits_a, logits_b);

    kv.reset();
    assert_eq!(kv.seq_len(), 0);
    let out = gpu_model
        .generate_streaming(
            &[1, 5, 9],
            &CudaGenerationConfig {
                max_new_tokens: 4,
                sampling: SamplingParams::greedy(),
                stop_token_ids: Vec::new(),
            },
            &mut kv,
            &mut |_, _| true,
        )
        .unwrap();
    assert_eq!(out.generated_tokens.len(), 4);
    assert_eq!(out.generated_tokens[0], argmax(&logits_a));
}
