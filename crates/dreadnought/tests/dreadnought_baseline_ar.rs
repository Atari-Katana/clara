use dreadnought::engine::{fnv1a_logits_hash, Engine, GenerationConfig, ENGINE_NAME};
use dreadnought::kv::{DenseKvCache, KvCache};
use dreadnought::model::{TransformerConfig, TransformerModel};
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
