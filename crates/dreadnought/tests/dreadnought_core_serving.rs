#![cfg(feature = "dreadnought-sglang-core")]

use dreadnought::engine::{fnv1a_logits_hash, Engine, GenerationConfig};
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::sampler::SamplingParams;
use dreadnought::serving::DreadnoughtServingEngine;
use dreadnought_core::sampler::SamplingConfig;

#[test]
fn dreadnought_core_single_request_is_bit_identical_to_baseline() {
    let model = TransformerModel::new_deterministic(TransformerConfig::tiny_test(), 42);
    let baseline_engine = Engine::new(model.clone());
    let prompt = vec![1u32, 5, 12, 3, 27, 8];

    let baseline = baseline_engine.generate(
        &prompt,
        &GenerationConfig {
            max_new_tokens: 12,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        },
    );

    let mut serving = DreadnoughtServingEngine::new(model, 4, 32, 4, 0);
    serving.enqueue(prompt, 12, SamplingConfig::greedy(), None);
    let results = serving.run_to_completion();

    assert_eq!(results.len(), 1);
    assert_eq!(results[0].generated_tokens, baseline.generated_tokens);
    assert_eq!(
        fnv1a_logits_hash(&results[0].step_logits),
        fnv1a_logits_hash(&baseline.step_logits)
    );
    assert_eq!(serving.metrics().engine, "Dreadnought");
}

#[test]
fn dreadnought_core_radix_prefix_reuse_across_requests() {
    let model = TransformerModel::new_deterministic(TransformerConfig::tiny_test(), 42);
    let baseline_engine = Engine::new(model.clone());

    // 8-token shared system prompt (2 full pages when page_size = 4) + distinct suffixes
    let prompt_a = vec![10u32, 11, 12, 13, 14, 15, 16, 17, 20, 21];
    let prompt_b = vec![10u32, 11, 12, 13, 14, 15, 16, 17, 30, 31];

    let base_a = baseline_engine.generate(
        &prompt_a,
        &GenerationConfig {
            max_new_tokens: 6,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        },
    );
    let base_b = baseline_engine.generate(
        &prompt_b,
        &GenerationConfig {
            max_new_tokens: 6,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        },
    );

    let mut serving = DreadnoughtServingEngine::new(model, 4, 32, 2, 0);
    serving.enqueue(prompt_a, 6, SamplingConfig::greedy(), None);
    let _ = serving.run_to_completion();
    assert_eq!(serving.metrics().prefix_cache_hits, 0);

    serving.enqueue(prompt_b, 6, SamplingConfig::greedy(), None);
    let completed = serving.run_to_completion();
    assert_eq!(completed.len(), 2);

    assert_eq!(completed[0].generated_tokens, base_a.generated_tokens);
    assert_eq!(completed[1].generated_tokens, base_b.generated_tokens);
    assert_eq!(
        fnv1a_logits_hash(&completed[0].step_logits),
        fnv1a_logits_hash(&base_a.step_logits)
    );
    assert_eq!(
        fnv1a_logits_hash(&completed[1].step_logits),
        fnv1a_logits_hash(&base_b.step_logits)
    );
    assert!(serving.metrics().prefix_cache_hits >= 1);
}
