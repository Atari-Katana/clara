use dreadnought::engine::{fnv1a_logits_hash, Engine, GenerationConfig, ENGINE_NAME};
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::sampler::SamplingParams;

fn active_features() -> Vec<&'static str> {
    let features = Vec::new();
    features
}

fn main() {
    let model = TransformerModel::new_deterministic(TransformerConfig::tiny_test(), 42);
    let engine = Engine::new(model);
    let features = active_features();
    let feature_label = if features.is_empty() {
        "none (baseline AR)".to_string()
    } else {
        features.join(", ")
    };

    println!("{}", engine.banner());
    println!("{ENGINE_NAME} active features: {feature_label}");

    let prompt = [1u32, 5, 12, 3, 27, 8];
    let cfg = GenerationConfig {
        max_new_tokens: 8,
        sampling: SamplingParams::greedy(),
        eos_token_id: None,
    };
    let out = engine.generate(&prompt, &cfg);
    println!(
        "{ENGINE_NAME} baseline AR | generated={:?} | logits_hash=0x{:016x}",
        out.generated_tokens,
        fnv1a_logits_hash(&out.step_logits)
    );
}
