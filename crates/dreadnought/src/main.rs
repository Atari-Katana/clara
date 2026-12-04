use dreadnought::engine::{fnv1a_logits_hash, Engine, GenerationConfig, ENGINE_NAME};
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::sampler::SamplingParams;

fn active_features() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut features = Vec::new();
    #[cfg(feature = "dreadnought-sglang-core")]
    features.push("dreadnought-sglang-core");
    #[cfg(feature = "dreadnought-rotorquant")]
    features.push("dreadnought-rotorquant");
    #[cfg(feature = "dreadnought-spec")]
    features.push("dreadnought-spec");
    features
}

fn main() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let engine = Engine::new(model.clone());
    let features = active_features();
    let feature_label = if features.is_empty() {
        "none (baseline AR)".to_string()
    } else {
        features.join(", ")
    };

    println!("{}", engine.banner());
    println!("{ENGINE_NAME} active features: {feature_label}");

    let prompt = [1u32, 5, 12, 3, 27, 8];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 8,
        sampling: SamplingParams::greedy(),
        eos_token_id: None,
    };
    let out = engine.generate(&prompt, &gen_cfg);
    println!(
        "{ENGINE_NAME} baseline AR | generated={:?} | logits_hash=0x{:016x}",
        out.generated_tokens,
        fnv1a_logits_hash(&out.step_logits)
    );

    #[cfg(all(
        feature = "dreadnought-sglang-core",
        feature = "dreadnought-rotorquant",
        feature = "dreadnought-spec"
    ))]
    {
        let mut serving = dreadnought::serving::DreadnoughtServingEngine::new_with_rotorquant(
            model,
            4,
            64,
            4,
            dreadnought_rotorquant::Mode::Rq3Iso,
            777,
            0,
        );
        let mut draft = dreadnought_spec::eagle3::Eagle3DraftHead::new_deterministic(
            cfg.vocab_size,
            cfg.hidden_size,
            3,
            999,
        );
        let spec_cfg = dreadnought_spec::eagle3::Eagle3Config::default();
        let (spec_tokens, spec_logits, stats) =
            serving.serve_speculative(&prompt, 8, None, &mut draft, &spec_cfg);
        println!(
            "{ENGINE_NAME} unified loop (rq3_iso + eagle3 + radix) | generated={:?} | logits_hash=0x{:016x} | kv_ratio={:.2}x | draft_acc={:.2}%",
            spec_tokens,
            fnv1a_logits_hash(&spec_logits),
            serving.pool_compression_ratio(),
            stats.acceptance_rate() * 100.0
        );
    }
}
