#![cfg(feature = "dreadnought-spec")]

use dreadnought::engine::{fnv1a_logits_hash, Engine, GenerationConfig};
use dreadnought::kv::{DenseKvCache, KvCache};
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::sampler::SamplingParams;
use dreadnought_spec::eagle3::{
    softmax, DraftProposal, Eagle3Config, Eagle3DraftHead, Eagle3DraftModel,
};

struct AlignedOracleDraft {
    predicted_tokens: Vec<u32>,
    vocab_size: usize,
    cursor: usize,
}

impl Eagle3DraftModel for AlignedOracleDraft {
    fn propose(
        &mut self,
        _last_token: u32,
        _fused_hidden: &[Vec<f32>],
        draft_steps: usize,
        _temperature: f32,
    ) -> DraftProposal {
        let mut tokens = Vec::with_capacity(draft_steps);
        let mut draft_probs = Vec::with_capacity(draft_steps);
        for step in 0..draft_steps {
            let tok = self
                .predicted_tokens
                .get(self.cursor + step)
                .copied()
                .unwrap_or(0);
            let mut logits = vec![-10.0f32; self.vocab_size];
            logits[tok as usize] = 10.0;
            tokens.push(tok);
            draft_probs.push(softmax(&logits, 1.0));
        }
        // Advance cursor by 1 + draft_steps (assuming full acceptance in aligned test)
        self.cursor += draft_steps + 1;
        DraftProposal {
            tokens,
            draft_probs,
        }
    }
}

#[test]
fn dreadnought_spec_cold_draft_greedy_is_bit_identical_to_baseline() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let engine = Engine::new(model);
    let prompt = [1u32, 5, 12, 3, 27, 8];

    let baseline = engine.generate(
        &prompt,
        &GenerationConfig {
            max_new_tokens: 12,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        },
    );

    let mut draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
    let spec_cfg = Eagle3Config {
        draft_steps: 4,
        fusion_layers: vec![0, 1, 3],
        temperature: 0.0,
        seed: 7,
    };

    let (spec_out, stats) = engine.generate_speculative(
        &prompt,
        &GenerationConfig {
            max_new_tokens: 12,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        },
        &mut draft,
        &spec_cfg,
    );

    assert_eq!(spec_out.engine, "Dreadnought");
    assert_eq!(spec_out.generated_tokens, baseline.generated_tokens);
    assert_eq!(
        fnv1a_logits_hash(&spec_out.step_logits),
        fnv1a_logits_hash(&baseline.step_logits)
    );
    assert!(stats.verify_rounds > 0);
}

#[test]
fn dreadnought_spec_aligned_draft_achieves_high_acceptance_and_bit_identity() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let engine = Engine::new(model);
    let prompt = [1u32, 5, 12, 3, 27, 8];

    let baseline = engine.generate(
        &prompt,
        &GenerationConfig {
            max_new_tokens: 12,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        },
    );

    // Oracle draft skips token[0] (already emitted as first_tok from prefill)
    let mut aligned = AlignedOracleDraft {
        predicted_tokens: baseline.generated_tokens[1..].to_vec(),
        vocab_size: cfg.vocab_size,
        cursor: 0,
    };
    let spec_cfg = Eagle3Config {
        draft_steps: 3,
        fusion_layers: vec![0, 1, 3],
        temperature: 0.0,
        seed: 7,
    };

    let (spec_out, stats) = engine.generate_speculative(
        &prompt,
        &GenerationConfig {
            max_new_tokens: 12,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        },
        &mut aligned,
        &spec_cfg,
    );

    assert!(
        stats.acceptance_rate() >= 0.9,
        "expected >= 0.9 acceptance rate, got {}",
        stats.acceptance_rate()
    );
    assert_eq!(spec_out.generated_tokens, baseline.generated_tokens);
    assert_eq!(
        fnv1a_logits_hash(&spec_out.step_logits),
        fnv1a_logits_hash(&baseline.step_logits)
    );
}

#[test]
fn dreadnought_spec_stochastic_generation_valid_tokens() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let engine = Engine::new(model);
    let prompt = [1u32, 5, 12, 3];

    let mut draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 2, 555);
    let spec_cfg = Eagle3Config {
        draft_steps: 3,
        fusion_layers: vec![1, 3],
        temperature: 0.8,
        seed: 321,
    };

    let (spec_out, stats) = engine.generate_speculative(
        &prompt,
        &GenerationConfig {
            max_new_tokens: 10,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        },
        &mut draft,
        &spec_cfg,
    );

    assert_eq!(spec_out.generated_tokens.len(), 10);
    assert_eq!(spec_out.step_logits.len(), 10);
    assert!(stats.verify_rounds > 0);
    for &tok in &spec_out.generated_tokens {
        assert!((tok as usize) < cfg.vocab_size);
    }
}

#[test]
fn dreadnought_spec_with_kv_rollback_leaves_exact_seq_len_and_continuation() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let engine = Engine::new(model);
    let prompt = [1u32, 5, 12, 3, 27, 8];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 12,
        sampling: SamplingParams::greedy(),
        eos_token_id: None,
    };

    let mut kv_base = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let baseline = engine.generate_with_kv(&prompt, &gen_cfg, &mut kv_base);

    let mut kv_spec = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let mut draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
    let spec_cfg = Eagle3Config {
        draft_steps: 4,
        fusion_layers: vec![0, 1, 3],
        temperature: 0.0,
        seed: 7,
    };
    let (spec_out, stats) =
        engine.generate_speculative_with_kv(&prompt, &gen_cfg, &mut kv_spec, &mut draft, &spec_cfg);

    assert_eq!(spec_out.generated_tokens, baseline.generated_tokens);
    assert_eq!(
        fnv1a_logits_hash(&spec_out.step_logits),
        fnv1a_logits_hash(&baseline.step_logits)
    );
    assert!(stats.verify_rounds > 0);
    assert_eq!(kv_spec.seq_len(), prompt.len() + gen_cfg.max_new_tokens - 1);
    assert_eq!(kv_spec.seq_len(), kv_base.seq_len());

    let last_tok = *baseline.generated_tokens.last().unwrap();
    let cont_pos = prompt.len() + gen_cfg.max_new_tokens - 1;
    let next_base = engine.model().forward_token(last_tok, cont_pos, &mut kv_base);
    let next_spec = engine.model().forward_token(last_tok, cont_pos, &mut kv_spec);
    assert_eq!(
        fnv1a_logits_hash(&[next_spec]),
        fnv1a_logits_hash(&[next_base])
    );
}

#[test]
fn dreadnought_spec_eos_token_stops_identically_to_baseline() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let engine = Engine::new(model);
    let prompt = [1u32, 5, 12, 3, 27, 8];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 12,
        sampling: SamplingParams::greedy(),
        eos_token_id: Some(57),
    };

    let baseline = engine.generate(&prompt, &gen_cfg);
    assert_eq!(baseline.generated_tokens, vec![101, 29, 92, 27, 57]);

    let mut draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
    let spec_cfg = Eagle3Config {
        draft_steps: 4,
        fusion_layers: vec![0, 1, 3],
        temperature: 0.0,
        seed: 7,
    };
    let (spec_out, _stats) = engine.generate_speculative(&prompt, &gen_cfg, &mut draft, &spec_cfg);

    assert_eq!(spec_out.generated_tokens, baseline.generated_tokens);
    assert_eq!(
        fnv1a_logits_hash(&spec_out.step_logits),
        fnv1a_logits_hash(&baseline.step_logits)
    );
}
