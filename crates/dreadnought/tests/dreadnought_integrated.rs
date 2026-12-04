#[cfg(all(feature = "dreadnought-rotorquant", feature = "dreadnought-spec"))]
mod rotorquant_plus_spec {
    use dreadnought::engine::{fnv1a_logits_hash, Engine, GenerationConfig};
    use dreadnought::model::{TransformerConfig, TransformerModel};
    use dreadnought::sampler::SamplingParams;
    use dreadnought_rotorquant::Mode;
    use dreadnought_spec::eagle3::{Eagle3Config, Eagle3DraftHead};

    #[test]
    fn dreadnought_integrated_rotorquant_and_spec_greedy_bit_identical() {
        let cfg = TransformerConfig::tiny_test();
        let model = TransformerModel::new_deterministic(cfg.clone(), 42);
        let engine = Engine::new(model);
        let prompt = [1u32, 5, 12, 3, 27, 8];
        let gen_cfg = GenerationConfig {
            max_new_tokens: 10,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        };

        for mode in [Mode::Rq3Planar, Mode::Rq3Iso] {
            let (ar_res, ar_ratio) = engine.generate_with_rotorquant(&prompt, &gen_cfg, mode, 777);
            let mut draft =
                Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
            let spec_cfg = Eagle3Config {
                draft_steps: 3,
                fusion_layers: vec![0, 1, 3],
                temperature: 0.0,
                seed: 7,
            };
            let (spec_res, stats, spec_ratio) = engine.generate_speculative_with_rotorquant(
                &prompt,
                &gen_cfg,
                mode,
                777,
                &mut draft,
                &spec_cfg,
            );

            assert_eq!(spec_res.generated_tokens, ar_res.generated_tokens);
            assert_eq!(
                fnv1a_logits_hash(&spec_res.step_logits),
                fnv1a_logits_hash(&ar_res.step_logits)
            );
            assert!(ar_ratio > 2.5);
            assert!(spec_ratio > 2.5);
            assert!(stats.verify_rounds > 0);
        }
    }
}

#[cfg(all(
    feature = "dreadnought-sglang-core",
    feature = "dreadnought-rotorquant",
    feature = "dreadnought-spec"
))]
mod full_unified_loop {
    use dreadnought::engine::{fnv1a_logits_hash, Engine, GenerationConfig};
    use dreadnought::model::{TransformerConfig, TransformerModel};
    use dreadnought::sampler::SamplingParams;
    use dreadnought::serving::DreadnoughtServingEngine;
    use dreadnought_rotorquant::Mode;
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
            self.cursor += draft_steps + 1;
            DraftProposal {
                tokens,
                draft_probs,
            }
        }
    }

    #[test]
    fn dreadnought_integrated_unified_sglang_rotorquant_eagle3_loop() {
        let cfg = TransformerConfig::tiny_test();
        let model = TransformerModel::new_deterministic(cfg.clone(), 42);
        let engine = Engine::new(model.clone());

        // Shared 8-token prefix (2 pages at page_size=4) + distinct tails
        let prompt_a = [10u32, 11, 12, 13, 14, 15, 16, 17, 20, 21];
        let prompt_b = [10u32, 11, 12, 13, 14, 15, 16, 17, 30, 31];
        let gen_cfg = GenerationConfig {
            max_new_tokens: 8,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        };

        for mode in [Mode::Rq3Planar, Mode::Rq3Iso] {
            let (ref_a, _) = engine.generate_with_rotorquant(&prompt_a, &gen_cfg, mode, 777);
            let (ref_b, _) = engine.generate_with_rotorquant(&prompt_b, &gen_cfg, mode, 777);

            let mut serving = DreadnoughtServingEngine::new_with_rotorquant(
                model.clone(),
                4,
                64,
                4,
                mode,
                777,
                0,
            );

            // Request A with cold Eagle3DraftHead (exercises speculative rollback + CoW)
            let mut cold_draft =
                Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 555);
            let spec_cfg = Eagle3Config {
                draft_steps: 3,
                fusion_layers: vec![0, 1, 3],
                temperature: 0.0,
                seed: 7,
            };
            let (toks_a, logits_a, stats_a) =
                serving.serve_speculative(&prompt_a, 8, None, &mut cold_draft, &spec_cfg);

            assert_eq!(toks_a, ref_a.generated_tokens);
            assert_eq!(
                fnv1a_logits_hash(&logits_a),
                fnv1a_logits_hash(&ref_a.step_logits)
            );
            assert!(stats_a.verify_rounds > 0);
            assert_eq!(serving.inner().scheduler().radix().prefix_hits(), 0);

            // Request B shares prefix [10..17] in RotorQuant RadixCache + uses aligned draft
            let mut aligned_b = AlignedOracleDraft {
                predicted_tokens: ref_b.generated_tokens[1..].to_vec(),
                vocab_size: cfg.vocab_size,
                cursor: 0,
            };
            let (toks_b, logits_b, stats_b) =
                serving.serve_speculative(&prompt_b, 8, None, &mut aligned_b, &spec_cfg);

            assert_eq!(toks_b, ref_b.generated_tokens);
            assert_eq!(
                fnv1a_logits_hash(&logits_b),
                fnv1a_logits_hash(&ref_b.step_logits)
            );
            assert!(
                serving.inner().scheduler().radix().prefix_hits() >= 1,
                "expected RadixCache hit for shared prefix in mode {}",
                mode.name()
            );
            assert!(
                stats_b.acceptance_rate() >= 0.9,
                "expected high acceptance rate on unified loop, got {}",
                stats_b.acceptance_rate()
            );
            assert!(serving.pool_compression_ratio() > 2.5);
        }
    }
}
