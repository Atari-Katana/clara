use std::time::Instant;

use dreadnought::engine::{Engine, GenerationConfig};
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::sampler::SamplingParams;
use dreadnought::serving::DreadnoughtServingEngine;
use dreadnought_core::sampler::SamplingConfig;
use dreadnought_rotorquant::{Mode as RotorQuantMode, RotorQuantizer};
use dreadnought_spec::eagle3::{Eagle3Config, Eagle3DraftHead};
#[cfg(any(test, feature = "test-utils"))]
use dreadnought_spec::eagle3::{softmax, DraftProposal, Eagle3DraftModel};

use super::throughput_soul::bench_soul_throughput_stages;
use super::{NotRunEntry, ThroughputReport, ThroughputRow};

#[cfg(any(test, feature = "test-utils"))]
struct AlignedBenchOracleDraft {
    predicted_tokens: Vec<u32>,
    vocab_size: usize,
    cursor: usize,
}

#[cfg(any(test, feature = "test-utils"))]
impl Eagle3DraftModel for AlignedBenchOracleDraft {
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

/// Runs the comprehensive Dreadnought + Clara's Soul throughput benchmark suite.
pub fn run_throughput_benchmarks(samples: usize) -> ThroughputReport {
    let n = samples.max(5);
    let mut rows = Vec::new();

    // 1. Dreadnought Baseline AR (tiny_test 64d/4L, 32 tokens)
    let tiny_cfg = TransformerConfig::tiny_test();
    let tiny_model = TransformerModel::new_deterministic(tiny_cfg.clone(), 42);
    let tiny_engine = Engine::new(tiny_model.clone());
    let prompt_6 = [1u32, 5, 12, 3, 27, 8];
    let gen_32 = GenerationConfig {
        max_new_tokens: 32,
        sampling: SamplingParams::greedy(),
        eos_token_id: None,
    };
    let _baseline_ref = tiny_engine.generate(&prompt_6, &gen_32); // warmup
    {
        let _stage1 = tracing::info_span!(
            target: "clara_soul::bench",
            "throughput.baseline_ar_tiny"
        )
        .entered();
        let t0 = Instant::now();
        let mut total_tok = 0usize;
        for _ in 0..n {
            total_tok += tiny_engine.generate(&prompt_6, &gen_32).generated_tokens.len();
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "dreadnought_baseline_ar_tiny_64d_4l".into(),
            samples: n,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (total_tok as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!("total_tokens={total_tok}"),
        });
    }

    // 2. Dreadnought Baseline AR (scaled 256d/8L, head_dim=32, vocab=256, 16 tokens)
    {
        let _stage = tracing::info_span!(
            target: "clara_soul::bench",
            "throughput.baseline_ar_scaled"
        )
        .entered();
        let scaled_cfg = TransformerConfig {
            vocab_size: 256,
            hidden_size: 256,
            num_layers: 8,
            num_heads: 8,
            num_kv_heads: 4,
            head_dim: 32,
            intermediate_size: 512,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            rope_neox: false,
        };
        let scaled_model = TransformerModel::new_deterministic(scaled_cfg, 42);
        let scaled_engine = Engine::new(scaled_model);
        let gen_16 = GenerationConfig {
            max_new_tokens: 16,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        };
        let _ = scaled_engine.generate(&prompt_6, &gen_16); // warmup
        let scaled_n = (n / 2).max(4);
        let t0 = Instant::now();
        let mut total_tok = 0usize;
        for _ in 0..scaled_n {
            total_tok += scaled_engine.generate(&prompt_6, &gen_16).generated_tokens.len();
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "dreadnought_baseline_ar_scaled_256d_8l".into(),
            samples: scaled_n,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (total_tok as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!("total_tokens={total_tok}"),
        });
    }

    // 3. RotorQuant Micro-Throughput (head_dim=128, 10,000 vectors quantize+dequantize)
    {
        let _stage = tracing::info_span!(
            target: "clara_soul::bench",
            "throughput.rotorquant_micro"
        )
        .entered();
        let vec_len = 128usize;
        let vec_count = 10_000usize;
        let input: Vec<f32> = (0..vec_len).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut out = vec![0.0f32; vec_len];
        let raw_mib =
            ((vec_count * vec_len * std::mem::size_of::<f32>()) as f64) / (1024.0 * 1024.0);
        for mode in [
            RotorQuantMode::Rq3Planar,
            RotorQuantMode::Rq4Planar,
            RotorQuantMode::Rq3Iso,
            RotorQuantMode::Rq4Iso,
        ] {
            let rq = RotorQuantizer::new(mode, 777);
            let q0 = rq.quantize(&input);
            rq.dequantize(&q0, &mut out); // warmup
            let t0 = Instant::now();
            for _ in 0..vec_count {
                let q = rq.quantize(&input);
                rq.dequantize(&q, &mut out);
            }
            let elapsed_s = t0.elapsed().as_secs_f64();
            rows.push(ThroughputRow {
                name: format!("rotorquant_roundtrip_{}", mode.name()),
                samples: vec_count,
                elapsed_ms: elapsed_s * 1000.0,
                primary_rate: (vec_count as f64) / elapsed_s.max(1e-9),
                primary_unit: "vectors/s".into(),
                secondary_metric: format!(
                    "{:.1} MiB/s FP32-eq (dim=128)",
                    raw_mib / elapsed_s.max(1e-9)
                ),
            });
        }
    }

    // 4. Dreadnought AR + RotorQuant (Rq3Planar & Rq3Iso, tiny_test)
    {
        let _stage =
            tracing::info_span!(target: "clara_soul::bench", "throughput.ar_rotorquant").entered();
        for mode in [RotorQuantMode::Rq3Planar, RotorQuantMode::Rq3Iso] {
            let _ = tiny_engine.generate_with_rotorquant(&prompt_6, &gen_32, mode, 777); // warmup
            let t0 = Instant::now();
            let mut total_tok = 0usize;
            let mut ratio = 1.0;
            for _ in 0..n {
                let (res, r) = tiny_engine.generate_with_rotorquant(&prompt_6, &gen_32, mode, 777);
                total_tok += res.generated_tokens.len();
                ratio = r;
            }
            let elapsed_s = t0.elapsed().as_secs_f64();
            rows.push(ThroughputRow {
                name: format!("dreadnought_ar_{}", mode.name()),
                samples: n,
                elapsed_ms: elapsed_s * 1000.0,
                primary_rate: (total_tok as f64) / elapsed_s.max(1e-9),
                primary_unit: "tokens/s".into(),
                secondary_metric: format!("kv_ratio={ratio:.2}x"),
            });
        }
    }

    // 5. Dreadnought SGLang-Core Continuous Batching + RadixCache (batch of 8 requests sharing 8-tok prefix)
    {
        let _stage = tracing::info_span!(
            target: "clara_soul::bench",
            "throughput.batch8_radix"
        )
        .entered();
        let mut serving = DreadnoughtServingEngine::new(tiny_model.clone(), 4, 128, 4, 0);
        // Warmup request populating shared 8-token prefix [10..17]
        serving.enqueue(
            vec![10, 11, 12, 13, 14, 15, 16, 17, 1, 2],
            16,
            SamplingConfig::greedy(),
            None,
        );
        let _ = serving.run_to_completion();

        let batch_reqs = 8usize;
        let t0 = Instant::now();
        for r in 0..batch_reqs {
            serving.enqueue(
                vec![10, 11, 12, 13, 14, 15, 16, 17, 20 + r as u32, 30 + r as u32],
                16,
                SamplingConfig::greedy(),
                None,
            );
        }
        let completed = serving.run_to_completion();
        let elapsed_s = t0.elapsed().as_secs_f64();
        let new_toks: usize = completed[1..].iter().map(|r| r.generated_tokens.len()).sum();
        let hits = serving.metrics().prefix_cache_hits;
        rows.push(ThroughputRow {
            name: "dreadnought_sglang_core_batch8_radix".into(),
            samples: batch_reqs,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (new_toks as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!(
                "{:.1} req/s, prefix_hits={hits}",
                (batch_reqs as f64) / elapsed_s.max(1e-9)
            ),
        });
    }

    // 6. Dreadnought EAGLE-3 Speculative Decoding (cold draft vs aligned oracle draft)
    {
        let _stage =
            tracing::info_span!(target: "clara_soul::bench", "throughput.eagle3").entered();
        let spec_cfg = Eagle3Config {
            draft_steps: 4,
            fusion_layers: vec![0, 1, 3],
            temperature: 0.0,
            seed: 7,
        };
        let mut cold = Eagle3DraftHead::new_deterministic(
            tiny_cfg.vocab_size,
            tiny_cfg.hidden_size,
            3,
            999,
        );
        let _ = tiny_engine.generate_speculative(&prompt_6, &gen_32, &mut cold, &spec_cfg);
        let t0 = Instant::now();
        let mut total_tok = 0usize;
        let mut acc_sum = 0.0;
        for _ in 0..n {
            let mut d = Eagle3DraftHead::new_deterministic(
                tiny_cfg.vocab_size,
                tiny_cfg.hidden_size,
                3,
                999,
            );
            let (res, stats) =
                tiny_engine.generate_speculative(&prompt_6, &gen_32, &mut d, &spec_cfg);
            total_tok += res.generated_tokens.len();
            acc_sum += stats.acceptance_rate();
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "dreadnought_eagle3_cold_draft".into(),
            samples: n,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (total_tok as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!("avg_acc={:.1}%", (acc_sum / n as f64) * 100.0),
        });

        #[cfg(any(test, feature = "test-utils"))]
        {
            let t1 = Instant::now();
            let mut total_tok_al = 0usize;
            let mut acc_al = 0.0;
            for _ in 0..n {
                let mut oracle = AlignedBenchOracleDraft {
                    predicted_tokens: _baseline_ref.generated_tokens[1..].to_vec(),
                    vocab_size: tiny_cfg.vocab_size,
                    cursor: 0,
                };
                let (res, stats) =
                    tiny_engine.generate_speculative(&prompt_6, &gen_32, &mut oracle, &spec_cfg);
                total_tok_al += res.generated_tokens.len();
                acc_al += stats.acceptance_rate();
            }
            let elapsed_al = t1.elapsed().as_secs_f64();
            rows.push(ThroughputRow {
                name: "dreadnought_eagle3_aligned_draft".into(),
                samples: n,
                elapsed_ms: elapsed_al * 1000.0,
                primary_rate: (total_tok_al as f64) / elapsed_al.max(1e-9),
                primary_unit: "tokens/s".into(),
                secondary_metric: format!("avg_acc={:.1}%", (acc_al / n as f64) * 100.0),
            });
        }
    }

    // 7. Dreadnought Unified Loop (RadixCache + Rq3Iso + EAGLE-3)
    {
        let _stage =
            tracing::info_span!(target: "clara_soul::bench", "throughput.unified").entered();
        let mut serving = DreadnoughtServingEngine::new_with_rotorquant(
            tiny_model.clone(),
            4,
            128,
            4,
            RotorQuantMode::Rq3Iso,
            777,
            0,
        );
        let spec_cfg = Eagle3Config::default();
        let mut draft = Eagle3DraftHead::new_deterministic(
            tiny_cfg.vocab_size,
            tiny_cfg.hidden_size,
            3,
            999,
        );
        let _ = serving.serve_speculative(
            &[10, 11, 12, 13, 14, 15, 16, 17, 1, 2],
            16,
            None,
            &mut draft,
            &spec_cfg,
        );
        let t0 = Instant::now();
        let mut total_tok = 0usize;
        for i in 0..n {
            let (toks, _, _) = serving.serve_speculative(
                &[10, 11, 12, 13, 14, 15, 16, 17, 20 + (i as u32 % 8), 30],
                16,
                None,
                &mut draft,
                &spec_cfg,
            );
            total_tok += toks.len();
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "dreadnought_unified_radix_rq3iso_eagle3".into(),
            samples: n,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (total_tok as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!(
                "kv_ratio={:.2}x, prefix_hits={}",
                serving.pool_compression_ratio(),
                serving.inner().scheduler().radix().prefix_hits()
            ),
        });
    }

    bench_soul_throughput_stages(n, &tiny_cfg, &tiny_model, &mut rows);

    let not_run = vec![
        NotRunEntry {
            name: "fastembed_bge_small_en_v15_throughput".into(),
            reason: "Local BGE-small-en-v1.5 ONNX artifact and ORT_DYLIB_PATH are not provisioned in this checkout.".into(),
        },
        NotRunEntry {
            name: "rtx_5060_ti_gpu_throughput".into(),
            reason: "nvidia-smi failed NVML driver/library check (NVML 620.73) and no external GGUF GPU model is bundled.".into(),
        },
    ];

    ThroughputReport {
        engine: "Dreadnought + ClaraSoul".into(),
        rows,
        not_run,
    }
}
