#![cfg(feature = "dreadnought-rotorquant")]

use dreadnought::engine::{compute_perplexity, fnv1a_logits_hash, Engine, GenerationConfig};
use dreadnought::kv::{KvCache, RotorQuantKvCache};
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::sampler::SamplingParams;
use dreadnought_rotorquant::Mode;

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

fn mean_logit_cosine(a: &[Vec<f32>], b: &[Vec<f32>]) -> f64 {
    let sum: f64 = a.iter().zip(b.iter()).map(|(x, y)| cosine_sim(x, y)).sum();
    sum / (a.len() as f64)
}

#[test]
fn dreadnought_rotorquant_planar_vs_fp32_ppl_and_compression() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let engine = Engine::new(model.clone());
    let prompt = [1u32, 5, 12, 3, 27, 8, 19, 44];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 12,
        sampling: SamplingParams::greedy(),
        eos_token_id: None,
    };

    // Baseline FP32 fixed token sequence
    let fp32 = engine.generate(&prompt, &gen_cfg);
    let ppl_fp32 = compute_perplexity(&fp32.step_logits, &fp32.generated_tokens);

    // Evaluate RotorQuant modes on the exact same fixed input sequence (teacher-forced)
    let eval_fixed_sequence = |mode: Mode| -> (Vec<Vec<f32>>, f64) {
        let mut kv = RotorQuantKvCache::new(
            cfg.num_layers,
            cfg.num_kv_heads,
            cfg.head_dim,
            mode,
            777,
        );
        let mut step_logits = Vec::with_capacity(fp32.generated_tokens.len());
        let mut last = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            last = model.forward_token(tok, pos, &mut kv);
        }
        step_logits.push(last);
        for (i, &tok) in fp32.generated_tokens.iter().enumerate() {
            if i + 1 == fp32.generated_tokens.len() {
                break;
            }
            let logits = model.forward_token(tok, prompt.len() + i, &mut kv);
            step_logits.push(logits);
        }
        (step_logits, kv.compression_ratio())
    };

    let (logits_3p, ratio3_p) = eval_fixed_sequence(Mode::Rq3Planar);
    let ppl_rq3_p = compute_perplexity(&logits_3p, &fp32.generated_tokens);
    let cos3_p = mean_logit_cosine(&fp32.step_logits, &logits_3p);

    let (logits_4p, ratio4_p) = eval_fixed_sequence(Mode::Rq4Planar);
    let ppl_rq4_p = compute_perplexity(&logits_4p, &fp32.generated_tokens);
    let cos4_p = mean_logit_cosine(&fp32.step_logits, &logits_4p);

    // Also verify end-to-end Engine::generate_with_rotorquant runs cleanly across all 4 modes
    for mode in [
        Mode::Rq3Planar,
        Mode::Rq4Planar,
        Mode::Rq3Iso,
        Mode::Rq4Iso,
    ] {
        let (ar, ar_ratio) = engine.generate_with_rotorquant(&prompt, &gen_cfg, mode, 777);
        assert_eq!(ar.generated_tokens.len(), 12);
        let min_ratio = match mode {
            Mode::Rq3Planar | Mode::Rq3Iso => 2.5,
            Mode::Rq4Planar | Mode::Rq4Iso => 2.0,
        };
        assert!(
            ar_ratio > min_ratio,
            "expected >{min_ratio}x compression for {mode:?}, got {ar_ratio}"
        );
    }

    eprintln!(
        "Dreadnought RotorQuant Planar | fp32_ppl={ppl_fp32:.4} | rq3_planar: ppl={ppl_rq3_p:.4} delta={:+.4} cos={cos3_p:.5} ratio={ratio3_p:.2}x | rq4_planar: ppl={ppl_rq4_p:.4} delta={:+.4} cos={cos4_p:.5} ratio={ratio4_p:.2}x",
        ppl_rq3_p - ppl_fp32,
        ppl_rq4_p - ppl_fp32,
    );

    assert!(ratio3_p > 2.5, "expected >2.5x compression for rq3_planar, got {ratio3_p}");
    assert!(ratio4_p > 2.0, "expected >2.0x compression for rq4_planar, got {ratio4_p}");
    assert!(cos3_p > 0.94, "rq3_planar logit cosine too low: {cos3_p}");
    assert!(cos4_p > 0.97, "rq4_planar logit cosine too low: {cos4_p}");
    assert!(cos4_p >= cos3_p, "expected rq4_planar >= rq3_planar fidelity");
    assert!(
        (ppl_rq4_p - ppl_fp32).abs() < (ppl_rq3_p - ppl_fp32).abs(),
        "expected smaller PPL delta for rq4_planar than rq3_planar"
    );

    // Evaluate IsoQuant 4D quaternion modes on the same fixed sequence
    let (logits_3i, ratio3_i) = eval_fixed_sequence(Mode::Rq3Iso);
    let ppl_rq3_i = compute_perplexity(&logits_3i, &fp32.generated_tokens);
    let cos3_i = mean_logit_cosine(&fp32.step_logits, &logits_3i);

    let (logits_4i, ratio4_i) = eval_fixed_sequence(Mode::Rq4Iso);
    let ppl_rq4_i = compute_perplexity(&logits_4i, &fp32.generated_tokens);
    let cos4_i = mean_logit_cosine(&fp32.step_logits, &logits_4i);

    eprintln!(
        "Dreadnought RotorQuant Iso    | fp32_ppl={ppl_fp32:.4} | rq3_iso:    ppl={ppl_rq3_i:.4} delta={:+.4} cos={cos3_i:.5} ratio={ratio3_i:.2}x | rq4_iso:    ppl={ppl_rq4_i:.4} delta={:+.4} cos={cos4_i:.5} ratio={ratio4_i:.2}x",
        ppl_rq3_i - ppl_fp32,
        ppl_rq4_i - ppl_fp32,
    );

    assert!(ratio3_i > 2.5);
    assert!(ratio4_i > 2.0);
    assert!(cos3_i > 0.90, "rq3_iso logit cosine too low: {cos3_i}");
    assert!(cos4_i > 0.96, "rq4_iso logit cosine too low: {cos4_i}");
    assert!(cos4_i >= cos3_i);
    assert!(
        (ppl_rq4_i - ppl_fp32).abs() < (ppl_rq3_i - ppl_fp32).abs(),
        "expected smaller PPL delta for rq4_iso than rq3_iso"
    );
}

#[test]
fn dreadnought_rotorquant_truncate_is_exact() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);

    for mode in [
        Mode::Rq3Planar,
        Mode::Rq4Planar,
        Mode::Rq3Iso,
        Mode::Rq4Iso,
    ] {
        let mut kv_a = RotorQuantKvCache::new(
            cfg.num_layers,
            cfg.num_kv_heads,
            cfg.head_dim,
            mode,
            777,
        );
        assert_eq!(kv_a.mode(), mode);
        for (pos, &tok) in [1u32, 5, 12].iter().enumerate() {
            let _ = model.forward_token(tok, pos, &mut kv_a);
        }

        let mut kv_b = RotorQuantKvCache::new(
            cfg.num_layers,
            cfg.num_kv_heads,
            cfg.head_dim,
            mode,
            777,
        );
        for (pos, &tok) in [1u32, 5, 12, 9, 14, 22].iter().enumerate() {
            let _ = model.forward_token(tok, pos, &mut kv_b);
        }
        kv_b.truncate(3);
        assert_eq!(kv_b.seq_len(), 3);

        let logits_a = model.forward_token(7, 3, &mut kv_a);
        let logits_b = model.forward_token(7, 3, &mut kv_b);
        assert_eq!(
            fnv1a_logits_hash(&[logits_a]),
            fnv1a_logits_hash(&[logits_b]),
            "truncate mismatch for mode={mode:?}"
        );

        kv_b.clear();
        assert_eq!(kv_b.seq_len(), 0);
        assert_eq!(kv_b.compression_ratio(), 1.0);
        let mut kv_fresh = RotorQuantKvCache::new(
            cfg.num_layers,
            cfg.num_kv_heads,
            cfg.head_dim,
            mode,
            777,
        );
        let logits_cleared = model.forward_token(1, 0, &mut kv_b);
        let logits_fresh = model.forward_token(1, 0, &mut kv_fresh);
        assert_eq!(
            fnv1a_logits_hash(&[logits_cleared]),
            fnv1a_logits_hash(&[logits_fresh]),
            "clear mismatch for mode={mode:?}"
        );
    }
}
