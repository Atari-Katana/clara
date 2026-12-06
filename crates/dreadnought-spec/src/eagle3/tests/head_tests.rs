use super::super::math::sample_from_probs;
use super::super::*;

pub(super) struct RingTarget {
    pub(super) kv_len: usize,
    pub(super) vocab: usize,
    pub(super) h: usize,
}

impl SpecTargetBackend for RingTarget {
    fn forward_with_hidden(
        &mut self,
        token_id: u32,
        _pos: usize,
        capture_layers: &[usize],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        self.kv_len += 1;
        let mut logits = vec![-1.0f32; self.vocab];
        logits[((token_id as usize) + 1) % self.vocab] = 5.0;
        let hs = capture_layers.iter().map(|_| vec![0.25f32; self.h]).collect();
        (logits, hs)
    }

    fn kv_len(&self) -> usize {
        self.kv_len
    }

    fn rollback_kv(&mut self, new_len: usize) {
        self.kv_len = new_len;
    }
}

struct FixedDraft {
    tokens: Vec<u32>,
    vocab: usize,
}

impl Eagle3DraftModel for FixedDraft {
    fn propose(
        &mut self,
        _last_token: u32,
        _fused_hidden: &[Vec<f32>],
        _draft_steps: usize,
        _temperature: f32,
    ) -> DraftProposal {
        let draft_probs = self
            .tokens
            .iter()
            .map(|&t| {
                let mut p = vec![0.0f32; self.vocab];
                p[t as usize] = 1.0;
                p
            })
            .collect();
        DraftProposal {
            tokens: self.tokens.clone(),
            draft_probs,
        }
    }
}

#[test]
fn eagle3_draft_head_safetensors_f32_roundtrip_is_bit_exact() {
    let mut orig = Eagle3DraftHead::new_deterministic(32, 16, 3, 77);
    let bytes = orig.to_safetensors_bytes();
    let mut reloaded = Eagle3DraftHead::from_safetensors_bytes(32, 16, 3, &bytes, 77).unwrap();

    let hidden = vec![vec![0.25f32; 16]; 3];
    let p1 = orig.propose(5, &hidden, 4, 0.0);
    let p2 = reloaded.propose(5, &hidden, 4, 0.0);
    assert_eq!(p1.tokens, p2.tokens);
    for (a, b) in p1.draft_probs.iter().zip(p2.draft_probs.iter()) {
        let ba: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
        let bb: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
        assert_eq!(ba, bb);
    }

    // Wrong shape and malformed inputs return Err without panicking
    assert!(Eagle3DraftHead::from_safetensors_bytes(31, 16, 3, &bytes, 77).is_err());
    assert!(Eagle3DraftHead::from_safetensors_bytes(32, 16, 3, &[1, 2, 3], 77).is_err());
}

#[test]
fn eagle3_draft_head_safetensors_f16_tolerance_and_streaming_loop() {
    // Construct a minimal F16 safetensors payload directly
    let vocab = 8usize;
    let h = 4usize;
    let fusion = 2usize;
    let f16_one_bytes = 0x3C00u16.to_le_bytes(); // 1.0 in f16
    let mk_f16 = |len: usize| -> Vec<u8> {
        let mut v = Vec::with_capacity(len * 2);
        for _ in 0..len {
            v.extend_from_slice(&f16_one_bytes);
        }
        v
    };
    let specs = [
        ("embed_tokens.weight", vec![vocab, h], mk_f16(vocab * h)),
        ("fc_fusion.weight", vec![h, fusion * h], mk_f16(h * fusion * h)),
        ("w_gate.weight", vec![h, h], mk_f16(h * h)),
        ("w_up.weight", vec![h, h], mk_f16(h * h)),
        ("w_down.weight", vec![h, h], mk_f16(h * h)),
        ("lm_head.weight", vec![vocab, h], mk_f16(vocab * h)),
    ];
    let mut hdr = String::from("{");
    let mut off = 0usize;
    let mut body = Vec::new();
    for (idx, (name, shape, data)) in specs.iter().enumerate() {
        if idx > 0 {
            hdr.push(',');
        }
        let end = off + data.len();
        hdr.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"F16\",\"shape\":{shape:?},\"data_offsets\":[{off},{end}]}}"
        ));
        off = end;
        body.extend_from_slice(data);
    }
    hdr.push('}');
    let mut buf = Vec::new();
    buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    buf.extend_from_slice(hdr.as_bytes());
    buf.extend_from_slice(&body);

    let mut head = Eagle3DraftHead::from_safetensors_bytes(vocab, h, fusion, &buf, 1).unwrap();
    let proposal = head.propose(0, &[vec![0.5; h], vec![0.5; h]], 2, 0.0);
    assert_eq!(proposal.tokens.len(), 2);

    let cfg = Eagle3Config {
        draft_steps: 2,
        fusion_layers: vec![0, 1],
        temperature: 0.0,
        seed: 42,
    };
    let mut t1 = RingTarget { kv_len: 0, vocab, h };
    let mut d1 = Eagle3DraftHead::new_deterministic(vocab, h, fusion, 9);
    let (g1, _, s1) = run_eagle3_loop(&mut t1, &mut d1, &[1, 2], 6, None, &cfg);

    let mut t2 = RingTarget { kv_len: 0, vocab, h };
    let mut d2 = Eagle3DraftHead::new_deterministic(vocab, h, fusion, 9);
    let mut streamed = Vec::new();
    let (g2, _, s2) = run_eagle3_loop_streaming(
        &mut t2,
        &mut d2,
        &[1, 2],
        6,
        None,
        &cfg,
        &mut |tok, step| streamed.push((step, tok)),
    );

    assert_eq!(g1, g2);
    assert_eq!(s1.total_accepted, s2.total_accepted);
    assert_eq!(streamed.len(), g2.len());
    for (i, &(step, tok)) in streamed.iter().enumerate() {
        assert_eq!(step, i);
        assert_eq!(tok, g2[i]);
    }
}

#[test]
fn eagle3_qwen3_4b_preset_and_bf16_with_vocab_map_metadata_load() {
    let qcfg = Eagle3Config::qwen3_4b_instruct_2507();
    assert_eq!(qcfg.fusion_layers, vec![2, 17, 33]);
    assert_eq!(DEFAULT_TARGET_MODEL_REPO, "Qwen/Qwen3-4B-Instruct-2507");
    assert_eq!(
        DEFAULT_DRAFT_MODEL_REPO,
        "taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3"
    );

    let vocab = 8usize;
    let h = 4usize;
    let fusion = 3usize;
    let bf16_one_bytes = 0x3F80u16.to_le_bytes(); // 1.0 in bf16
    let mk_bf16 = |len: usize| -> Vec<u8> {
        let mut v = Vec::with_capacity(len * 2);
        for _ in 0..len {
            v.extend_from_slice(&bf16_one_bytes);
        }
        v
    };
    let specs = [
        ("embed_tokens.weight", "BF16", vec![vocab, h], mk_bf16(vocab * h)),
        ("fc_fusion.weight", "BF16", vec![h, fusion * h], mk_bf16(h * fusion * h)),
        ("w_gate.weight", "BF16", vec![h, h], mk_bf16(h * h)),
        ("w_up.weight", "BF16", vec![h, h], mk_bf16(h * h)),
        ("w_down.weight", "BF16", vec![h, h], mk_bf16(h * h)),
        ("lm_head.weight", "BF16", vec![vocab, h], mk_bf16(vocab * h)),
        ("d2t", "I64", vec![2], vec![0u8; 16]),
        ("t2d", "BOOL", vec![vocab], vec![1u8; vocab]),
    ];
    let mut hdr = String::from("{");
    let mut off = 0usize;
    let mut body = Vec::new();
    for (idx, (name, dtype, shape, data)) in specs.iter().enumerate() {
        if idx > 0 {
            hdr.push(',');
        }
        let end = off + data.len();
        hdr.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape:?},\"data_offsets\":[{off},{end}]}}"
        ));
        off = end;
        body.extend_from_slice(data);
    }
    hdr.push('}');
    let mut buf = Vec::new();
    buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    buf.extend_from_slice(hdr.as_bytes());
    buf.extend_from_slice(&body);

    let mut head = Eagle3DraftHead::from_safetensors_bytes(vocab, h, fusion, &buf, 1).unwrap();
    let proposal = head.propose(0, &[vec![0.5; h], vec![0.5; h], vec![0.5; h]], 2, 0.0);
    assert_eq!(proposal.tokens.len(), 2);
}

#[test]
fn run_eagle3_loop_handles_draft_steps_zero_without_truncating() {
    let vocab = 16;
    let mut target = RingTarget { kv_len: 0, vocab, h: 4 };
    let mut draft = Eagle3DraftHead::new_deterministic(vocab, 4, 2, 11);
    let cfg = Eagle3Config {
        draft_steps: 0,
        fusion_layers: vec![0, 1],
        temperature: 0.0,
        seed: 1,
    };
    let prompt = [1u32, 2];
    let (out, logits, stats) = run_eagle3_loop(&mut target, &mut draft, &prompt, 6, None, &cfg);
    assert_eq!(out, vec![3, 4, 5, 6, 7, 8]);
    assert_eq!(logits.len(), 6);
    assert_eq!(stats.verify_rounds, 0);
    assert_eq!(target.kv_len(), prompt.len() + out.len() - 1);
}

#[test]
fn run_eagle3_loop_rolls_back_post_eos_kv_and_caps_oversized_proposals() {
    let vocab = 16;
    // Prompt [0, 1] -> first_tok = 2; RingTarget predicts 3, 4, 5, 6...
    // Draft returns 4 tokens [3, 4, 5, 6] even when k=2 or EOS is at 4.
    let prompt = [0u32, 1];
    let mut target = RingTarget { kv_len: 0, vocab, h: 4 };
    let mut draft = FixedDraft {
        tokens: vec![3, 4, 5, 6],
        vocab,
    };
    let cfg = Eagle3Config {
        draft_steps: 4,
        fusion_layers: vec![0],
        temperature: 0.0,
        seed: 1,
    };
    let (out, logits, stats) =
        run_eagle3_loop(&mut target, &mut draft, &prompt, 8, Some(4), &cfg);
    assert_eq!(out, vec![2, 3, 4]);
    assert_eq!(logits.len(), 3);
    assert_eq!(target.kv_len(), prompt.len() + out.len() - 1);
    assert_eq!(stats.total_accepted, 2);

    // Oversized proposal with max_new_tokens=3 (remaining=2 => k=1) must be capped to k=1
    let mut target2 = RingTarget { kv_len: 0, vocab, h: 4 };
    let mut draft2 = FixedDraft {
        tokens: vec![3, 4, 5, 6],
        vocab,
    };
    let (out2, logits2, stats2) =
        run_eagle3_loop(&mut target2, &mut draft2, &prompt, 3, None, &cfg);
    assert_eq!(out2, vec![2, 3, 4]);
    assert_eq!(logits2.len(), 3);
    assert_eq!(stats2.total_drafted, 1);
    assert_eq!(stats2.total_accepted, 1);
    assert_eq!(target2.kv_len(), prompt.len() + out2.len() - 1);
}

#[test]
fn sample_from_probs_and_verify_drafts_never_pick_zero_prob_tokens() {
    // Leading and trailing zeros must never be sampled at u=0.0 or u>=sum
    let probs = [0.0f32, 0.0, 0.7, 0.3, 0.0];
    assert_eq!(sample_from_probs(&probs, 0.0), 2);
    assert_eq!(sample_from_probs(&probs, 0.9999999), 3);
    assert_eq!(sample_from_probs(&probs, 1.0), 3);

    // Residual sampling at u=0.0 skips zero-probability token 0
    let target_logits = vec![
        vec![-1000.0, 0.0, 10.0], // p ~ [0.0, ~0, ~1.0]
        vec![0.0, 0.0, 0.0],
    ];
    let q_draft = vec![vec![0.5, 0.5, 0.0]]; // draft picked tok 0 where p[0] ~ 0
    let mut uniforms = [0.99f32, 0.0].into_iter();
    let mut next_u = || uniforms.next().unwrap_or(0.5);
    let res = verify_drafts(&[0], &q_draft, &target_logits, 1.0, &mut next_u);
    assert_eq!(res.num_accepted, 0);
    assert_eq!(res.bonus_token, 2);

    // Zero q_t with zero p_t must reject rather than accept with alpha=1.0
    let target_zero_p = vec![
        vec![-1e9, 20.0], // p[0] == 0.0 under f32 exp underflow
        vec![0.0, 0.0],
    ];
    let q_zero = vec![vec![0.0, 1.0]];
    let mut u_zero = || 0.0f32;
    let res2 = verify_drafts(&[0], &q_zero, &target_zero_p, 1.0, &mut u_zero);
    assert_eq!(res2.num_accepted, 0);
    assert_eq!(res2.bonus_token, 1);
}

#[test]
fn softmax_handles_empty_non_finite_and_tiny_temperature_without_nan() {
    assert!(softmax(&[], 1.0).is_empty());

    let p_inf = softmax(&[1.0, f32::INFINITY, 2.0, f32::INFINITY, f32::NAN], 0.5);
    assert_eq!(p_inf, vec![0.0, 0.5, 0.0, 0.5, 0.0]);

    let p_neg_inf = softmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY], 1.0);
    assert_eq!(p_neg_inf, vec![0.5, 0.5]);

    let p_neg_inf_nan = softmax(&[f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY], 1.0);
    assert_eq!(p_neg_inf_nan, vec![0.5, 0.0, 0.5]);

    let p_all_nan = softmax(&[f32::NAN, f32::NAN], 1.0);
    assert_eq!(p_all_nan, vec![0.5, 0.5]);

    let p_tiny_zero = softmax(&[-5.0, -2.0, 0.0], 1e-40);
    assert_eq!(p_tiny_zero, vec![0.0, 0.0, 1.0]);

    let p_tiny_neg_inf = softmax(&[f32::NEG_INFINITY, 0.0], 1e-40);
    assert_eq!(p_tiny_neg_inf, vec![0.0, 1.0]);

    let p_extreme_neg = softmax(&[-1e38, -1e37], 1e-5);
    assert_eq!(p_extreme_neg, vec![0.0, 1.0]);
}

#[test]
fn nan_temperature_takes_greedy_path_across_propose_verify_and_loop() {
    let vocab = 8;
    let h = 4;
    let fusion = 2;
    let fused = vec![vec![0.3f32; h]; fusion];

    let mut head_greedy = Eagle3DraftHead::new_deterministic(vocab, h, fusion, 19);
    let mut head_nan = Eagle3DraftHead::new_deterministic(vocab, h, fusion, 19);
    let p_greedy = head_greedy.propose(1, &fused, 3, 0.0);
    let p_nan = head_nan.propose(1, &fused, 3, f32::NAN);
    assert_eq!(p_nan.tokens, p_greedy.tokens);
    assert_eq!(p_nan.draft_probs, p_greedy.draft_probs);

    let target_logits = vec![
        vec![0.0, 5.0, 1.0, 0.0],
        vec![0.0, 0.0, 5.0, 0.0],
        vec![5.0, 0.0, 0.0, 0.0],
    ];
    let draft_probs = vec![vec![0.25; 4]; 2];
    let mut next_u = || panic!("greedy NaN temperature should not draw uniforms");
    let vr = verify_drafts(&[1, 0], &draft_probs, &target_logits, f32::NAN, &mut next_u);
    assert_eq!(vr.accepted_tokens, vec![1]);
    assert_eq!(vr.bonus_token, 2);

    let mut t_greedy = RingTarget { kv_len: 0, vocab, h };
    let mut d_greedy = Eagle3DraftHead::new_deterministic(vocab, h, fusion, 23);
    let cfg_greedy = Eagle3Config {
        draft_steps: 2,
        fusion_layers: vec![0, 1],
        temperature: 0.0,
        seed: 5,
    };
    let (out_greedy, _, _) =
        run_eagle3_loop(&mut t_greedy, &mut d_greedy, &[0, 1], 5, None, &cfg_greedy);

    let mut t_nan = RingTarget { kv_len: 0, vocab, h };
    let mut d_nan = Eagle3DraftHead::new_deterministic(vocab, h, fusion, 23);
    let cfg_nan = Eagle3Config {
        temperature: f32::NAN,
        ..cfg_greedy
    };
    let (out_nan, _, _) = run_eagle3_loop(&mut t_nan, &mut d_nan, &[0, 1], 5, None, &cfg_nan);
    assert_eq!(out_nan, out_greedy);
}
