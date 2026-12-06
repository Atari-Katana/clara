use super::math::{argmax, sample_from_probs, softmax, SplitMix64};
use super::types::{Eagle3Config, Eagle3DraftModel, SpecTargetBackend, SpeculativeStats, VerifyResult};

/// Verifies `draft_tokens` against `target_logits` using exact greedy or speculative rejection sampling.
///
/// Expects `target_logits.len() == draft_tokens.len() + 1` and `draft_probs.len() == draft_tokens.len()`.
pub fn verify_drafts(
    draft_tokens: &[u32],
    draft_probs: &[Vec<f32>],
    target_logits: &[Vec<f32>],
    temperature: f32,
    next_uniform: &mut impl FnMut() -> f32,
) -> VerifyResult {
    let k = draft_tokens.len();
    assert_eq!(draft_probs.len(), k, "draft_probs length mismatch");
    assert_eq!(
        target_logits.len(),
        k + 1,
        "target_logits must have draft_tokens.len() + 1 entries"
    );

    let mut accepted_tokens = Vec::with_capacity(k);

    if temperature.is_nan() || temperature <= 0.0 {
        for (i, &draft_tok) in draft_tokens.iter().enumerate() {
            let target_tok = argmax(&target_logits[i]);
            if draft_tok == target_tok {
                accepted_tokens.push(draft_tok);
            } else {
                return VerifyResult {
                    num_accepted: accepted_tokens.len(),
                    accepted_tokens,
                    bonus_token: target_tok,
                    num_drafted: k,
                };
            }
        }
        let bonus_token = argmax(&target_logits[k]);
        return VerifyResult {
            num_accepted: k,
            accepted_tokens,
            bonus_token,
            num_drafted: k,
        };
    }

    for i in 0..k {
        let p = softmax(&target_logits[i], temperature);
        let q = &draft_probs[i];
        assert_eq!(q.len(), p.len(), "draft_probs[{i}] vocab length mismatch");
        let tok_idx = draft_tokens[i] as usize;
        assert!(
            tok_idx < p.len(),
            "draft token {tok_idx} out of vocab range {}",
            p.len()
        );
        let q_t = q[tok_idx];
        let alpha = if q_t <= 0.0 {
            if p[tok_idx] > 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            (p[tok_idx] / q_t).min(1.0)
        };
        let u = next_uniform();
        if u < alpha {
            accepted_tokens.push(draft_tokens[i]);
        } else {
            let mut residual = vec![0.0f32; p.len()];
            let mut res_sum = 0.0f32;
            for v in 0..p.len() {
                let r = (p[v] - q[v]).max(0.0);
                residual[v] = r;
                res_sum += r;
            }
            let bonus_token = if res_sum > 1e-12 {
                let inv = 1.0 / res_sum;
                for r in &mut residual {
                    *r *= inv;
                }
                sample_from_probs(&residual, next_uniform())
            } else {
                sample_from_probs(&p, next_uniform())
            };
            return VerifyResult {
                num_accepted: accepted_tokens.len(),
                accepted_tokens,
                bonus_token,
                num_drafted: k,
            };
        }
    }

    let final_p = softmax(&target_logits[k], temperature);
    let bonus_token = sample_from_probs(&final_p, next_uniform());
    VerifyResult {
        num_accepted: k,
        accepted_tokens,
        bonus_token,
        num_drafted: k,
    }
}

/// Runs the EAGLE-3 draft-verify speculative decoding loop with exact KV rollback.
///
/// Feeds `prompt` starting at `target.kv_len()` (allowing pre-populated prefix caches),
/// then iteratively proposes `draft_steps` tokens, verifies them in one round, and rolls back
/// rejected KV entries via `target.rollback_kv`.
pub fn run_eagle3_loop<T: SpecTargetBackend, D: Eagle3DraftModel>(
    target: &mut T,
    draft: &mut D,
    prompt: &[u32],
    max_new_tokens: usize,
    eos_token_id: Option<u32>,
    config: &Eagle3Config,
) -> (Vec<u32>, Vec<Vec<f32>>, SpeculativeStats) {
    run_eagle3_loop_streaming(
        target,
        draft,
        prompt,
        max_new_tokens,
        eos_token_id,
        config,
        &mut |_, _| {},
    )
}

/// Runs the EAGLE-3 draft-verify speculative decoding loop with exact KV rollback, invoking
/// `on_token(token_id, step)` as each verified/committed token is accepted (starting with
/// step `0` immediately after prefill for accurate TTFT measurement).
pub fn run_eagle3_loop_streaming<T: SpecTargetBackend, D: Eagle3DraftModel>(
    target: &mut T,
    draft: &mut D,
    prompt: &[u32],
    max_new_tokens: usize,
    eos_token_id: Option<u32>,
    config: &Eagle3Config,
    on_token: &mut (impl FnMut(u32, usize) + ?Sized),
) -> (Vec<u32>, Vec<Vec<f32>>, SpeculativeStats) {
    assert!(!prompt.is_empty(), "prompt must be non-empty");
    let mut rng = SplitMix64(config.seed);
    let mut stats = SpeculativeStats::default();

    if max_new_tokens == 0 {
        return (Vec::new(), Vec::new(), stats);
    }

    let mut pos = target.kv_len();
    let mut first_logits = Vec::new();
    let mut last_hidden = Vec::new();
    for (idx, &tok) in prompt.iter().enumerate() {
        let capture = if idx + 1 == prompt.len() {
            config.fusion_layers.as_slice()
        } else {
            &[]
        };
        let (logits, hidden) = target.forward_with_hidden(tok, pos, capture);
        pos += 1;
        if idx + 1 == prompt.len() {
            first_logits = logits;
            last_hidden = hidden;
        }
    }

    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut step_logits = Vec::with_capacity(max_new_tokens);

    let first_tok = if config.temperature.is_nan() || config.temperature <= 0.0 {
        argmax(&first_logits)
    } else {
        let p = softmax(&first_logits, config.temperature);
        sample_from_probs(&p, rng.next_f32())
    };
    step_logits.push(first_logits);
    generated.push(first_tok);
    on_token(first_tok, 0);
    if eos_token_id == Some(first_tok) || generated.len() >= max_new_tokens {
        return (generated, step_logits, stats);
    }

    let mut last_token = first_tok;

    while generated.len() < max_new_tokens {
        let base_len = target.kv_len();
        let remaining = max_new_tokens - generated.len();
        let k = config.draft_steps.min(remaining.saturating_sub(1));

        if k == 0 {
            let (logits, _) = target.forward_with_hidden(last_token, base_len, &[]);
            let tok = if config.temperature.is_nan() || config.temperature <= 0.0 {
                argmax(&logits)
            } else {
                let p = softmax(&logits, config.temperature);
                sample_from_probs(&p, rng.next_f32())
            };
            let step_idx = generated.len();
            step_logits.push(logits);
            generated.push(tok);
            on_token(tok, step_idx);
            if eos_token_id == Some(tok) || generated.len() >= max_new_tokens {
                break;
            }
            last_token = tok;
            continue;
        }

        let proposal = draft.propose(last_token, &last_hidden, k, config.temperature);
        assert_eq!(
            proposal.tokens.len(),
            proposal.draft_probs.len(),
            "draft_probs length mismatch"
        );
        let draft_len = proposal.tokens.len().min(k);
        let draft_tokens = &proposal.tokens[..draft_len];
        let draft_probs = &proposal.draft_probs[..draft_len];

        let mut target_logits = Vec::with_capacity(draft_len + 1);
        let mut step_hiddens = Vec::with_capacity(draft_len + 1);

        let (l0, h0) =
            target.forward_with_hidden(last_token, base_len, &config.fusion_layers);
        target_logits.push(l0);
        step_hiddens.push(h0);

        for (i, &dtok) in draft_tokens.iter().enumerate() {
            let (li, hi) = target.forward_with_hidden(
                dtok,
                base_len + 1 + i,
                &config.fusion_layers,
            );
            target_logits.push(li);
            step_hiddens.push(hi);
        }

        let res = verify_drafts(
            draft_tokens,
            draft_probs,
            &target_logits,
            config.temperature,
            &mut || rng.next_f32(),
        );

        stats.total_drafted += res.num_drafted;
        stats.verify_rounds += 1;

        for (i, &tok) in res.accepted_tokens.iter().enumerate().take(res.num_accepted) {
            let step_idx = generated.len();
            step_logits.push(target_logits[i].clone());
            generated.push(tok);
            on_token(tok, step_idx);
            if eos_token_id == Some(tok) || generated.len() >= max_new_tokens {
                target.rollback_kv(base_len + 1 + i);
                stats.total_accepted += i + 1;
                return (generated, step_logits, stats);
            }
        }

        target.rollback_kv(base_len + 1 + res.num_accepted);
        stats.total_accepted += res.num_accepted;

        let bonus_step_idx = generated.len();
        step_logits.push(target_logits[res.num_accepted].clone());
        generated.push(res.bonus_token);
        on_token(res.bonus_token, bonus_step_idx);
        if eos_token_id == Some(res.bonus_token) || generated.len() >= max_new_tokens {
            return (generated, step_logits, stats);
        }

        last_token = res.bonus_token;
        last_hidden = step_hiddens[res.num_accepted].clone();
    }

    (generated, step_logits, stats)
}
