//! `dreadnought-spec`: Pure-Rust EAGLE-2/3 speculative decoding for Dreadnought.

pub mod eagle3;

#[cfg(test)]
mod tests {
    use super::eagle3::{
        softmax, verify_drafts, Eagle3DraftHead, Eagle3DraftModel,
    };

    #[test]
    fn greedy_verify_drafts_all_partial_and_zero_acceptance() {
        let draft_probs = vec![vec![0.25; 4]; 3];
        let target_logits = vec![
            vec![0.0, 5.0, 0.0, 0.0], // argmax = 1
            vec![0.0, 0.0, 5.0, 0.0], // argmax = 2
            vec![0.0, 0.0, 0.0, 5.0], // argmax = 3
            vec![5.0, 0.0, 0.0, 0.0], // bonus = 0
        ];
        let mut dummy = || 0.5;

        // 100% accepted
        let r_all = verify_drafts(&[1, 2, 3], &draft_probs, &target_logits, 0.0, &mut dummy);
        assert_eq!(r_all.accepted_tokens, vec![1, 2, 3]);
        assert_eq!(r_all.bonus_token, 0);
        assert_eq!(r_all.num_accepted, 3);

        // Partial acceptance (first 2 accepted, 3rd rejected -> bonus = 3)
        let r_part = verify_drafts(&[1, 2, 0], &draft_probs, &target_logits, 0.0, &mut dummy);
        assert_eq!(r_part.accepted_tokens, vec![1, 2]);
        assert_eq!(r_part.bonus_token, 3);
        assert_eq!(r_part.num_accepted, 2);

        // 0% acceptance (first rejected -> bonus = 1)
        let r_zero = verify_drafts(&[3, 2, 3], &draft_probs, &target_logits, 0.0, &mut dummy);
        assert!(r_zero.accepted_tokens.is_empty());
        assert_eq!(r_zero.bonus_token, 1);
        assert_eq!(r_zero.num_accepted, 0);
    }

    #[test]
    fn stochastic_rejection_sampling_matches_target_distribution() {
        let target_logits = vec![
            vec![1.2, 0.4, -0.5, 2.0],
            vec![0.0, 0.0, 0.0, 0.0],
        ];
        let p_target = softmax(&target_logits[0], 1.0);
        // Intentionally mismatched draft distribution q
        let q_draft = vec![0.40f32, 0.30, 0.20, 0.10];

        let mut state: u64 = 0xCAFE_BABE_1234_5678;
        let mut next_u = || -> f32 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32) / ((1u32 << 24) as f32)
        };

        let n = 60_000usize;
        let mut counts = [0usize; 4];
        for _ in 0..n {
            // Sample a single draft token from q_draft
            let u = next_u();
            let mut acc = 0.0f32;
            let mut dtok = 3u32;
            for (i, &q) in q_draft.iter().enumerate() {
                acc += q;
                if u <= acc {
                    dtok = i as u32;
                    break;
                }
            }
            let res = verify_drafts(
                &[dtok],
                std::slice::from_ref(&q_draft),
                &target_logits,
                1.0,
                &mut next_u,
            );
            let emitted = if res.num_accepted == 1 {
                res.accepted_tokens[0]
            } else {
                res.bonus_token
            };
            counts[emitted as usize] += 1;
        }

        let max_err = (0..4)
            .map(|i| ((counts[i] as f32) / (n as f32) - p_target[i]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 0.015,
            "rejection sampling distribution drifted from target: max_err={max_err}"
        );
    }

    #[test]
    fn eagle3_draft_head_proposes_valid_tokens_and_probs() {
        let mut head = Eagle3DraftHead::new_deterministic(32, 16, 3, 7);
        let fused = vec![vec![0.1; 16], vec![-0.2; 16], vec![0.3; 16]];
        let prop = head.propose(5, &fused, 4, 0.8);
        assert_eq!(prop.tokens.len(), 4);
        assert_eq!(prop.draft_probs.len(), 4);
        for (&tok, probs) in prop.tokens.iter().zip(prop.draft_probs.iter()) {
            assert!((tok as usize) < 32);
            let sum: f32 = probs.iter().sum();
            assert!((sum - 1.0).abs() < 1e-4);
        }
    }
}
