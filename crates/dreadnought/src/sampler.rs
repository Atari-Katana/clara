//! Token sampling primitives (greedy, temperature, top-k, top-p).

use crate::rng::Rng;

/// Sampling parameters controlling token selection.
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

impl SamplingParams {
    /// Returns greedy deterministic sampling (`temperature = 0.0`).
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        }
    }
}

/// Computes numerically stable softmax probabilities from `logits`.
pub fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_raw = logits
        .iter()
        .copied()
        .filter(|l| !l.is_nan())
        .fold(f32::NEG_INFINITY, f32::max);

    if max_raw == f32::INFINITY {
        let mut probs = vec![0.0f32; logits.len()];
        let count = logits.iter().filter(|&&l| l == f32::INFINITY).count();
        let inv = 1.0 / (count as f32);
        for (i, &l) in logits.iter().enumerate() {
            if l == f32::INFINITY {
                probs[i] = inv;
            }
        }
        return probs;
    }

    if max_raw == f32::NEG_INFINITY {
        let mut probs = vec![0.0f32; logits.len()];
        let valid_count = logits.iter().filter(|&&l| !l.is_nan()).count();
        if valid_count > 0 {
            let inv = 1.0 / (valid_count as f32);
            for (i, &l) in logits.iter().enumerate() {
                if !l.is_nan() {
                    probs[i] = inv;
                }
            }
        } else {
            probs.fill(1.0 / (logits.len() as f32));
        }
        return probs;
    }

    let inv_t_f64 = if temperature > 0.0 {
        1.0 / (temperature as f64)
    } else {
        1.0
    };
    let mut probs_f64 = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &l in logits {
        let e = if l.is_nan() || l == f32::NEG_INFINITY {
            0.0
        } else if l == max_raw {
            1.0
        } else {
            (((l as f64) - (max_raw as f64)) * inv_t_f64).exp()
        };
        probs_f64.push(e);
        sum += e;
    }
    let inv = if sum > 0.0 && sum.is_finite() {
        1.0 / sum
    } else {
        0.0
    };
    probs_f64.into_iter().map(|e| (e * inv) as f32).collect()
}

/// Returns the index of the maximum logit (breaking ties by lowest index).
pub fn argmax(logits: &[f32]) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let mut best_idx = 0usize;
    let mut best_val = logits[0];
    for (idx, &val) in logits.iter().enumerate().skip(1) {
        if (best_val.is_nan() && !val.is_nan()) || val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u32
}

/// Stateful sampler holding a deterministic PRNG.
#[derive(Debug, Clone)]
pub struct Sampler {
    rng: Rng,
}

impl Sampler {
    /// Creates a new `Sampler` seeded with `seed`.
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
        }
    }

    /// Samples a token ID given `logits` and `params`.
    pub fn sample(&mut self, logits: &[f32], params: &SamplingParams) -> u32 {
        if logits.is_empty() || params.temperature.is_nan() || params.temperature <= 0.0 {
            return argmax(logits);
        }

        let probs = softmax(logits, params.temperature);
        let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

        if params.top_k > 0 && params.top_k < indexed.len() {
            indexed.truncate(params.top_k);
        }

        if params.top_p < 1.0 {
            let mut cumulative = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &indexed {
                cumulative += p;
                keep += 1;
                if cumulative >= params.top_p {
                    break;
                }
            }
            indexed.truncate(keep.max(1));
        }

        let total: f32 = indexed.iter().map(|&(_, p)| p).sum();
        let r = self.rng.next_f32_unit() * total;
        let mut acc = 0.0f32;
        for &(idx, p) in &indexed {
            acc += p;
            if r <= acc {
                return idx as u32;
            }
        }
        indexed.last().map(|&(idx, _)| idx as u32).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_breaks_ties_by_lowest_index_and_handles_empty() {
        assert_eq!(argmax(&[]), 0);
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NAN, -5.0, -2.0]), 2);
        assert_eq!(argmax(&[f32::NAN, f32::NEG_INFINITY]), 1);
    }

    #[test]
    fn softmax_handles_finite_and_non_finite_logits_without_nan() {
        assert!(softmax(&[], 1.0).is_empty());

        let inf_probs = softmax(&[1.0, f32::INFINITY, 2.0], 1.0);
        assert_eq!(inf_probs, vec![0.0, 1.0, 0.0]);

        let neg_inf_probs = softmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY], 1.0);
        assert_eq!(neg_inf_probs, vec![0.5, 0.5]);

        let nan_probs = softmax(&[f32::NAN, 0.0, 0.0], 1.0);
        assert_eq!(nan_probs[0], 0.0);
        assert!((nan_probs[1] - 0.5).abs() < 1e-6);
        assert!((nan_probs[2] - 0.5).abs() < 1e-6);

        let all_nan = softmax(&[f32::NAN, f32::NAN], 1.0);
        assert!(all_nan.iter().all(|p| p.is_finite()));

        // Zero max logit with tiny temperature (1/T -> +inf) must not turn 0.0 into NaN via 0*inf.
        assert_eq!(softmax(&[-5.0, -2.0, 0.0], 1e-40), vec![0.0, 0.0, 1.0]);
        assert_eq!(
            softmax(&[f32::NEG_INFINITY, 0.0], 1e-40),
            vec![0.0, 1.0]
        );
        // Large negative finite logits whose scaled values underflow f32 must still rank by raw diff.
        assert_eq!(softmax(&[-1e38, -1e37], 1e-5), vec![0.0, 1.0]);
    }

    #[test]
    fn sampler_respects_top_k_top_p_determinism_and_tiny_temperature() {
        let logits = [0.1, 4.0, 3.5, -1.0, 0.5];
        let params = SamplingParams {
            temperature: 0.8,
            top_k: 2,
            top_p: 0.9,
            seed: 42,
        };
        let mut s1 = Sampler::new(params.seed);
        let mut s2 = Sampler::new(params.seed);
        for _ in 0..16 {
            let t1 = s1.sample(&logits, &params);
            let t2 = s2.sample(&logits, &params);
            assert_eq!(t1, t2);
            assert!(t1 == 1 || t1 == 2, "top_k=2 must restrict to {{1, 2}}, got {t1}");
        }

        // Tiny temperature causing l * inv_t overflow must not produce NaN or pick lowest logit.
        let tiny_params = SamplingParams {
            temperature: 1e-40,
            top_k: 0,
            top_p: 1.0,
            seed: 1,
        };
        assert_eq!(s1.sample(&logits, &tiny_params), 1);
        assert_eq!(s1.sample(&[-5.0, -2.0, 0.0], &tiny_params), 2);

        // NaN temperature falls back to greedy argmax, and +inf temperature masks -inf logits cleanly.
        let nan_params = SamplingParams {
            temperature: f32::NAN,
            top_k: 0,
            top_p: 1.0,
            seed: 1,
        };
        assert_eq!(s1.sample(&[0.2, 1.0, 0.9], &nan_params), 1);
        assert_eq!(
            softmax(&[f32::NEG_INFINITY, 0.0], f32::INFINITY),
            vec![0.0, 1.0]
        );
        let inf_params = SamplingParams {
            temperature: f32::INFINITY,
            top_k: 1,
            top_p: 1.0,
            seed: 1,
        };
        assert_eq!(s1.sample(&[f32::NEG_INFINITY, 0.0], &inf_params), 1);
    }
}
