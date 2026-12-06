//! Batched token sampling for `dreadnought-core`.

/// Sampling configuration per request in a continuous batch.
#[derive(Debug, Clone)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl SamplingConfig {
    /// Greedy deterministic decoding.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
        }
    }
}

/// Computes numerically stable softmax probabilities from `logits`.
fn stable_softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }

    let mut max_raw = f32::NEG_INFINITY;
    for &l in logits {
        if !l.is_nan() && l > max_raw {
            max_raw = l;
        }
    }

    if !max_raw.is_finite() {
        let mut probs = vec![0.0f32; logits.len()];
        if max_raw == f32::INFINITY {
            let count = logits.iter().filter(|&&l| l == f32::INFINITY).count();
            if count > 0 {
                let inv = 1.0 / (count as f32);
                for (p, &l) in probs.iter_mut().zip(logits.iter()) {
                    if l == f32::INFINITY {
                        *p = inv;
                    }
                }
            }
        } else {
            // All non-NaN logits are -inf, or all logits are NaN.
            let valid_count = logits.iter().filter(|&&l| !l.is_nan()).count();
            if valid_count > 0 {
                let inv = 1.0 / (valid_count as f32);
                for (p, &l) in probs.iter_mut().zip(logits.iter()) {
                    if !l.is_nan() {
                        *p = inv;
                    }
                }
            } else {
                probs.fill(1.0 / (logits.len() as f32));
            }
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
            // Avoid 0.0 * inf = NaN when temperature is tiny and inv_t_f64 overflows.
            1.0
        } else {
            (((l as f64) - (max_raw as f64)) * inv_t_f64).exp()
        };
        probs_f64.push(e);
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        probs_f64.into_iter().map(|p| (p * inv) as f32).collect()
    } else {
        probs_f64.into_iter().map(|p| p as f32).collect()
    }
}

/// Deterministic SplitMix64-backed sampler for continuous batches.
#[derive(Debug, Clone)]
pub struct BatchSampler {
    state: u64,
}

impl BatchSampler {
    /// Creates a new `BatchSampler` with `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Samples one token from `logits` according to `cfg`.
    pub fn sample_one(&mut self, logits: &[f32], cfg: &SamplingConfig) -> u32 {
        if logits.is_empty() || cfg.temperature.is_nan() || cfg.temperature <= 0.0 {
            return argmax(logits);
        }

        let probs = stable_softmax(logits, cfg.temperature);
        let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

        if cfg.top_k > 0 && cfg.top_k < indexed.len() {
            indexed.truncate(cfg.top_k);
        }
        if cfg.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &(_, p) in &indexed {
                cum += p;
                keep += 1;
                if cum >= cfg.top_p {
                    break;
                }
            }
            indexed.truncate(keep.max(1));
        }

        let total: f32 = indexed.iter().map(|&(_, p)| p).sum();
        let r = self.next_f32() * total;
        let mut acc = 0.0f32;
        for &(idx, p) in &indexed {
            acc += p;
            if r <= acc {
                return idx as u32;
            }
        }
        indexed.last().map(|&(idx, _)| idx as u32).unwrap_or(0)
    }

    /// Samples one token per slice in `logits_batch`.
    pub fn sample_batch(&mut self, logits_batch: &[&[f32]], configs: &[SamplingConfig]) -> Vec<u32> {
        assert_eq!(logits_batch.len(), configs.len());
        logits_batch
            .iter()
            .zip(configs.iter())
            .map(|(logits, cfg)| self.sample_one(logits, cfg))
            .collect()
    }
}

/// Returns the argmax token index.
pub fn argmax(logits: &[f32]) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let mut best_idx = 0usize;
    let mut best_val = logits[0];
    for (idx, &v) in logits.iter().enumerate().skip(1) {
        if (best_val.is_nan() && !v.is_nan()) || v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_handles_empty_ties_and_nan() {
        assert_eq!(argmax(&[]), 0);
        assert_eq!(argmax(&[1.0, 4.0, 4.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NAN, -3.0, -1.0]), 2);
        assert_eq!(argmax(&[f32::NAN, f32::NEG_INFINITY]), 1);
        assert_eq!(argmax(&[f32::NAN, f32::NAN]), 0);
    }

    #[test]
    fn sample_one_handles_nan_inf_and_extreme_temperatures() {
        let mut sampler = BatchSampler::new(42);
        let cfg = SamplingConfig {
            temperature: 0.8,
            top_k: 0,
            top_p: 1.0,
        };

        // Empty logits safely return 0.
        assert_eq!(sampler.sample_one(&[], &cfg), 0);

        // NaN logit must never be selected when finite logits exist.
        for _ in 0..32 {
            let tok = sampler.sample_one(&[f32::NAN, 2.0, -5.0], &cfg);
            assert!(tok == 1 || tok == 2, "must never select NaN token, got {tok}");
        }

        // +inf logit wins over finite logits.
        assert_eq!(sampler.sample_one(&[1.0, f32::INFINITY, 2.0], &cfg), 1);

        // All -inf and all NaN logits remain finite and valid.
        let tok_neg_inf = sampler.sample_one(&[f32::NEG_INFINITY, f32::NEG_INFINITY], &cfg);
        assert!(tok_neg_inf < 2);
        let tok_all_nan = sampler.sample_one(&[f32::NAN, f32::NAN], &cfg);
        assert!(tok_all_nan < 2);

        // NaN temperature falls back to greedy argmax.
        let nan_temp = SamplingConfig {
            temperature: f32::NAN,
            top_k: 0,
            top_p: 1.0,
        };
        assert_eq!(sampler.sample_one(&[0.2, 5.0, 1.0], &nan_temp), 1);

        // Tiny positive temperature overflowing f32 l * inv_t picks max logit cleanly.
        let tiny_temp = SamplingConfig {
            temperature: 1e-40,
            top_k: 0,
            top_p: 1.0,
        };
        assert_eq!(sampler.sample_one(&[0.1, 4.0, 3.5], &tiny_temp), 1);
        assert_eq!(sampler.sample_one(&[-5.0, -2.0, 0.0], &tiny_temp), 2);
        assert_eq!(sampler.sample_one(&[f32::NEG_INFINITY, 0.0], &tiny_temp), 1);

        let small_temp = SamplingConfig {
            temperature: 1e-5,
            top_k: 0,
            top_p: 1.0,
        };
        assert_eq!(sampler.sample_one(&[-1e38, -1e37], &small_temp), 1);

        // Infinite temperature with -inf masked logit must not produce NaN or select masked token.
        let inf_temp = SamplingConfig {
            temperature: f32::INFINITY,
            top_k: 1,
            top_p: 1.0,
        };
        assert_eq!(
            stable_softmax(&[f32::NEG_INFINITY, 0.0], f32::INFINITY),
            vec![0.0, 1.0]
        );
        assert_eq!(sampler.sample_one(&[f32::NEG_INFINITY, 0.0], &inf_temp), 1);
    }

    #[test]
    fn sample_batch_respects_top_k_top_p_and_determinism() {
        let mut s1 = BatchSampler::new(123);
        let mut s2 = BatchSampler::new(123);

        let logits_a = [0.1f32, 4.0, 3.5, -1.0, 0.5];
        let logits_b = [2.0f32, 0.0, 1.0, 5.0, -2.0];
        let cfgs = [
            SamplingConfig {
                temperature: 0.7,
                top_k: 2,
                top_p: 0.9,
            },
            SamplingConfig::greedy(),
        ];

        for _ in 0..16 {
            let out1 = s1.sample_batch(&[&logits_a, &logits_b], &cfgs);
            let out2 = s2.sample_batch(&[&logits_a, &logits_b], &cfgs);
            assert_eq!(out1, out2);
            assert!(out1[0] == 1 || out1[0] == 2);
            assert_eq!(out1[1], 3);
        }
    }
}
