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
        if cfg.temperature <= 0.0 {
            return argmax(logits);
        }

        let inv_t = 1.0 / cfg.temperature;
        let max_val = logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, |a, b| a.max(b * inv_t));
        let mut indexed: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, (l * inv_t - max_val).exp()))
            .collect();
        let sum: f32 = indexed.iter().map(|&(_, e)| e).sum();
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for (_, p) in &mut indexed {
                *p *= inv;
            }
        }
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
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx as u32
}
