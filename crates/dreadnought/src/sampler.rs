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
    let inv_t = if temperature > 0.0 {
        1.0 / temperature
    } else {
        1.0
    };
    let mut max_val = f32::NEG_INFINITY;
    for &l in logits {
        let scaled = l * inv_t;
        if scaled > max_val {
            max_val = scaled;
        }
    }
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum = 0.0f32;
    for &l in logits {
        let e = (l * inv_t - max_val).exp();
        probs.push(e);
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for p in &mut probs {
            *p *= inv;
        }
    }
    probs
}

/// Returns the index of the maximum logit (breaking ties by lowest index).
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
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
        if params.temperature <= 0.0 {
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
