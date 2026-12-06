#[derive(Debug, Clone)]
pub(super) struct SplitMix64(pub(super) u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(super) fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub(super) fn next_normal(&mut self) -> f32 {
        let u1 = (self.next_f32() as f64).max(1e-12);
        let u2 = self.next_f32() as f64;
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        (r * theta.cos()) as f32
    }
}

/// Computes numerically stable softmax probabilities from `logits`.
pub fn softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let mut max_raw = f32::NEG_INFINITY;
    let mut has_non_nan = false;
    for &l in logits {
        if !l.is_nan() {
            has_non_nan = true;
            if l > max_raw {
                max_raw = l;
            }
        }
    }
    if max_raw == f32::INFINITY {
        let count = logits.iter().filter(|&&l| l == f32::INFINITY).count();
        let p = 1.0f32 / (count as f32);
        return logits
            .iter()
            .map(|&l| if l == f32::INFINITY { p } else { 0.0 })
            .collect();
    }
    if max_raw == f32::NEG_INFINITY {
        let count = if has_non_nan {
            logits.iter().filter(|&&l| !l.is_nan()).count()
        } else {
            logits.len()
        };
        let p = 1.0f32 / (count as f32);
        return logits
            .iter()
            .map(|&l| if !has_non_nan || !l.is_nan() { p } else { 0.0 })
            .collect();
    }

    let inv_t_f64 = if temperature > 0.0 {
        1.0f64 / (temperature as f64)
    } else {
        1.0f64
    };
    let max_raw_f64 = max_raw as f64;
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &l in logits {
        let e = if l.is_nan() || l == f32::NEG_INFINITY {
            0.0
        } else if l == max_raw {
            1.0
        } else {
            ((l as f64 - max_raw_f64) * inv_t_f64).exp()
        };
        exps.push(e);
        sum += e;
    }
    let inv = 1.0f64 / sum;
    exps.into_iter().map(|e| (e * inv) as f32).collect()
}

/// Returns the argmax token ID.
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

pub(super) fn sample_from_probs(probs: &[f32], u: f32) -> u32 {
    let mut acc = 0.0f32;
    let mut last_nonzero = None;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = Some(idx as u32);
            acc += p;
            if u < acc {
                return idx as u32;
            }
        }
    }
    last_nonzero.unwrap_or(0)
}

pub(super) fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mut sq_sum = 0.0f32;
    for &v in x {
        sq_sum += v * v;
    }
    let denom = (sq_sum / (x.len() as f32) + eps).sqrt();
    let inv_rms = if denom > 0.0 { 1.0 / denom } else { 0.0 };
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

pub(super) fn apply_rope_neox(
    x: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
) {
    let half = head_dim / 2;
    for head in 0..num_heads {
        let slice = &mut x[head * head_dim..(head + 1) * head_dim];
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = (pos as f32) * freq;
            let (sin, cos) = angle.sin_cos();
            let x0 = slice[i];
            let x1 = slice[i + half];
            slice[i] = x0 * cos - x1 * sin;
            slice[i + half] = x0 * sin + x1 * cos;
        }
    }
}

pub(super) fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    if rows * cols >= 262_144 && rows >= 64 {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 16)
            .min(rows);
        if n_threads > 1 {
            let chunk_rows = rows.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
                    let r_start = chunk_idx * chunk_rows;
                    let w_slice = &w[r_start * cols..(r_start + out_chunk.len()) * cols];
                    s.spawn(move || {
                        for (local_r, out_val) in out_chunk.iter_mut().enumerate() {
                            let row = &w_slice[local_r * cols..(local_r + 1) * cols];
                            let mut acc = 0.0f32;
                            for c in 0..cols {
                                acc += row[c] * x[c];
                            }
                            *out_val = acc;
                        }
                    });
                }
            });
            return;
        }
    }
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}
