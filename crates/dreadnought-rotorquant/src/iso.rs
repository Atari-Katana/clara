//! IsoQuant: 4D unit-quaternion isoclinic block rotations (`Rq3Iso`, `Rq4Iso`).

use crate::planar;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn normal_pair(seed: u64, tag: u64) -> (f32, f32) {
    let h1 = splitmix64(seed ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let h2 = splitmix64(h1 ^ 0xD6E8_FEB8_6659_FD93);
    let u1 = (((h1 >> 40) as f64) / ((1u32 << 24) as f64)).max(1e-12);
    let u2 = ((h2 >> 40) as f64) / ((1u32 << 24) as f64);
    let r = (-2.0 * u1.ln()).sqrt();
    let theta = std::f64::consts::TAU * u2;
    ((r * theta.cos()) as f32, (r * theta.sin()) as f32)
}

#[inline]
fn unit_quaternion(seed: u64, tag: u64) -> [f32; 4] {
    let (w, a) = normal_pair(seed, tag.wrapping_mul(2));
    let (b, c) = normal_pair(seed, tag.wrapping_mul(2) + 1);
    let norm = (w * w + a * a + b * b + c * c).sqrt();
    if norm <= 1e-12 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        let inv = 1.0 / norm;
        [w * inv, a * inv, b * inv, c * inv]
    }
}

#[inline]
fn quat_mul(p: [f32; 4], q: [f32; 4]) -> [f32; 4] {
    [
        p[0] * q[0] - p[1] * q[1] - p[2] * q[2] - p[3] * q[3],
        p[0] * q[1] + p[1] * q[0] + p[2] * q[3] - p[3] * q[2],
        p[0] * q[2] - p[1] * q[3] + p[2] * q[0] + p[3] * q[1],
        p[0] * q[3] + p[1] * q[2] - p[2] * q[1] + p[3] * q[0],
    ]
}

#[inline]
fn quat_conj(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
fn block_quaternions(seed: u64, block_idx: usize) -> ([f32; 4], [f32; 4]) {
    let q = unit_quaternion(seed, (block_idx as u64) * 2 + 1);
    let p = unit_quaternion(seed, (block_idx as u64) * 2 + 2);
    (q, p)
}

/// Applies the forward 4D isoclinic quaternion block rotation `y = q * x * p`.
pub fn rotate_forward(input: &[f32], seed: u64, out: &mut [f32]) {
    assert_eq!(input.len(), out.len());
    let blocks = input.len() / 4;
    for b in 0..blocks {
        let off = b * 4;
        let (q, p) = block_quaternions(seed, b);
        let x = [input[off], input[off + 1], input[off + 2], input[off + 3]];
        let y = quat_mul(quat_mul(q, x), p);
        out[off..off + 4].copy_from_slice(&y);
    }
    let tail_start = blocks * 4;
    let rem = input.len() - tail_start;
    if rem >= 2 {
        let theta = planar::pair_angle(seed ^ 0xA5A5_5A5A, blocks);
        let (sin, cos) = theta.sin_cos();
        let x0 = input[tail_start];
        let x1 = input[tail_start + 1];
        out[tail_start] = x0 * cos - x1 * sin;
        out[tail_start + 1] = x0 * sin + x1 * cos;
        if rem == 3 {
            out[tail_start + 2] = input[tail_start + 2];
        }
    } else if rem == 1 {
        out[tail_start] = input[tail_start];
    }
}

/// Applies the inverse 4D isoclinic quaternion block rotation `x = q^* * y * p^*`.
pub fn rotate_inverse(input: &[f32], seed: u64, out: &mut [f32]) {
    assert_eq!(input.len(), out.len());
    let blocks = input.len() / 4;
    for b in 0..blocks {
        let off = b * 4;
        let (q, p) = block_quaternions(seed, b);
        let y = [input[off], input[off + 1], input[off + 2], input[off + 3]];
        let x = quat_mul(quat_mul(quat_conj(q), y), quat_conj(p));
        out[off..off + 4].copy_from_slice(&x);
    }
    let tail_start = blocks * 4;
    let rem = input.len() - tail_start;
    if rem >= 2 {
        let theta = planar::pair_angle(seed ^ 0xA5A5_5A5A, blocks);
        let (sin, cos) = theta.sin_cos();
        let y0 = input[tail_start];
        let y1 = input[tail_start + 1];
        out[tail_start] = y0 * cos + y1 * sin;
        out[tail_start + 1] = -y0 * sin + y1 * cos;
        if rem == 3 {
            out[tail_start + 2] = input[tail_start + 2];
        }
    } else if rem == 1 {
        out[tail_start] = input[tail_start];
    }
}
