//! PlanarQuant: block-diagonal 2D Givens rotations (`Rq3Planar`, `Rq4Planar`).

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Computes the deterministic Givens rotation angle for block `pair_idx`.
#[inline]
pub fn pair_angle(seed: u64, pair_idx: usize) -> f32 {
    let h = splitmix64(seed ^ ((pair_idx as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
    let unit = ((h >> 40) as f32) / ((1u32 << 24) as f32);
    unit * std::f32::consts::TAU
}

/// Applies the forward 2D Givens block-diagonal rotation `y = R * x`.
pub fn rotate_forward(input: &[f32], seed: u64, out: &mut [f32]) {
    assert_eq!(input.len(), out.len());
    let pairs = input.len() / 2;
    for i in 0..pairs {
        let theta = pair_angle(seed, i);
        let (sin, cos) = theta.sin_cos();
        let x0 = input[2 * i];
        let x1 = input[2 * i + 1];
        out[2 * i] = x0 * cos - x1 * sin;
        out[2 * i + 1] = x0 * sin + x1 * cos;
    }
    if input.len() % 2 == 1 {
        let last = input.len() - 1;
        out[last] = input[last];
    }
}

/// Applies the inverse 2D Givens block-diagonal rotation `x = R^T * y`.
pub fn rotate_inverse(input: &[f32], seed: u64, out: &mut [f32]) {
    assert_eq!(input.len(), out.len());
    let pairs = input.len() / 2;
    for i in 0..pairs {
        let theta = pair_angle(seed, i);
        let (sin, cos) = theta.sin_cos();
        let y0 = input[2 * i];
        let y1 = input[2 * i + 1];
        out[2 * i] = y0 * cos + y1 * sin;
        out[2 * i + 1] = -y0 * sin + y1 * cos;
    }
    if input.len() % 2 == 1 {
        let last = input.len() - 1;
        out[last] = input[last];
    }
}
