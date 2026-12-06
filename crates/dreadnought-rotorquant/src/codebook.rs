//! Lloyd-Max Gaussian codebooks and tight 3-bit / 4-bit packing.

/// Optimal 3-bit (8-level) symmetric Lloyd-Max centroids for `N(0, 1)`.
pub const CENTERS_3BIT: [f32; 8] = [
    -2.151_992_7,
    -1.343_909_3,
    -0.756_005_3,
    -0.245_094_2,
    0.245_094_2,
    0.756_005_3,
    1.343_909_3,
    2.151_992_7,
];

/// Optimal 4-bit (16-level) symmetric Lloyd-Max centroids for `N(0, 1)`.
pub const CENTERS_4BIT: [f32; 16] = [
    -2.732_589,
    -2.069_015,
    -1.618_049,
    -1.256_154,
    -0.942_337,
    -0.656_758,
    -0.388_049,
    -0.128_397,
    0.128_397,
    0.388_049,
    0.656_758,
    0.942_337,
    1.256_154,
    1.618_049,
    2.069_015,
    2.732_589,
];

/// Returns the nearest centroid index in `centers` (sorted ascending).
#[inline]
pub fn nearest_index(val: f32, centers: &[f32]) -> u8 {
    assert!(!centers.is_empty(), "centers must not be empty");
    assert!(
        centers.len() <= u8::MAX as usize + 1,
        "centers length {} exceeds u8 index range",
        centers.len()
    );
    if val.is_infinite() {
        return if val.is_sign_positive() {
            (centers.len() - 1) as u8
        } else {
            0
        };
    }
    let mut best = 0usize;
    let mut best_dist = (val - centers[0]).abs();
    for (idx, &c) in centers.iter().enumerate().skip(1) {
        let d = (val - c).abs();
        if d < best_dist {
            best_dist = d;
            best = idx;
        }
    }
    best as u8
}

/// Packs 3-bit codes (`0..8`) tightly into `(codes.len() * 3).div_ceil(8)` bytes.
pub fn pack_3bit(codes: &[u8]) -> Vec<u8> {
    let total_bits = codes.len() * 3;
    let mut bytes = vec![0u8; total_bits.div_ceil(8)];
    for (i, &code) in codes.iter().enumerate() {
        let bit_pos = i * 3;
        let byte_idx = bit_pos / 8;
        let bit_off = bit_pos % 8;
        let c = (code & 0x07) as u16;
        let word = c << bit_off;
        bytes[byte_idx] |= (word & 0xFF) as u8;
        if bit_off > 5 {
            bytes[byte_idx + 1] |= (word >> 8) as u8;
        }
    }
    bytes
}

/// Unpacks `dim` 3-bit codes from `bytes`.
pub fn unpack_3bit(bytes: &[u8], dim: usize, out: &mut [u8]) {
    assert_eq!(out.len(), dim);
    let expected_bytes = (dim * 3).div_ceil(8);
    assert!(
        bytes.len() >= expected_bytes,
        "3-bit packed buffer too short: expected at least {expected_bytes} bytes for dim={dim}, got {}",
        bytes.len()
    );
    for (i, dst) in out.iter_mut().enumerate() {
        let bit_pos = i * 3;
        let byte_idx = bit_pos / 8;
        let bit_off = bit_pos % 8;
        let lo = bytes[byte_idx] as u16;
        let hi = if bit_off > 5 {
            bytes[byte_idx + 1] as u16
        } else {
            0
        };
        let word = lo | (hi << 8);
        *dst = ((word >> bit_off) & 0x07) as u8;
    }
}

/// Packs 4-bit codes (`0..16`) tightly into `codes.len().div_ceil(2)` bytes.
pub fn pack_4bit(codes: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0u8; codes.len().div_ceil(2)];
    for (i, &code) in codes.iter().enumerate() {
        let byte_idx = i / 2;
        let c = code & 0x0F;
        if i % 2 == 0 {
            bytes[byte_idx] |= c;
        } else {
            bytes[byte_idx] |= c << 4;
        }
    }
    bytes
}

/// Unpacks `dim` 4-bit codes from `bytes`.
pub fn unpack_4bit(bytes: &[u8], dim: usize, out: &mut [u8]) {
    assert_eq!(out.len(), dim);
    let expected_bytes = dim.div_ceil(2);
    assert!(
        bytes.len() >= expected_bytes,
        "4-bit packed buffer too short: expected at least {expected_bytes} bytes for dim={dim}, got {}",
        bytes.len()
    );
    for (i, dst) in out.iter_mut().enumerate() {
        let b = bytes[i / 2];
        *dst = if i % 2 == 0 { b & 0x0F } else { (b >> 4) & 0x0F };
    }
}

#[inline]
fn packed_len(dim: usize, bits: u8) -> usize {
    match bits {
        3 => (dim * 3).div_ceil(8),
        4 => dim.div_ceil(2),
        _ => panic!("unsupported RotorQuant bit width {bits}; expected 3 or 4"),
    }
}

/// Quantizes `rotated` normalized by RMS `scale` using `bits` (3 or 4), returning `(scale, packed)`.
pub fn quantize_rotated(rotated: &[f32], bits: u8) -> (f32, Vec<u8>) {
    let expected_len = packed_len(rotated.len(), bits);
    let dim = rotated.len();
    if dim == 0 {
        return (0.0, Vec::new());
    }
    let sq_sum: f64 = rotated
        .iter()
        .map(|&v| {
            let x = v as f64;
            x * x
        })
        .sum();
    let rms = (sq_sum / dim as f64).sqrt();
    if !rms.is_finite() {
        return (f32::NAN, vec![0u8; expected_len]);
    }
    if rms <= f32::MIN_POSITIVE as f64 {
        return (0.0, vec![0u8; expected_len]);
    }
    let scale = rms as f32;
    let inv_rms = 1.0 / rms;
    let centers: &[f32] = match bits {
        3 => &CENTERS_3BIT,
        4 => &CENTERS_4BIT,
        _ => unreachable!(),
    };
    let mut codes = Vec::with_capacity(dim);
    for &v in rotated {
        codes.push(nearest_index(((v as f64) * inv_rms) as f32, centers));
    }
    let packed = match bits {
        3 => pack_3bit(&codes),
        4 => pack_4bit(&codes),
        _ => unreachable!(),
    };
    (scale, packed)
}

/// Dequantizes `(scale, packed)` back into `out` (in rotated space).
pub fn dequantize_rotated(scale: f32, packed: &[u8], bits: u8, out: &mut [f32]) {
    let _ = packed_len(out.len(), bits);
    let dim = out.len();
    if dim == 0 {
        return;
    }
    if scale.is_nan() {
        out.fill(f32::NAN);
        return;
    }
    if scale <= f32::MIN_POSITIVE {
        out.fill(0.0);
        return;
    }
    let mut codes = vec![0u8; dim];
    match bits {
        3 => {
            unpack_3bit(packed, dim, &mut codes);
            for (dst, &c) in out.iter_mut().zip(codes.iter()) {
                *dst = CENTERS_3BIT[c as usize] * scale;
            }
        }
        4 => {
            unpack_4bit(packed, dim, &mut codes);
            for (dst, &c) in out.iter_mut().zip(codes.iter()) {
                *dst = CENTERS_4BIT[c as usize] * scale;
            }
        }
        _ => unreachable!(),
    }
}
