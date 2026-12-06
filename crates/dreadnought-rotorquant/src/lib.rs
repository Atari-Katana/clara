//! `dreadnought-rotorquant`: Data-oblivious RotorQuant KV-cache compression.

pub mod codebook;
pub mod iso;
pub mod planar;

/// Supported RotorQuant KV-cache compression modes (selected at runtime).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mode {
    /// 3-bit, 2D Givens block-diagonal rotation (fastest).
    Rq3Planar,
    /// 4-bit, 2D Givens block-diagonal rotation.
    Rq4Planar,
    /// 3-bit, 4D unit-quaternion isoclinic rotation (best at 3-bit).
    Rq3Iso,
    /// 4-bit, 4D unit-quaternion isoclinic rotation (best overall).
    Rq4Iso,
}

impl Mode {
    /// Returns the bit width per element (`3` or `4`).
    pub fn bits_per_element(self) -> u8 {
        match self {
            Mode::Rq3Planar | Mode::Rq3Iso => 3,
            Mode::Rq4Planar | Mode::Rq4Iso => 4,
        }
    }

    /// Returns the canonical lowercase mode identifier.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Rq3Planar => "rq3_planar",
            Mode::Rq4Planar => "rq4_planar",
            Mode::Rq3Iso => "rq3_iso",
            Mode::Rq4Iso => "rq4_iso",
        }
    }
}

/// Compressed representation of a single KV head vector.
#[derive(Debug, Clone)]
pub struct QuantizedVector {
    pub mode: Mode,
    pub dim: usize,
    pub scale: f32,
    pub packed: Vec<u8>,
}

impl QuantizedVector {
    /// Total compressed payload bytes (`packed` + `scale` f32).
    pub fn compressed_bytes(&self) -> usize {
        self.packed.len() + std::mem::size_of::<f32>()
    }
}

/// Stateless data-oblivious RotorQuant quantizer/dequantizer.
#[derive(Debug, Clone, Copy)]
pub struct RotorQuantizer {
    mode: Mode,
    seed: u64,
}

impl RotorQuantizer {
    /// Creates a new [`RotorQuantizer`] for `mode` and deterministic rotation `seed`.
    pub fn new(mode: Mode, seed: u64) -> Self {
        Self { mode, seed }
    }

    /// Returns the active [`Mode`].
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Returns the rotation seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Compresses `input` into a [`QuantizedVector`].
    pub fn quantize(&self, input: &[f32]) -> QuantizedVector {
        let mut rotated = vec![0.0f32; input.len()];
        match self.mode {
            Mode::Rq3Planar | Mode::Rq4Planar => {
                planar::rotate_forward(input, self.seed, &mut rotated);
            }
            Mode::Rq3Iso | Mode::Rq4Iso => {
                iso::rotate_forward(input, self.seed, &mut rotated);
            }
        }
        let (scale, packed) = codebook::quantize_rotated(&rotated, self.mode.bits_per_element());
        QuantizedVector {
            mode: self.mode,
            dim: input.len(),
            scale,
            packed,
        }
    }

    /// Decompresses `qv` into `out` (`out.len() == qv.dim`).
    pub fn dequantize(&self, qv: &QuantizedVector, out: &mut [f32]) {
        assert_eq!(out.len(), qv.dim, "dequantize output dimension mismatch");
        let mut rotated = vec![0.0f32; qv.dim];
        codebook::dequantize_rotated(
            qv.scale,
            &qv.packed,
            qv.mode.bits_per_element(),
            &mut rotated,
        );
        match qv.mode {
            Mode::Rq3Planar | Mode::Rq4Planar => {
                planar::rotate_inverse(&rotated, self.seed, out);
            }
            Mode::Rq3Iso | Mode::Rq4Iso => {
                iso::rotate_inverse(&rotated, self.seed, out);
            }
        }
    }

    /// Convenience helper allocating and returning the decompressed `Vec<f32>`.
    pub fn dequantize_vec(&self, qv: &QuantizedVector) -> Vec<f32> {
        let mut out = vec![0.0f32; qv.dim];
        self.dequantize(qv, &mut out);
        out
    }
}

/// Functional helper to quantize `input` with `(mode, seed)`.
pub fn quantize(input: &[f32], mode: Mode, seed: u64) -> QuantizedVector {
    RotorQuantizer::new(mode, seed).quantize(input)
}

/// Functional helper to dequantize `qv` with `seed`.
pub fn dequantize(qv: &QuantizedVector, seed: u64) -> Vec<f32> {
    RotorQuantizer::new(qv.mode, seed).dequantize_vec(qv)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        dot / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    #[test]
    fn planar_givens_orthogonality_and_round_trip() {
        let dim = 16;
        let seed = 0x5EED;
        let mut r = vec![vec![0.0f32; dim]; dim];
        for col in 0..dim {
            let mut e = vec![0.0f32; dim];
            e[col] = 1.0;
            planar::rotate_forward(&e, seed, &mut r[col]);
        }
        // Check R^T R == I
        let mut max_err = 0.0f32;
        for i in 0..dim {
            for j in 0..dim {
                let dot: f32 = (0..dim).map(|k| r[i][k] * r[j][k]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                max_err = max_err.max((dot - expected).abs());
            }
        }
        assert!(max_err < 1e-6, "orthogonality error too large: {max_err}");

        let x: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut y = vec![0.0f32; dim];
        let mut x_rec = vec![0.0f32; dim];
        planar::rotate_forward(&x, seed, &mut y);
        planar::rotate_inverse(&y, seed, &mut x_rec);
        for (a, b) in x.iter().zip(x_rec.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn bit_packing_round_trip_various_dims() {
        for dim in [1usize, 3, 7, 8, 15, 16, 64, 128] {
            let codes3: Vec<u8> = (0..dim).map(|i| ((i * 5 + 1) % 8) as u8).collect();
            let p3 = codebook::pack_3bit(&codes3);
            assert_eq!(p3.len(), (dim * 3).div_ceil(8));
            let mut u3 = vec![0u8; dim];
            codebook::unpack_3bit(&p3, dim, &mut u3);
            assert_eq!(codes3, u3);

            let codes4: Vec<u8> = (0..dim).map(|i| ((i * 7 + 3) % 16) as u8).collect();
            let p4 = codebook::pack_4bit(&codes4);
            assert_eq!(p4.len(), dim.div_ceil(2));
            let mut u4 = vec![0u8; dim];
            codebook::unpack_4bit(&p4, dim, &mut u4);
            assert_eq!(codes4, u4);
        }
    }

    #[test]
    fn planar_quantize_fidelity_and_zero_vector() {
        let zeros = vec![0.0f32; 64];
        let qz = quantize(&zeros, Mode::Rq3Planar, 99);
        assert_eq!(dequantize(&qz, 99), zeros);

        let x: Vec<f32> = (0..64)
            .map(|i| ((i as f32 * 0.73).sin() + (i as f32 * 1.19).cos()) * 0.7)
            .collect();
        let q3 = quantize(&x, Mode::Rq3Planar, 99);
        let q4 = quantize(&x, Mode::Rq4Planar, 99);
        let d3 = dequantize(&q3, 99);
        let d4 = dequantize(&q4, 99);

        let sim3 = cosine_sim(&x, &d3);
        let sim4 = cosine_sim(&x, &d4);
        assert!(sim3 > 0.96, "Rq3Planar cosine too low: {sim3}");
        assert!(sim4 > 0.99, "Rq4Planar cosine too low: {sim4}");
        assert!(sim4 > sim3);
        assert!(q3.compressed_bytes() < q4.compressed_bytes());
    }

    #[test]
    fn iso_quaternion_orthogonality_and_round_trip() {
        for dim in [5usize, 6, 7, 16, 64] {
            let seed = 0x150_90A4;
            let mut r = vec![vec![0.0f32; dim]; dim];
            for col in 0..dim {
                let mut e = vec![0.0f32; dim];
                e[col] = 1.0;
                iso::rotate_forward(&e, seed, &mut r[col]);
            }
            let mut max_err = 0.0f32;
            for i in 0..dim {
                for j in 0..dim {
                    let dot: f32 = (0..dim).map(|k| r[i][k] * r[j][k]).sum();
                    let expected = if i == j { 1.0 } else { 0.0 };
                    max_err = max_err.max((dot - expected).abs());
                }
            }
            assert!(max_err < 1e-5, "SO(4) orthogonality error for dim={dim}: {max_err}");

            let x: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.41).cos()).collect();
            let mut y = vec![0.0f32; dim];
            let mut x_rec = vec![0.0f32; dim];
            iso::rotate_forward(&x, seed, &mut y);
            iso::rotate_inverse(&y, seed, &mut x_rec);
            for (a, b) in x.iter().zip(x_rec.iter()) {
                assert!((a - b).abs() < 1e-5, "round-trip mismatch dim={dim}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn iso_quantize_fidelity_and_outlier_spreading() {
        // Spiky outlier vector: 4D quaternion mixing spreads energy across 4 coordinates vs 2
        let mut spiky = vec![0.05f32; 64];
        for i in (0..64).step_by(4) {
            spiky[i] = 5.0;
        }
        let d_planar = dequantize(&quantize(&spiky, Mode::Rq3Planar, 99), 99);
        let d_iso3 = dequantize(&quantize(&spiky, Mode::Rq3Iso, 99), 99);
        let d_iso4 = dequantize(&quantize(&spiky, Mode::Rq4Iso, 99), 99);

        let sim_p3 = cosine_sim(&spiky, &d_planar);
        let sim_i3 = cosine_sim(&spiky, &d_iso3);
        let sim_i4 = cosine_sim(&spiky, &d_iso4);
        assert!(sim_i3 > sim_p3, "expected Rq3Iso ({sim_i3}) > Rq3Planar ({sim_p3}) on spiky input");
        assert!(sim_i4 > sim_i3);
        assert!(sim_i4 > 0.99);
    }

    #[test]
    fn quantize_large_and_small_magnitudes_without_overflow_or_zeroing() {
        let base: Vec<f32> = (0..64)
            .map(|i| (i as f32 * 0.61).sin() + (i as f32 * 1.13).cos() * 0.5)
            .collect();

        for scale_factor in [1e20f32, 1e-15f32] {
            let scaled: Vec<f32> = base.iter().map(|&v| v * scale_factor).collect();
            for mode in [
                Mode::Rq3Planar,
                Mode::Rq4Planar,
                Mode::Rq3Iso,
                Mode::Rq4Iso,
            ] {
                let qv = quantize(&scaled, mode, 0xCAFE);
                assert!(
                    qv.scale.is_finite() && qv.scale > 0.0,
                    "unexpected scale {} for mode={mode:?} factor={scale_factor:e}",
                    qv.scale
                );
                let rec = dequantize(&qv, 0xCAFE);
                assert!(rec.iter().all(|v| v.is_finite()));
                // Compare cosine similarity in normalized space to avoid f32 dot overflow at 1e20.
                let norm_in: Vec<f32> = scaled.iter().map(|&v| v / scale_factor).collect();
                let norm_rec: Vec<f32> = rec.iter().map(|&v| v / scale_factor).collect();
                let sim = cosine_sim(&norm_in, &norm_rec);
                assert!(
                    sim > 0.94,
                    "cosine too low ({sim}) for mode={mode:?} factor={scale_factor:e}"
                );
            }
        }

        // Non-finite inputs propagate NaN rather than flipping +Inf to -Inf.
        let with_inf = [f32::INFINITY, 1.0, 2.0, 3.0];
        let (s_inf, p_inf) = codebook::quantize_rotated(&with_inf, 3);
        assert!(s_inf.is_nan());
        let mut out_inf = [0.0f32; 4];
        codebook::dequantize_rotated(s_inf, &p_inf, 3, &mut out_inf);
        assert!(out_inf.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn boundary_dims_rotations_and_quantizer_round_trip() {
        let all_modes = [
            Mode::Rq3Planar,
            Mode::Rq4Planar,
            Mode::Rq3Iso,
            Mode::Rq4Iso,
        ];
        assert_eq!(Mode::Rq3Planar.name(), "rq3_planar");
        assert_eq!(Mode::Rq4Planar.name(), "rq4_planar");
        assert_eq!(Mode::Rq3Iso.name(), "rq3_iso");
        assert_eq!(Mode::Rq4Iso.name(), "rq4_iso");
        assert_eq!(Mode::Rq3Planar.bits_per_element(), 3);
        assert_eq!(Mode::Rq4Planar.bits_per_element(), 4);
        assert_eq!(Mode::Rq3Iso.bits_per_element(), 3);
        assert_eq!(Mode::Rq4Iso.bits_per_element(), 4);

        for dim in [0usize, 1, 2, 3, 4] {
            let x: Vec<f32> = (0..dim).map(|i| (i as f32 + 1.0) * 0.5).collect();
            let mut y = vec![0.0f32; dim];
            let mut x_rec = vec![0.0f32; dim];

            planar::rotate_forward(&x, 123, &mut y);
            planar::rotate_inverse(&y, 123, &mut x_rec);
            for (a, b) in x.iter().zip(x_rec.iter()) {
                assert!((a - b).abs() < 1e-6);
            }

            iso::rotate_forward(&x, 123, &mut y);
            iso::rotate_inverse(&y, 123, &mut x_rec);
            for (a, b) in x.iter().zip(x_rec.iter()) {
                assert!((a - b).abs() < 1e-5);
            }

            for mode in all_modes {
                let rq = RotorQuantizer::new(mode, 123);
                assert_eq!(rq.mode(), mode);
                assert_eq!(rq.seed(), 123);
                let qv = rq.quantize(&x);
                assert_eq!(qv.dim, dim);
                let dec = rq.dequantize_vec(&qv);
                assert_eq!(dec.len(), dim);
                assert!(dec.iter().all(|v| v.is_finite()));
                if dim > 0 {
                    assert!(cosine_sim(&x, &dec) > 0.85, "dim={dim} mode={mode:?}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "unsupported RotorQuant bit width")]
    fn quantize_rotated_rejects_invalid_bits() {
        let _ = codebook::quantize_rotated(&[1.0, 2.0, 3.0, 4.0], 5);
    }

    #[test]
    #[should_panic(expected = "unsupported RotorQuant bit width")]
    fn dequantize_rotated_rejects_invalid_bits() {
        let mut out = [0.0f32; 4];
        codebook::dequantize_rotated(1.0, &[0u8; 2], 0, &mut out);
    }

    #[test]
    #[should_panic(expected = "3-bit packed buffer too short")]
    fn unpack_3bit_rejects_truncated_buffer() {
        let mut out = [0u8; 4];
        codebook::unpack_3bit(&[0u8; 1], 4, &mut out);
    }

    #[test]
    #[should_panic(expected = "4-bit packed buffer too short")]
    fn unpack_4bit_rejects_truncated_buffer() {
        let mut out = [0u8; 4];
        codebook::unpack_4bit(&[0u8; 1], 4, &mut out);
    }

    #[test]
    #[should_panic(expected = "centers must not be empty")]
    fn nearest_index_rejects_empty_centers() {
        let _ = codebook::nearest_index(0.0, &[]);
    }

    #[test]
    fn nearest_index_handles_infinities() {
        assert_eq!(
            codebook::nearest_index(f32::INFINITY, &codebook::CENTERS_3BIT),
            (codebook::CENTERS_3BIT.len() - 1) as u8
        );
        assert_eq!(
            codebook::nearest_index(f32::NEG_INFINITY, &codebook::CENTERS_3BIT),
            0
        );
    }
}
