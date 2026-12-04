//! `dreadnought-rotorquant`: Data-oblivious RotorQuant KV-cache compression.

pub mod codebook;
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
                unimplemented!("IsoQuant modes will be added in Step B2");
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
                unimplemented!("IsoQuant modes will be added in Step B2");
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
}
