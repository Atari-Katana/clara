//! Deterministic pure-Rust PRNG utilities for Dreadnought.

/// Deterministic SplitMix64 pseudorandom number generator.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Creates a new generator seeded with `seed`.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the next 64-bit pseudorandom integer.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f32` in `[0.0, 1.0)`.
    pub fn next_f32_unit(&mut self) -> f32 {
        let bits = self.next_u64() >> 40; // 24 bits of precision
        (bits as f32) / ((1u32 << 24) as f32)
    }

    /// Returns a standard-normal `N(0, 1)` sample via Box-Muller transform.
    pub fn next_normal_f32(&mut self) -> f32 {
        let u1 = (self.next_f32_unit() as f64).max(1e-12);
        let u2 = self.next_f32_unit() as f64;
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        (r * theta.cos()) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rng_is_deterministic_and_within_unit_bounds() {
        let mut a = Rng::new(12345);
        let mut b = Rng::new(12345);
        for _ in 0..256 {
            assert_eq!(a.next_u64(), b.next_u64());
            let u = a.next_f32_unit();
            assert_eq!(u, b.next_f32_unit());
            assert!((0.0..1.0).contains(&u), "unit sample out of [0, 1): {u}");
            let z = a.next_normal_f32();
            assert_eq!(z, b.next_normal_f32());
            assert!(z.is_finite(), "normal sample must be finite, got {z}");
        }
    }
}
