# `dreadnought-rotorquant`

Pure-Rust, `std`-only data-oblivious RotorQuant KV-cache quantization (Planar 2D Givens rotations and Isoclinic 4D unit-quaternion rotations at 3-bit and 4-bit widths).

## Modules (`crates/dreadnought-rotorquant/src/`)

- [`lib.rs`](src/lib.rs) — `Mode` (`Rq3Planar`, `Rq4Planar`, `Rq3Iso`, `Rq4Iso`), `QuantizedVector`, and `RotorQuantizer` public API + tests.
- [`planar.rs`](src/planar.rs) — 2D Givens orthogonal block rotation (`rotate_forward`, `rotate_inverse`).
- [`iso.rs`](src/iso.rs) — 4D unit-quaternion isoclinic rotation (`rotate_forward`, `rotate_inverse`).
- [`codebook.rs`](src/codebook.rs) — Symmetrical 3-bit and 4-bit quantization and bit-packing (`quantize_rotated`, `dequantize_packed`).
