# Baseline Record & Line-Limit Exclusions

## Starting Baseline State

- **Git HEAD**: `1156c95` (`main`)
- **Pre-existing dirty state preserved**: Uncommitted changes across workspace crates/config plus previously untracked `download.rs` (migrated into [`crates/clara-soul/src/download/`](../../crates/clara-soul/src/download/mod.rs)). No `git reset`, `git checkout --`, commit, or push was performed.
- **Rust toolchain**: `rustc 1.94.1`, `cargo 1.94.1`, `rustfmt 1.8.0-stable`
- **Host hardware**: Linux 7.3.3 x86_64, AMD Ryzen 9 5900X (12C/24T), 31 GiB RAM
- **Baseline artifacts**: Captured in session scratch directory (`bench_baseline_30.json`, `throughput_baseline_30.json`, `diagnostics_baseline.json`, and `clara-soul-baseline` release binary).

## Pre-Existing Environmental Gaps (Recorded Honestly)

- **GPU / NVML**: `nvidia-smi` fails NVML driver/library mismatch on this host; GPU/VRAM benchmarks are disclosed in `not_run` rather than fabricated.
- **ONNX Runtime / BGE model**: Neither `libonnxruntime.so` (`ORT_DYLIB_PATH`) nor local `BGE-small-en-v1.5` ONNX files are provisioned in the repository checkout; diagnostics and retrieval fall back honestly to `LexicalOnlyProvider` (SQLite FTS5) and `HttpEmbeddingProvider`.
- **External sampling profilers**: `perf`, `cargo-flamegraph`, `inferno-flamegraph`, `samply`, and `valgrind` are not installed on this host (`/proc/sys/kernel/perf_event_paranoid == 2`).

## Line-Limit Checker Rules (`check_lines.rs`)

- **Threshold**: Strict physical line count `<= 499` (CRLF/LF normalized; every physical line including blank lines and comments counted).
- **Discovery**: All git-tracked and non-gitignored untracked files under repository root.
- **Default Exclusions** (machine-generated or binary):
  - `Cargo.lock` (Cargo-generated lockfile)
  - Binary files containing NUL bytes (`*.usearch`, images, test fixtures, compiled targets — `target/` is gitignored)
- All `.rs`, `.toml`, `.sh`, and `.md` files (including tests and documentation) remain **in scope** and must stay `<= 499` lines.
