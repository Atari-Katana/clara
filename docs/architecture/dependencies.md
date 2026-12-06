# Dependencies & Crate Boundaries

## Internal Workspace Layering

```
clara-soul (application layer + CLI + binaries)
 ├── dreadnought (unified inference engine, BPE tokenizer, safetensors, serving facade)
 │    ├── dreadnought-core (optional: `dreadnought-sglang-core` — PagedKvPool, RadixCache, Scheduler)
 │    ├── dreadnought-rotorquant (optional: `dreadnought-rotorquant` — 2D Planar & 4D Iso quantization)
 │    └── dreadnought-spec (optional: `dreadnought-spec` — EAGLE-2/3 draft heads & rejection sampling)
```

All four `dreadnought*` crates remain **100% pure Rust `std`-only** with **zero external crates** in `Cargo.toml`.

## Key Architectural Invariants

1. **Feature-gate purity**: `dreadnought` builds cleanly under `--no-default-features`, each individual feature (`dreadnought-sglang-core`, `dreadnought-rotorquant`, `dreadnought-spec`), and `--all-features`.
2. **Single shared scheduling authority**: `clara-soul`'s interactive chat, CoVe claim extraction/QA/revision (`ScheduledVerificationClient`), and background work (`should_background_yield`) coordinate exclusively through `adapter::SharedInferenceScheduler` (`Interactive > Verification > Background`).
3. **CLI stays binary-private**: `crates/clara-soul/src/cli/` is owned by `main.rs` (`mod cli;`) and is not exported from `clara_soul` library API (`lib.rs`).
4. **Native & dynamic boundaries**:
   - `rusqlite` bundles SQLite + FTS5 C sources.
   - `usearch` wraps C++ / SIMD kernels via `cxx`.
   - `fastembed` uses `ort-load-dynamic` so builds succeed even when `libonnxruntime.so` and ONNX model files are absent at runtime (`LexicalOnlyProvider` fallback).
   - `reqwest` uses `native-tls` for OpenAI/llama.cpp/Ollama HTTP inference and Hugging Face downloads.

See [`docs/DEPENDENCY_INVENTORY.md`](../DEPENDENCY_INVENTORY.md) for exact dependency versions and licenses.
