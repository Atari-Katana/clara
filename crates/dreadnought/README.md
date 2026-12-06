# `dreadnought`

Pure-Rust, `std`-only LLM inference engine supporting baseline autoregressive decoding and optional SGLang-inspired continuous batching (`dreadnought-sglang-core`), RotorQuant KV-cache compression (`dreadnought-rotorquant`), and EAGLE-2/3 speculative decoding (`dreadnought-spec`).

## Modules (`crates/dreadnought/src/`)

- [`lib.rs`](src/lib.rs) — Public crate facade and optional feature gates (`dreadnought-sglang-core`, `dreadnought-rotorquant`, `dreadnought-spec`).
- [`main.rs`](src/main.rs) — Standalone demo & local Hugging Face inference runner (`./launch.sh dreadnought`).
- [`engine.rs`](src/engine.rs) — Greedy/top-k/top-p autoregressive `Engine`, FNV-1a logits hashing, and optional RotorQuant/EAGLE-3 execution paths.
- [`model/`](src/model/mod.rs) — `TransformerConfig` (`config.rs`), Qwen3/Llama forward pass with RoPE/GQA/QK-norm (`forward.rs`), safetensors weight loading (`weights.rs`), and sharded Hugging Face directory loading (`hf_loader.rs`).
- [`kv.rs`](src/kv.rs) — `KvCache` trait and `DenseKvCache` implementation.
- [`safetensors/`](src/safetensors/mod.rs) — Pure-Rust Safetensors parser/serializer supporting F32, F16, and BF16 (`dtype.rs`, `codec.rs`, `json.rs`).
- [`tokenizer/`](src/tokenizer/mod.rs) — Pure-Rust byte-level BPE tokenizer (`bpe.rs`) and Hugging Face `tokenizer.json` + ChatML loader (`hf_loader.rs`).
- [`sampler.rs`](src/sampler.rs) & [`rng.rs`](src/rng.rs) — Top-k/top-p/temperature sampling and deterministic SplitMix64 PRNG.
- [`serving/`](src/serving/mod.rs) (`#[cfg(feature = "dreadnought-sglang-core")]`) — `DreadnoughtServingEngine`, `PagedKvAdapter` (`kv_adapter.rs`), RotorQuant KV-page codec (`rotorquant.rs`), and unified speculative loop (`speculative.rs`).
