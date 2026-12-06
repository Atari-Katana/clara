# `dreadnought-spec`

Pure-Rust, `std`-only EAGLE-2/3 speculative decoding draft and verification engine for Dreadnought.

## Modules (`crates/dreadnought-spec/src/`)

- [`lib.rs`](src/lib.rs) — Crate entrypoint exporting [`eagle3`](src/eagle3/mod.rs) and unit tests.
- [`eagle3/mod.rs`](src/eagle3/mod.rs) — Public speculative decoding facade and re-exports.
- [`eagle3/types.rs`](src/eagle3/types.rs) — `Eagle3Config`, `DraftProposal`, `SpecVerifyResult`, `SpecStats`, and `Eagle3DraftModel` trait.
- [`eagle3/verify.rs`](src/eagle3/verify.rs) — Lossless greedy and stochastic rejection sampling (`verify_drafts`, `softmax`).
- [`eagle3/draft_head.rs`](src/eagle3/draft_head.rs) — Compact single-layer `Eagle3DraftHead` with deterministic init and safetensors loading.
- [`eagle3/hf_config.rs`](src/eagle3/hf_config.rs) & [`eagle3/hf_draft.rs`](src/eagle3/hf_draft.rs) — Hugging Face `Eagle3HfConfig` and full `Eagle3HfDraftModel` (shared target embeddings, `d2t`/`t2d` vocabulary mapping).
- [`eagle3/st_codec.rs`](src/eagle3/st_codec.rs), [`eagle3/st_json.rs`](src/eagle3/st_json.rs), & [`eagle3/math.rs`](src/eagle3/math.rs) — Minimal embedded Safetensors/JSON/math helpers keeping the crate zero-dependency.
