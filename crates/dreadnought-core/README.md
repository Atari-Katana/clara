# `dreadnought-core`

SGLang-inspired, `std`-only pure-Rust serving core providing paged KV memory management, prefix caching, and continuous batching.

## Modules (`crates/dreadnought-core/src/`)

- [`lib.rs`](src/lib.rs) — Crate root exporting `engine`, `kv_cache`, `radix_cache`, `sampler`, and `scheduler`.
- [`engine.rs`](src/engine.rs) — Generic `ServingEngine<P>` step/batch execution over a `ServingModelBackend` and `KvPageCodec`.
- [`kv_cache/`](src/kv_cache/mod.rs) — `PagedKvPool` allocation/ref-counting (`pool.rs`), `SequenceKvState` copy-on-write and fork semantics (`sequence.rs`), and traits (`KvPageCodec`, `PagedLayerAccess`).
- [`radix_cache.rs`](src/radix_cache.rs) — Radix-tree KV prefix matching, lock reference counting, and LRU eviction.
- [`scheduler.rs`](src/scheduler.rs) — Continuous-batching `Scheduler` request queue and slot lifecycle.
- [`sampler.rs`](src/sampler.rs) — Token sampling configuration for serving requests.
