# Clara Architecture & Navigation

Clara's codebase is a Cargo workspace consisting of four pure-Rust inference crates (`dreadnought*`) and the application/runtime layer (`clara-soul`), wrapped by [`launch.sh`](../../launch.sh). Every in-scope human-maintained text file is enforced at `<= 499` physical lines via [`check_lines`](../../crates/clara-soul/src/bin/check_lines.rs) (`./launch.sh check-lines`).

## Workspace Map

| Crate | Purpose | Entry |
| --- | --- | --- |
| `dreadnought-core` | Paged KV pool, RadixCache prefix reuse, continuous batching scheduler | [crates/dreadnought-core/README.md](../../crates/dreadnought-core/README.md) |
| `dreadnought-rotorquant` | 2D Planar & 4D Isoclinic 3/4-bit KV-cache compression | [crates/dreadnought-rotorquant/README.md](../../crates/dreadnought-rotorquant/README.md) |
| `dreadnought-spec` | EAGLE-2/3 speculative draft heads and rejection sampling | [crates/dreadnought-spec/README.md](../../crates/dreadnought-spec/README.md) |
| `dreadnought` | Pure-Rust transformer engine, BPE tokenizer, Safetensors loader, serving loop | [crates/dreadnought/README.md](../../crates/dreadnought/README.md) |
| `clara-soul` | 4-layer SQLite+FTS5+USearch memory, ingestion, CoVe, backends, coordinator, CLI | [crates/clara-soul/README.md](../../crates/clara-soul/README.md) |

## Architecture Documents

- [Find a Feature](find-a-feature.md) — Feature -> Subsystem -> Module -> Key Function lookup table.
- [Dependencies & Boundaries](dependencies.md) — Internal crate layering, external crates, and native boundaries.
- [Runtime Workflows](workflows.md) — Turn lifecycle, shared inference scheduling, verification, ingestion daemon, and CLI/launcher flows.
- [Relocation Map](relocation-map.md) — Exact file mapping from pre-refactor monoliths to modular submodules.
- [Feature Preservation Matrix](feature-preservation-matrix.md) — Capabilities, entry points, persisted state, and characterization coverage.
- [Baseline & Exclusions](baseline-and-exclusions.md) — Starting commit, dirty state preserved, environment constraints, and line-checker exclusions.
- [Profiling Guide](../profiling/README.md) — Opt-in tracing, resource telemetry, hotspot findings, and overhead analysis.
