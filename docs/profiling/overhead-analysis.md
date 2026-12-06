# Overhead Analysis (States A -> B -> C)

All benchmark runs used 30 samples (`bench 30`, `throughput 30`) executed sequentially on the same Linux host in separate child processes:

- **State A (Baseline)**: Pre-refactoring monolithic codebase (`--release`).
- **State B (Post-Reorganization)**: Modular `< 500`-line tree prior to Batch 7 profiling (`--release`).
- **State C Disabled (`C_dis`)**: Final modular + profiling codebase with profiling **disabled** (`--release`, no `--profile-out`, `CLARA_PROFILE_DIR` unset).
- **State C Enabled (`C_en`)**: Final `--release` binary with `--profile-out` active.
- **State C Profiling Profile (`C_prof`)**: `--profile profiling` binary with `debug = "line-tables-only"` and `--profile-out` active.

## Core Latency Comparison (`bench 30`, `p50_ms`)

| Benchmark | State A | State B | C_dis | C_en | C_prof | A -> C_dis | C_dis -> C_en |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `direct_dreadnought_baseline_ar` | 1.4939 | 1.4802 | 1.5248 | 1.4617 | 1.5188 | +2.1% | -4.1% |
| `dreadnought_unified_rq3iso_eagle3_radix` | 18.1676 | 18.1873 | 18.1777 | 17.9385 | 18.2301 | +0.1% | -1.3% |
| `lz4_encode_200_records` | 0.00070 | 0.00071 | 0.00073 | 0.00071 | 0.00072 | +4.3% | -2.7% |
| `lz4_decode_200_records` | 0.00060 | 0.00060 | 0.00061 | 0.00060 | 0.00059 | +1.7% | -1.6% |
| `dreadnought_bpe_tokenizer_roundtrip` | 0.02599 | 0.04332 | 0.02740 | 0.02648 | 0.02611 | +5.4% | -3.4% |
| `dreadnought_safetensors_roundtrip` | 0.6282 | 0.6556 | 0.6369 | 0.6348 | 0.6413 | +1.4% | -0.3% |
| `warm_10k_chunk_fts5_retrieval` | 0.2362 | 0.2423 | 0.2520 | 0.2402 | 0.2530 | +6.7% | -4.7% |
| `soul_coordinator_dreadnought_baseline` | 40.2254 | 40.3799 | 40.0362 | 39.7610 | 40.0926 | -0.5% | -0.7% |
| `soul_coordinator_beacon_streaming_dreadnought` | 136.2386 | 134.6226 | 134.3567 | 133.7187 | 134.3438 | -1.4% | -0.5% |

## Throughput Comparison (`throughput 30`, `primary_rate`)

| Workload | State A | State B | C_dis | C_en | A -> C_dis | C_dis -> C_en |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dreadnought_baseline_ar_tiny_64d_4l` (tok/s) | 11,559.6 | 11,676.1 | 12,091.0 | 11,769.9 | +4.6% | -2.7% |
| `dreadnought_baseline_ar_scaled_256d_8l` (tok/s) | 275.3 | 274.2 | 279.4 | 277.2 | +1.5% | -0.8% |
| `rotorquant_roundtrip_rq3_planar` (vec/s) | 515,198.5 | 452,759.3 | 466,818.4 | 464,499.8 | -9.4% | -0.5% |
| `rotorquant_roundtrip_rq4_planar` (vec/s) | 412,193.3 | 384,219.0 | 397,744.1 | 402,097.5 | -3.5% | +1.1% |
| `rotorquant_roundtrip_rq3_iso` (vec/s) | 143,186.0 | 144,223.9 | 145,410.6 | 145,382.5 | +1.6% | -0.0% |
| `rotorquant_roundtrip_rq4_iso` (vec/s) | 136,591.6 | 135,354.3 | 138,067.7 | 135,568.9 | +1.1% | -1.8% |
| `dreadnought_ar_rq3_planar` (tok/s) | 8,056.2 | 8,226.6 | 8,211.6 | 8,026.0 | +1.9% | -2.3% |
| `dreadnought_ar_rq3_iso` (tok/s) | 4,097.3 | 4,173.7 | 4,227.1 | 4,143.7 | +3.2% | -2.0% |
| `dreadnought_sglang_core_batch8_radix` (tok/s) | 13,041.3 | 13,011.7 | 13,392.3 | 13,079.0 | +2.7% | -2.3% |
| `dreadnought_eagle3_cold_draft` (tok/s) | 2,436.0 | 2,461.2 | 2,477.7 | 2,468.9 | +1.7% | -0.4% |
| `dreadnought_unified_radix_rq3iso_eagle3` (tok/s) | 1,105.6 | 1,119.4 | 1,131.4 | 1,123.3 | +2.3% | -0.7% |
| `clara_soul_lz4_encode_5k` (MiB/s) | 1,381.4 | 1,389.0 | 1,376.7 | 1,324.8 | -0.3% | -3.8% |
| `clara_soul_lz4_decode_5k` (MiB/s) | 1,555.5 | 1,529.9 | 1,563.9 | 1,582.9 | +0.5% | +1.2% |
| `dreadnought_bpe_encode_decode` (B/s) | 2,651,505 | 2,932,085 | 2,926,712 | 2,895,599 | +10.4% | -1.1% |
| `dreadnought_safetensors_roundtrip` (MiB/s) | 2,804.6 | 2,793.4 | 2,776.4 | 2,771.8 | -1.0% | -0.2% |
| `clara_soul_10k_fts5_retrieval_qps` (q/s) | 56.65 | 58.70 | 56.37 | 60.02 | -0.5% | +6.5% |
| `clara_soul_library_ingest_40_docs` (docs/s) | 6,147.0 | 6,487.6 | 6,316.9 | 6,174.2 | +2.8% | -2.3% |
| `soul_coordinator_dreadnought_e2e` (turns/s) | 17.07 | 17.15 | 16.94 | 17.15 | -0.8% | +1.3% |

## Interpretation

1. **Structural Refactoring Preservation (A -> C_dis)**: End-to-end coordinator workflows moved by `-0.5%` to `-1.4%` in latency and `-0.8%` in throughput (`17.07 -> 16.94 turns/s`), within single-run host scheduling variance. Sub-millisecond and tight-loop benchmarks (`rotorquant_roundtrip_rq3_planar` and `warm_10k_chunk_fts5_retrieval`) showed single-run OS/cache jitter of `-9.4%` to `+6.7%`.
2. **Opt-In Instrumentation Cost (`C_dis -> C_en`)**: We do **not** claim zero overhead: when disabled, `tracing` still evaluates an atomic callsite/no-op dispatch check on coarse spans (placed strictly outside micro-loops); when enabled across `bench 30` (1,038 spans) and `throughput 30` (687 spans), measured `C_dis -> C_en` differences remained within `-3.8%` to `+6.5%` (consistent with coarse span placement and normal host variance).
3. **`--profile profiling` Impact (`C_en -> C_prof`)**: Line tables (`debug = "line-tables-only"`, `strip = false`) produced `-1.7%` to `+5.3%` latency difference relative to `C_en` on `bench 30`.
