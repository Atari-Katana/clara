# State C Hotspot Report

Captured on host Linux (`x86_64`) after Batch 7 instrumentation (`drops = 0`, `active_spans_remaining = 0` across every run).

## 1. Interactive Chat Turn (`chat --stream`, `--release`)

Prompt: `"Hello Clara, summarize your current capabilities."`
Total session: `wall_ms = 256.86 ms`, `captured_spans = 20`, `user_cpu_ms = 254.65 ms`, `sys_cpu_ms = 1.01 ms`, `peak_vm_hwm_kib = 17,880 KiB`.

| Span Name | Calls | Total Active (ms) | Self (ms) | % of Wall (Self) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adapter.dreadnought_infer` | 2 | 245.59 | 245.59 | 95.61% | 142.23 |
| `memory.assemble_context` | 1 | 1.94 | 1.94 | 0.76% | 1.94 |
| `retrieval.hybrid_search` | 1 | 0.38 | 0.38 | 0.15% | 0.38 |
| `library.publish_chunks` | 1 | 0.26 | 0.26 | 0.10% | 0.26 |
| `coordinator.persist_turn` | 1 | 0.25 | 0.19 | 0.07% | 0.25 |
| `verification.cove_turn` | 1 | 142.29 | 0.06 | 0.02% | 142.29 |
| `coordinator.prepare_context` | 1 | 2.43 | 0.05 | 0.02% | 2.43 |
| `coordinator.handle_turn` | 1 | 248.36 | <0.01 | <0.01% | 248.36 |

**Finding**: Under CPU execution, pure-Rust Dreadnought generation (`adapter.dreadnought_infer`) accounts for **95.61%** of total wall time across two calls (initial draft ~103.4 ms + CoVe claim-extraction/verification call ~142.2 ms). All SQLite memory, FTS5 retrieval, library chunking, and persistence combined take under 3 ms (<1.2% of turn latency).

## 2. Core Benchmark Suite (`bench 30`, `--release`)

Total session: `wall_ms = 6,246.25 ms`, `captured_spans = 1,038`, `user_cpu_ms = 6,203.00 ms`, `sys_cpu_ms = 18.07 ms`, `peak_vm_hwm_kib = 25,208 KiB` (`max_rss_kib = 24,444 KiB`).

| Span Name | Calls | Total Active (ms) | Self (ms) | % of Wall (Self) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adapter.dreadnought_infer` | 121 | 5,904.62 | 5,904.62 | 94.53% | 92.71 |
| `bench.10k_corpus` | 1 | 108.61 | 100.98 | 1.62% | 108.61 |
| `memory.assemble_context` | 60 | 61.73 | 61.73 | 0.99% | 1.80 |
| `retrieval.hybrid_search` | 91 | 55.01 | 55.01 | 0.88% | 1.18 |
| `bench.direct_ar` | 1 | 50.09 | 50.09 | 0.80% | 50.09 |
| `bench.lz4_bpe` | 1 | 26.62 | 26.62 | 0.43% | 26.62 |
| `bench.coordinator` | 1 | 5,486.91 | 13.62 | 0.22% | 5,486.91 |
| `coordinator.persist_turn` | 60 | 12.63 | 10.09 | 0.16% | 0.24 |
| `verification.cove_turn` | 60 | 2,850.50 | 3.27 | 0.05% | 92.98 |

**Finding**: `adapter.scheduler_wait` across 90 scheduled requests totaled `0.092 ms` (`p95 = 0.001 ms`), confirming negligible scheduler contention overhead under uncontended interactive + verification loads.

## 3. Throughput Suite (`throughput 30`, `--release`)

Total session: `wall_ms = 8,004.47 ms`, `captured_spans = 687`, `user_cpu_ms = 7,954.75 ms`, `sys_cpu_ms = 11.81 ms`, `peak_vm_hwm_kib = 30,416 KiB`.

| Span Name | Calls | Total Active (ms) | Self (ms) | % of Wall (Self) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `retrieval.hybrid_search` | 232 | 3,366.10 | 3,366.10 | 42.05% | 17.52 |
| `adapter.dreadnought_infer` | 31 | 1,809.64 | 1,809.64 | 22.61% | 101.69 |
| `throughput.baseline_ar_scaled` | 1 | 1,031.24 | 1,031.24 | 12.88% | 1,031.24 |
| `throughput.unified` | 1 | 443.25 | 443.25 | 5.54% | 443.25 |
| `throughput.eagle3` | 1 | 401.88 | 401.88 | 5.02% | 401.88 |
| `throughput.ar_rotorquant` | 1 | 363.33 | 363.33 | 4.54% | 363.33 |
| `throughput.rotorquant_micro` | 1 | 189.02 | 189.02 | 2.36% | 189.02 |
| `throughput.10k_retrieval` | 1 | 3,451.44 | 103.45 | 1.29% | 3,451.44 |

**Finding**: In throughput mode, `clara_soul_10k_fts5_retrieval_qps` runs 200 full 10,000-chunk SQLite FTS5 queries back-to-back (`p50 = 16.50 ms` per query, `42.05%` of total suite time), identifying 10k-scale FTS5 retrieval as the dominant non-inference cost when queried heavily.

## 4. Diagnostics (`diagnostics`, `--release`)

Total session: `wall_ms = 25.67 ms`, `captured_spans = 4`, `user_cpu_ms = 24.91 ms`, `peak_vm_hwm_kib = 19,404 KiB`. Top span: `adapter.dreadnought_infer` (`10.88 ms`, `42.38%`), followed by `library.publish_chunks` (`0.24 ms`, `0.93%`) and `library.scan_directory` (`0.20 ms` self / `0.44 ms` inclusive, `0.78%`).
