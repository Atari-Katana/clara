# Measurement Dictionary

## Subscriber Bounds & Ordering

`ClaraProfileSubscriber` ([subscriber.rs](../../crates/clara-soul/src/profiling/subscriber.rs)):

- Filters strictly to spans whose target starts with `clara_soul` (preventing third-party crate noise).
- Bounds completed spans in memory to `max_events` (default `50_000`, clamped cleanly) and active spans to `4_096`; excess spans increment `dropped_events` (`AtomicU64`).
- Tracks per-thread entry stacks and per-span reference counts (`on_enter` / `on_exit` / `try_close`) so `active_ms` accumulates time actually executing, `self_ms` subtracts direct/nested child active time, and async spans (`tracing::Instrument`) never hold `EnteredSpan` across `.await`.
- Captures metadata-only structural fields (`backend`, `chunks`, `has_outbox`, `has_doc_evidence`, `limit`, `max_results`, `recent_turns`, `evidence`, `count`) and **never records prompt text, document contents, credentials, or user PII**.
- Propagates active `tracing::Dispatch` across worker boundaries (`OpenAiCompatibleSseBackend::run_blocking`, `HttpEmbeddingProvider::run_blocking`, `LibraryDaemon::start`, and `daemon_worker` `spawn_blocking` tasks).

## Span Catalogue

| Target | Span Name | Scope |
| --- | --- | --- |
| `clara_soul::coordinator` | `coordinator.handle_turn` | End-to-end turn orchestration |
| `clara_soul::coordinator` | `coordinator.prepare_context` | Session paging, hybrid retrieval, context assembly |
| `clara_soul::coordinator` | `coordinator.execute_turn` | Inference, verification, and turn persistence |
| `clara_soul::coordinator` | `coordinator.cove_verify` | Chain-of-Verification dispatch boundary |
| `clara_soul::coordinator` | `coordinator.persist_turn` | Rejected-draft & accepted-turn persistence + outbox drain |
| `clara_soul::adapter` | `adapter.scheduler_wait` | Priority queue wait duration (drops before backend call) |
| `clara_soul::adapter` | `adapter.scheduler_dispatch` | Active scheduler execution around `infer_streaming` |
| `clara_soul::adapter` | `adapter.dreadnought_infer` | Local Dreadnought transformer/serving inference |
| `clara_soul::adapter` | `adapter.openai_sse_infer` | Async OpenAI/Ollama SSE inference (`.instrument(...)`) |
| `clara_soul::memory` | `memory.assemble_context` | Layered prompt-budget assembly |
| `clara_soul::memory` | `memory.page_turns` | Short-term SQLite/LZ4 turn paging |
| `clara_soul::memory` | `memory.record_turn_with_outbox` | Transactional turn insert + idempotent outbox enqueue |
| `clara_soul::retrieval` | `retrieval.hybrid_search` | Scoped FTS5 + vector RRF search |
| `clara_soul::library` | `library.scan_directory` | Full library directory ingestion scan |
| `clara_soul::library` | `library.publish_chunks` | Atomic chunk publication transaction |
| `clara_soul::library` | `library.daemon_reconcile_scan` | Background daemon filesystem reconciliation |
| `clara_soul::library` | `library.daemon_ingest_file` | Bounded per-file blocking daemon worker |
| `clara_soul::verification` | `verification.cove_turn` | CoVe claim extraction, independent QA, and repair |
| `clara_soul::cli` | `cli.formats_smoke` | Test characterization CLI span |
| `clara_soul::bench` | `bench.*` / `throughput.*` | Coarse benchmark stages (placed outside micro-loops) |

## Resource Telemetry Definitions

Captured at session start and flush by [telemetry.rs](../../crates/clara-soul/src/profiling/telemetry.rs):

| Field | Source | Meaning |
| --- | --- | --- |
| `user_cpu_ms`, `sys_cpu_ms` | `libc::getrusage(RUSAGE_SELF)` | User & kernel CPU time consumed during the session (ms) |
| `max_rss_kib` | `rusage.ru_maxrss` | Process lifetime high-water RSS reported by Linux (KiB) |
| `start_vm_rss_kib`, `end_vm_rss_kib` | `/proc/self/status` `VmRSS` | Resident set size at start and flush (KiB) |
| `peak_vm_hwm_kib` | `/proc/self/status` `VmHWM` | Kernel high-water resident memory mark (KiB) |
| `minflt_delta`, `majflt_delta` | `rusage.ru_minflt` / `ru_majflt` | Minor and major page faults during the session |

Note: Because `VmHWM` and `ru_maxrss` are process-lifetime maxima, `./launch.sh profile` launches each workload in a separate child process to isolate peak memory measurements.
