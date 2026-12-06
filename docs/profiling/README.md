# Clara Profiling Guide

Clara's profiling suite provides **opt-in**, process-isolated execution tracing and resource telemetry built on the workspace-locked `tracing` crate (`0.1.44`) and Linux process telemetry (`libc::getrusage` and `/proc/self/status`).

When profiling is **disabled** (neither `--profile-out` nor `CLARA_PROFILE_DIR` is set), `clara-soul` installs no subscriber and skips trace serialization completely.

## Activation & Output Directory

| Mechanism | Scope | Example |
| --- | --- | --- |
| `--profile-out <dir>` / `--profile-out=<dir>` | Direct CLI flag (before or after subcommand, before `--`) | `./target/release/clara-soul --profile-out /tmp/prof bench 30` |
| `CLARA_PROFILE_DIR=<dir>` | Environment override (when `--profile-out` is absent) | `CLARA_PROFILE_DIR=/tmp/prof ./launch.sh --release diagnostics` |
| `./launch.sh profile` | Wrapper building once (`--profile profiling` default) and running workloads in separate child processes | `./launch.sh profile --samples 30 --out /tmp/clara-prof all` |

Relative paths passed to `launch.sh` (`--out` or `CLARA_PROFILE_DIR`) resolve relative to the caller's working directory rather than the repository root.

## Emitted Artifacts

Each profiled process flushes explicitly before exiting (including non-zero exits) into `<output-dir>/`:

1. **`trace.json`** — Chrome Trace Event Format (`displayTimeUnit: "ms"`, `traceEvents[]` with `ph: "X"`, `ts`, `dur`, `cat`, `name`, `pid`, `tid`, and `args: { active_ms, self_ms, parent_id? }`), inspectable in Perfetto UI or `chrome://tracing`.
2. **`summary.json`** — Structured [`ProfileSummary`](../../crates/clara-soul/src/profiling/mod.rs) containing:
   - `workload`, `wall_ms`, `captured_spans`, `dropped_events`, `max_events`, `active_spans_remaining`
   - `resource_delta` (`user_cpu_ms`, `sys_cpu_ms`, `start_vm_rss_kib`, `end_vm_rss_kib`, `peak_vm_hwm_kib`, `max_rss_kib`, `minflt_delta`, `majflt_delta`)
   - `host_tools` availability array
   - `hotspots[]` sorted by descending `self_ms` (`calls`, `total_active_ms`, `self_ms`, `avg_active_ms`, `p50_ms`, `p95_ms`, `pct_of_wall`)

## Build Profiles

- `--release`: standard optimized release build ([Cargo.toml](../../Cargo.toml)).
- `--profiling` / `CLARA_PROFILE=profiling` / Cargo `--profile profiling`: inherits `release` with `debug = "line-tables-only"` and `strip = false` for external symbol resolution without debug-build slowdowns.

## Host Environment & Missing Tool Disclosures

Verified via `./target/release/clara-soul profile-tools` on this host:

- **Absent from `PATH`**: `perf`, `cargo-flamegraph`, `inferno-flamegraph`, `samply`, and `valgrind`.
- **Kernel restriction**: `/proc/sys/kernel/perf_event_paranoid = 2` (restricted unprivileged kernel profiling).
- **GPU/NVML status**: `/usr/bin/nvidia-smi` failed execution with `Failed to initialize NVML: Driver/library version mismatch (NVML library version: 620.73)`. All measurements on this host reflect CPU paths only.

## Navigation

- [Measurement Dictionary](measurement-dictionary.md) — Span targets, timing semantics, memory/CPU counters, zero-PII guarantees.
- [Reproducible Workloads](workloads.md) — Exact capture, verification, and comparison commands.
- [Hotspot Report](hotspot-report.md) — Real State C span & resource breakdown across `diagnostics`, `bench`, `throughput`, and `chat`.
- [Overhead Analysis](overhead-analysis.md) — State A / B / C disabled vs enabled vs `--profile profiling` measurements.
