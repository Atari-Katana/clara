# Reproducible Profiling Workloads

All capture commands below run offline from the repository root (`/home/davidjackson/clara`) without modifying user live state.

## 1. Host Profiler Discovery

```bash
./launch.sh --release profile-tools
# Or directly:
./target/release/clara-soul profile-tools
```

Outputs JSON describing availability of `perf`, `cargo-flamegraph`, `inferno-flamegraph`, `samply`, `valgrind`, `/proc/sys/kernel/perf_event_paranoid`, and `nvidia-smi`.

## 2. One-Command Profile Suite (`launch.sh profile`)

Builds once (default `--profiling`, overridable via `--release` or `--debug`), checks `profile-tools`, and executes each selected workload in its own child process with isolated `--profile-out <dir>/<workload>`:

```bash
# Default (--profile profiling, 30 samples, target/clara-profiles/<timestamp>)
./launch.sh profile

# Explicit release profile, 30 samples, custom output directory
./launch.sh --release profile --samples 30 --out /tmp/clara-profile-run all

# Single workload smoke capture
./launch.sh --release profile --samples 5 --out /tmp/clara-prof-smoke bench
```

Supported workload selectors: `all` (default: `diagnostics`, `bench`, `throughput`, `chat`), `diagnostics`, `bench`, `throughput`, `chat`.

## 3. Direct Binary Invocations (A/B Disabled vs Enabled)

### Disabled Baseline (`--release`, no `--profile-out`, unset `CLARA_PROFILE_DIR`)

```bash
cargo build --offline --release -p clara-soul --bin clara-soul
env -u CLARA_PROFILE_DIR ./target/release/clara-soul diagnostics > /tmp/diag_disabled.json
env -u CLARA_PROFILE_DIR ./target/release/clara-soul bench 30 > /tmp/bench_disabled.json
env -u CLARA_PROFILE_DIR ./target/release/clara-soul throughput 30 > /tmp/throughput_disabled.json
```

### Opt-In Tracing (`--release --profile-out`)

```bash
./target/release/clara-soul --profile-out /tmp/prof_diag diagnostics > /tmp/diag_enabled.json
./target/release/clara-soul --profile-out /tmp/prof_bench bench 30 > /tmp/bench_enabled.json
./target/release/clara-soul --profile-out /tmp/prof_tp throughput 30 > /tmp/tp_enabled.json
./target/release/clara-soul --profile-out /tmp/prof_chat chat --stream \
  "Hello Clara, summarize your current capabilities." > /tmp/chat_enabled.txt
```

### Line-Table Build (`--profile profiling --profile-out`)

```bash
cargo build --offline --profile profiling -p clara-soul --bin clara-soul
./target/profiling/clara-soul --profile-out /tmp/prof_bin_bench bench 30 > /tmp/bench_prof.json
./target/profiling/clara-soul --profile-out /tmp/prof_bin_chat chat --stream \
  "Hello Clara, summarize your current capabilities." > /tmp/chat_prof.txt
```

## 4. Comparing Benchmark Reports (`profile-compare`)

Works on any pair of `bench` JSON outputs or any pair of `throughput` JSON outputs:

```bash
./target/release/clara-soul profile-compare /tmp/bench_disabled.json /tmp/bench_enabled.json
./target/release/clara-soul profile-compare /tmp/tp_enabled.json /tmp/throughput_disabled.json
```

Produces JSON array `"comparisons"` containing `name`, `metric` (`p50_ms` or `primary_rate`), `base_value`, `candidate_value`, and `delta_pct`.

## 5. Verification Gates

```bash
./launch.sh -q check-lines --json
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --no-fail-fast
```
