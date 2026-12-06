# Shared launcher usage, path resolution, and Cargo invocation helpers.
# Sourced by launch.sh.

usage() {
  cat <<'EOF'
Usage: ./launch.sh [global-options] <command> [args...]

Global options (must precede <command>):
  --release              Build/run with Cargo --release optimizations
  --profiling            Build/run with Cargo --profile profiling (release + line tables)
  --debug                Build/run with Cargo debug profile
  -q, --quiet            Pass --quiet to Cargo (suppress build status chatter)
  -n, --dry-run          Print the resolved Cargo command(s) without executing
  -h, --help             Show this help message and exit
  --                     End global option parsing

Commands (defaults to 'diagnostics' if omitted):
  gui [args...]          Launch the native Rust GPUI desktop app (defaults to --release)
                         (supports --config-dir, --db-path, --library-dir, --llm-dir,
                          --draft-dir, --base-url, --model, --max-tokens, --profile-out)
  diagnostics [args...]  Run Clara's Soul health & environment diagnostics
                         (supports --model-dir <embed-dir>, --llm-dir <dir>,
                          --draft-dir <dir>, or CLARA_* env vars)
  chat [args...]         Run a Clara's Soul + Dreadnought chat turn
                         (supports --stream, --llm-dir <dir>, --draft-dir <dir>,
                          --max-tokens <n>, --base-url <url>, --model <name>,
                          --library-dir <dir>, and prompt text)
  daemon [args...]       Run the library ingestion & file-watch daemon
                         (supports --library-dir <dir> and --seconds <n>)
  formats                Print supported document format capability matrix
  bench [samples]        Run core latency & memory benchmark (defaults to --release)
  throughput [samples]   Run end-to-end throughput benchmark (defaults to --release)
  profile [--out <dir>] [--samples <n>] [all|diagnostics|bench|throughput|chat]
                         Build once and capture opt-in trace.json + summary.json per
                         workload in separate child processes (defaults to --profiling)
  profile-tools          Report external host profiler tool availability as JSON
  profile-compare <base.json> <cand.json>
                         Compare two bench or throughput JSON reports
  dreadnought [--baseline] [args...]
                         Run standalone Dreadnought inference demo or load local
                         Hugging Face weights (--model-dir <dir> --draft-dir <dir>
                          --prompt <text> --max-tokens <n>)
  download [target-dir]  Download the default Hugging Face target LLM (~7.49 GiB)
                         and EAGLE-3 draft model (~417 MiB) into [target-dir]
                         (defaults to ~/models) using the built-in pure-Rust
                         resumable SHA-256-verified downloader (zero Python)
  build [--all]          Build dreadnought (--all-features), clara-soul, and clara-gui
                         (pass --all to also build dreadnought --no-default-features)
  test [suite] [args...] Run test suites: all (default), dreadnought, clara-soul, or gui
  check-lines [args...]  Verify every in-scope file has <= 499 physical lines
  help                   Show this help message and exit

Environment overrides:
  CLARA_PROFILE          Default Cargo profile ('release', 'debug', or 'profiling') when
                         no profile flag is passed
  CLARA_CUDA             Enable ('1') or disable ('0') native CUDA + cuBLAS GPU execution
                         (auto-detected when an NVIDIA GPU device is present)
  CLARA_PROFILE_DIR      Opt-in profiling output dir for 'clara-soul' CLI runs
  CLARA_BASE_URL         Default --base-url for 'chat' (e.g. http://127.0.0.1:8080/v1)
  CLARA_MODEL            Default --model for 'chat'
                         (defaults to Qwen/Qwen3-4B-Instruct-2507; paired EAGLE-3
                          draft model: taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3)
  CLARA_LLM_DIR          Default local Hugging Face target model directory for pure-Rust
                         Dreadnought ('chat' and 'diagnostics')
  CLARA_DRAFT_MODEL_DIR  Default local Hugging Face EAGLE-3 draft directory
  CLARA_MODEL_DIR        Default --model-dir for 'diagnostics' (BGE CPU embeddings)
  CLARA_LIBRARY_DIR      Default library directory (relative paths resolve from caller CWD)
  CLARA_STREAM           Set to 1/true/yes to enable --stream by default for 'chat'

Examples:
  ./launch.sh download ~/models
  ./launch.sh --release chat --stream --llm-dir ~/models/Qwen3-4B-Instruct-2507 \
    --draft-dir ~/models/Qwen3-4B-Instruct-2507-Eagle3 "Hello Clara"
  ./launch.sh chat --stream --base-url http://127.0.0.1:8080/v1 "Hello Clara"
  ./launch.sh -q diagnostics --llm-dir ~/models/Qwen3-4B-Instruct-2507
  ./launch.sh --release dreadnought --model-dir ~/models/Qwen3-4B-Instruct-2507 --prompt "Hi"
EOF
}

die() {
  echo "launch.sh: error: $*" >&2
  exit 1
}

die_usage() {
  echo "launch.sh: error: $*" >&2
  echo >&2
  usage >&2
  exit 2
}

trim_ws() {
  local val="$1"
  val="${val#"${val%%[![:space:]]*}"}"
  val="${val%"${val##*[![:space:]]}"}"
  printf '%s' "$val"
}

resolve_caller_path() {
  local path
  path="$(trim_ws "$1")"
  if [[ "$path" == "~" ]]; then
    [[ -n "${HOME:-}" ]] || die "HOME is not set for '~' path expansion"
    printf '%s\n' "$HOME"
    return
  fi
  if [[ "$path" == "~/"* ]]; then
    [[ -n "${HOME:-}" ]] || die "HOME is not set for '~' path expansion"
    local rest="${path#"~/"}"
    while [[ "$rest" == /* ]]; do
      rest="${rest#/}"
    done
    if [[ -z "$rest" ]]; then
      printf '%s\n' "$HOME"
    else
      printf '%s/%s\n' "${HOME%/}" "$rest"
    fi
    return
  fi
  if [[ -z "$path" || "$path" == /* || "$path" == "~"* ]]; then
    printf '%s\n' "$path"
    return
  fi
  while [[ "$path" == ./* ]]; do
    path="${path#./}"
  done
  if [[ -z "$path" || "$path" == "." ]]; then
    printf '%s\n' "$CALLER_PWD"
  elif [[ "$CALLER_PWD" == "/" ]]; then
    printf '/%s\n' "$path"
  else
    printf '%s/%s\n' "$CALLER_PWD" "$path"
  fi
}

ensure_cargo() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    return 0
  fi
  if ! command -v cargo >/dev/null 2>&1 && [[ -f "${HOME:-}/.cargo/env" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/.cargo/env"
  fi
  if ! command -v cargo >/dev/null 2>&1; then
    die "cargo is not in PATH and could not be loaded from ~/.cargo/env."
  fi
}

print_cmd() {
  local out="" arg quoted=""
  for arg in "$@"; do
    printf -v quoted '%q' "$arg"
    out+="${out:+ }$quoted"
  done
  printf '%s\n' "$out"
}

prepare_cargo_cmd() {
  local cargo_subcmd="$1"
  shift
  local active_profile="${EFFECTIVE_PROFILE:-$PROFILE}"
  CARGO_CMD=(cargo "$cargo_subcmd")
  if [[ "$active_profile" == "release" ]]; then
    CARGO_CMD+=(--release)
  elif [[ "$active_profile" == "profiling" ]]; then
    CARGO_CMD+=(--profile profiling)
  fi
  if [[ "$QUIET" -eq 1 ]]; then
    CARGO_CMD+=(--quiet)
  fi
  CARGO_CMD+=("$@")
}

run_cargo() {
  prepare_cargo_cmd "$@"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    print_cmd "${CARGO_CMD[@]}"
    return 0
  fi
  "${CARGO_CMD[@]}"
}

run_cargo_exec() {
  prepare_cargo_cmd "$@"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    print_cmd "${CARGO_CMD[@]}"
    return 0
  fi
  exec "${CARGO_CMD[@]}"
}

cuda_feature_args() {
  case "${CLARA_CUDA:-auto}" in
    0|false|FALSE|no|NO)
      return 0
      ;;
    1|true|TRUE|yes|YES)
      printf '%s\n' "--features" "cuda"
      return 0
      ;;
  esac
  if [[ -e /dev/nvidia0 ]] && (command -v nvidia-smi >/dev/null 2>&1 || [[ -e /usr/local/cuda/lib64/libcublas.so.12 ]]); then
    printf '%s\n' "--features" "cuda"
  fi
}

run_clara_soul() {
  local subcmd="$1"
  shift
  local -a extra_args=()
  case "$subcmd" in
    chat|diagnostics)
      mapfile -t extra_args < <(cuda_feature_args)
      ;;
  esac
  run_cargo_exec run -p clara-soul ${extra_args[@]+"${extra_args[@]}"} -- "$subcmd" "$@"
}

require_opt_value() {
  local opt="$1"
  local val
  val="$(trim_ws "${2:-}")"
  if [[ -z "$val" ]]; then
    die_usage "$opt requires a non-empty value"
  fi
}
