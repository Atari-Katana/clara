#!/usr/bin/env bash
set -euo pipefail

# Wrapper launcher for Clara's Soul and Dreadnought.
# Invokes Cargo from the repository root while preserving caller-relative paths.

PROFILE=""
EFFECTIVE_PROFILE=""
QUIET=0
DRY_RUN=0
CALLER_PWD=""
ROOT_DIR=""
CARGO_CMD=()

usage() {
  cat <<'EOF'
Usage: ./launch.sh [global-options] <command> [args...]

Global options (must precede <command>):
  --release              Build/run with Cargo --release optimizations
  --debug                Build/run with Cargo debug profile
  -q, --quiet            Pass --quiet to Cargo (suppress build status chatter)
  -n, --dry-run          Print the resolved Cargo command(s) without executing
  -h, --help             Show this help message and exit
  --                     End global option parsing

Commands (defaults to 'diagnostics' if omitted):
  diagnostics [args...]  Run Clara's Soul health & environment diagnostics
                         (supports --model-dir <dir> or CLARA_MODEL_DIR)
  chat [args...]         Run a Clara's Soul + Dreadnought chat turn
                         (supports --stream, --base-url <url>, --model <name>,
                          --library-dir <dir>, and prompt text)
  daemon [args...]       Run the library ingestion & file-watch daemon
                         (supports --library-dir <dir> and --seconds <n>)
  formats                Print supported document format capability matrix
  bench [samples]        Run core latency & memory benchmark (defaults to --release)
  throughput [samples]   Run end-to-end throughput benchmark (defaults to --release)
  dreadnought [--baseline]
                         Run standalone Dreadnought inference demo
                         (uses --all-features by default, or --no-default-features
                          with --baseline)
  build [--all]          Build dreadnought (--all-features) and clara-soul
                         (pass --all to also build dreadnought --no-default-features)
  test [suite] [args...] Run test suites: all (default), dreadnought, or clara-soul
  help                   Show this help message and exit

Environment overrides:
  CLARA_PROFILE          Default Cargo profile ('release' or 'debug') when neither
                         --release nor --debug is passed
  CLARA_BASE_URL         Default --base-url for 'chat' (e.g. http://127.0.0.1:11434)
  CLARA_MODEL            Default --model for 'chat'
  CLARA_MODEL_DIR        Default --model-dir for 'diagnostics'
  CLARA_LIBRARY_DIR      Default library directory (relative paths resolve from caller CWD)
  CLARA_STREAM           Set to 1/true/yes to enable --stream by default for 'chat'

Examples:
  ./launch.sh diagnostics
  ./launch.sh -q chat --stream "Summarize our Dreadnought status"
  ./launch.sh throughput 20
  ./launch.sh --release build
  ./launch.sh test dreadnought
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

resolve_root_dir() {
  local src="${BASH_SOURCE[0]}"
  local dir=""
  while [[ -L "$src" ]]; do
    dir="$(cd -P "$(dirname "$src")" && pwd)"
    src="$(readlink "$src")"
    [[ "$src" != /* ]] && src="$dir/$src"
  done
  cd -P "$(dirname "$src")" && pwd
}

resolve_caller_path() {
  local path="$1"
  if [[ -z "$path" || "$path" == /* || "$path" == ~* ]]; then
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

run_clara_soul() {
  local subcmd="$1"
  shift
  run_cargo_exec run -p clara-soul -- "$subcmd" "$@"
}

require_opt_value() {
  local opt="$1"
  local val="${2:-}"
  if [[ -z "$val" ]]; then
    die_usage "$opt requires a non-empty value"
  fi
}

cmd_diagnostics() {
  local parsed=()
  local has_model_dir=0
  local arg="" val=""

  while [[ $# -gt 0 ]]; do
    arg="$1"
    case "$arg" in
      --model-dir)
        [[ $# -ge 2 ]] || die_usage "--model-dir requires a path"
        require_opt_value "--model-dir" "$2"
        has_model_dir=1
        parsed+=(--model-dir "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --model-dir=*)
        val="${arg#--model-dir=}"
        require_opt_value "--model-dir" "$val"
        has_model_dir=1
        parsed+=(--model-dir "$(resolve_caller_path "$val")")
        shift
        ;;
      *)
        parsed+=("$arg")
        shift
        ;;
    esac
  done

  if [[ "$has_model_dir" -eq 0 && -n "${CLARA_MODEL_DIR:-}" ]]; then
    parsed+=(--model-dir "$(resolve_caller_path "$CLARA_MODEL_DIR")")
  fi

  run_clara_soul diagnostics ${parsed[@]+"${parsed[@]}"}
}

cmd_chat() {
  local parsed=()
  local has_base_url=0
  local has_model=0
  local has_stream=0
  local arg="" val=""

  while [[ $# -gt 0 ]]; do
    arg="$1"
    case "$arg" in
      --)
        shift
        while [[ $# -gt 0 ]]; do
          parsed+=("$1")
          shift
        done
        break
        ;;
      --stream)
        has_stream=1
        parsed+=(--stream)
        shift
        ;;
      --base-url)
        [[ $# -ge 2 ]] || die_usage "--base-url requires a URL"
        require_opt_value "--base-url" "$2"
        has_base_url=1
        parsed+=(--base-url "$2")
        shift 2
        ;;
      --base-url=*)
        val="${arg#--base-url=}"
        require_opt_value "--base-url" "$val"
        has_base_url=1
        parsed+=(--base-url "$val")
        shift
        ;;
      --model)
        [[ $# -ge 2 ]] || die_usage "--model requires a model name"
        require_opt_value "--model" "$2"
        has_model=1
        parsed+=(--model "$2")
        shift 2
        ;;
      --model=*)
        val="${arg#--model=}"
        require_opt_value "--model" "$val"
        has_model=1
        parsed+=(--model "$val")
        shift
        ;;
      --library-dir)
        [[ $# -ge 2 ]] || die_usage "--library-dir requires a path"
        require_opt_value "--library-dir" "$2"
        parsed+=(--library-dir "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --library-dir=*)
        val="${arg#--library-dir=}"
        require_opt_value "--library-dir" "$val"
        parsed+=(--library-dir "$(resolve_caller_path "$val")")
        shift
        ;;
      *)
        parsed+=("$arg")
        shift
        ;;
    esac
  done

  local defaults=()
  if [[ "$has_stream" -eq 0 ]]; then
    case "${CLARA_STREAM:-}" in
      1|true|TRUE|yes|YES)
        defaults+=(--stream)
        ;;
    esac
  fi
  if [[ "$has_base_url" -eq 0 && -n "${CLARA_BASE_URL:-}" ]]; then
    defaults+=(--base-url "$CLARA_BASE_URL")
  fi
  if [[ "$has_model" -eq 0 && -n "${CLARA_MODEL:-}" ]]; then
    defaults+=(--model "$CLARA_MODEL")
  fi

  run_clara_soul chat ${defaults[@]+"${defaults[@]}"} ${parsed[@]+"${parsed[@]}"}
}

cmd_daemon() {
  local parsed=()
  local arg="" val=""

  while [[ $# -gt 0 ]]; do
    arg="$1"
    case "$arg" in
      --library-dir)
        [[ $# -ge 2 ]] || die_usage "--library-dir requires a path"
        require_opt_value "--library-dir" "$2"
        parsed+=(--library-dir "$(resolve_caller_path "$2")")
        shift 2
        ;;
      --library-dir=*)
        val="${arg#--library-dir=}"
        require_opt_value "--library-dir" "$val"
        parsed+=(--library-dir "$(resolve_caller_path "$val")")
        shift
        ;;
      --seconds)
        [[ $# -ge 2 ]] || die_usage "--seconds requires an integer"
        require_opt_value "--seconds" "$2"
        parsed+=(--seconds "$2")
        shift 2
        ;;
      --seconds=*)
        val="${arg#--seconds=}"
        require_opt_value "--seconds" "$val"
        parsed+=(--seconds "$val")
        shift
        ;;
      *)
        parsed+=("$arg")
        shift
        ;;
    esac
  done

  run_clara_soul daemon ${parsed[@]+"${parsed[@]}"}
}

cmd_dreadnought() {
  local feature_flag="--all-features"
  if [[ "${1:-}" == "--baseline" ]]; then
    feature_flag="--no-default-features"
    shift
  fi
  if [[ "${1:-}" == "--" ]]; then
    shift
  fi
  if [[ $# -gt 0 ]]; then
    run_cargo_exec run -p dreadnought "$feature_flag" -- "$@"
  else
    run_cargo_exec run -p dreadnought "$feature_flag"
  fi
}

cmd_build() {
  local build_all=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --all)
        build_all=1
        shift
        ;;
      *)
        die_usage "unknown build option '$1'"
        ;;
    esac
  done

  run_cargo build -p dreadnought --all-features
  if [[ "$build_all" -eq 1 ]]; then
    run_cargo build -p dreadnought --no-default-features
  fi
  run_cargo build -p clara-soul
}

cmd_test() {
  local suite="all"
  if [[ $# -gt 0 ]]; then
    case "$1" in
      all|dreadnought|clara-soul)
        suite="$1"
        shift
        ;;
      --)
        shift
        ;;
      -*)
        ;;
      *)
        die_usage "unknown test suite '$1' (expected: all, dreadnought, or clara-soul)"
        ;;
    esac
  fi

  if [[ "$suite" == "all" || "$suite" == "dreadnought" ]]; then
    run_cargo test -p dreadnought --no-default-features "$@"
    run_cargo test -p dreadnought --all-features "$@"
  fi
  if [[ "$suite" == "all" || "$suite" == "clara-soul" ]]; then
    run_cargo test -p clara-soul "$@"
    run_cargo test -p clara-soul --features test-utils "$@"
  fi
}

main() {
  CALLER_PWD="$(pwd)"
  ROOT_DIR="$(resolve_root_dir)"

  if [[ -n "${CLARA_LIBRARY_DIR:-}" ]]; then
    CLARA_LIBRARY_DIR="$(resolve_caller_path "$CLARA_LIBRARY_DIR")"
    export CLARA_LIBRARY_DIR
  fi

  cd "$ROOT_DIR"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --release)
        PROFILE="release"
        shift
        ;;
      --debug)
        PROFILE="debug"
        shift
        ;;
      -q|--quiet)
        QUIET=1
        shift
        ;;
      -n|--dry-run)
        DRY_RUN=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      --)
        shift
        break
        ;;
      -*)
        die_usage "unknown global option '$1'"
        ;;
      *)
        break
        ;;
    esac
  done

  if [[ -z "$PROFILE" && -n "${CLARA_PROFILE:-}" ]]; then
    case "$CLARA_PROFILE" in
      release|debug)
        PROFILE="$CLARA_PROFILE"
        ;;
      *)
        die_usage "invalid CLARA_PROFILE '$CLARA_PROFILE' (expected 'release' or 'debug')"
        ;;
    esac
  fi

  local cmd="${1:-diagnostics}"
  if [[ $# -gt 0 ]]; then
    shift
  fi

  if [[ "$cmd" == "help" || "$cmd" == "-h" || "$cmd" == "--help" ]]; then
    usage
    exit 0
  fi

  ensure_cargo

  case "$cmd" in
    diagnostics)
      cmd_diagnostics "$@"
      ;;
    chat)
      cmd_chat "$@"
      ;;
    daemon)
      cmd_daemon "$@"
      ;;
    formats)
      run_clara_soul formats "$@"
      ;;
    bench)
      EFFECTIVE_PROFILE="${PROFILE:-release}"
      run_clara_soul bench "$@"
      ;;
    throughput)
      EFFECTIVE_PROFILE="${PROFILE:-release}"
      run_clara_soul throughput "$@"
      ;;
    dreadnought)
      cmd_dreadnought "$@"
      ;;
    build)
      cmd_build "$@"
      ;;
    test)
      cmd_test "$@"
      ;;
    *)
      die_usage "unknown command '$cmd'"
      ;;
  esac
}

main "$@"
