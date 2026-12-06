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

ROOT_DIR="$(resolve_root_dir)"

# shellcheck source=scripts/launch/common.sh
source "$ROOT_DIR/scripts/launch/common.sh"
# shellcheck source=scripts/launch/model_cmds.sh
source "$ROOT_DIR/scripts/launch/model_cmds.sh"
# shellcheck source=scripts/launch/dev_cmds.sh
source "$ROOT_DIR/scripts/launch/dev_cmds.sh"

main() {
  CALLER_PWD="$(pwd)"

  local trimmed_env=""
  if [[ -n "${CLARA_LIBRARY_DIR+x}" ]]; then
    trimmed_env="$(trim_ws "$CLARA_LIBRARY_DIR")"
    if [[ -n "$trimmed_env" ]]; then
      CLARA_LIBRARY_DIR="$(resolve_caller_path "$trimmed_env")"
      export CLARA_LIBRARY_DIR
    else
      unset CLARA_LIBRARY_DIR
    fi
  fi
  if [[ -n "${CLARA_LLM_DIR+x}" ]]; then
    trimmed_env="$(trim_ws "$CLARA_LLM_DIR")"
    if [[ -n "$trimmed_env" ]]; then
      CLARA_LLM_DIR="$(resolve_caller_path "$trimmed_env")"
      export CLARA_LLM_DIR
    else
      unset CLARA_LLM_DIR
    fi
  fi
  if [[ -n "${CLARA_DRAFT_MODEL_DIR+x}" ]]; then
    trimmed_env="$(trim_ws "$CLARA_DRAFT_MODEL_DIR")"
    if [[ -n "$trimmed_env" ]]; then
      CLARA_DRAFT_MODEL_DIR="$(resolve_caller_path "$trimmed_env")"
      export CLARA_DRAFT_MODEL_DIR
    else
      unset CLARA_DRAFT_MODEL_DIR
    fi
  fi
  if [[ -n "${CLARA_PROFILE_DIR+x}" ]]; then
    trimmed_env="$(trim_ws "$CLARA_PROFILE_DIR")"
    if [[ -n "$trimmed_env" ]]; then
      CLARA_PROFILE_DIR="$(resolve_caller_path "$trimmed_env")"
      export CLARA_PROFILE_DIR
    else
      unset CLARA_PROFILE_DIR
    fi
  fi

  cd "$ROOT_DIR"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --release)
        PROFILE="release"
        shift
        ;;
      --profiling)
        PROFILE="profiling"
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
      release|debug|profiling)
        PROFILE="$CLARA_PROFILE"
        ;;
      *)
        die_usage "invalid CLARA_PROFILE '$CLARA_PROFILE' (expected 'release', 'debug', or 'profiling')"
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
    download)
      cmd_download "$@"
      ;;
    diagnostics)
      cmd_diagnostics "$@"
      ;;
    chat)
      cmd_chat "$@"
      ;;
    gui)
      cmd_gui "$@"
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
    profile)
      cmd_profile "$@"
      ;;
    profile-tools)
      run_clara_soul profile-tools "$@"
      ;;
    profile-compare)
      run_clara_soul profile-compare "$@"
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
    check-lines)
      if [[ $# -gt 0 ]]; then
        run_cargo_exec run -p clara-soul --bin check_lines -- "$@"
      else
        run_cargo_exec run -p clara-soul --bin check_lines
      fi
      ;;
    *)
      die_usage "unknown command '$cmd'"
      ;;
  esac
}

main "$@"
