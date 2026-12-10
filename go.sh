#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

BIN="$ROOT_DIR/target/release/clara"
FORCE_BUILD=0
START_MEMORIA=0
PASS_ARGS=()

usage() {
  cat <<'EOF'
Usage: ./go.sh [OPTIONS] [-- CLARA_ARGS...]

Launches Clara (Stateful Multi-Persona AI Companion).

Options:
  --build          Rebuild target/release/clara before launching
  --start-memoria  Start self-hosted Memoria + MatrixOne via scripts/start_memoria.sh if not running
  -h, --help       Show this help message

Forwarded Clara flags:
  --health-check   Run subsystem diagnostics, print JSON, and exit
  --config <path>  Use an explicit config.toml path
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build)
      FORCE_BUILD=1
      shift
      ;;
    --start-memoria)
      START_MEMORIA=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      PASS_ARGS+=("$@")
      break
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

if [[ "$START_MEMORIA" -eq 1 ]]; then
  if ! curl -fsS --max-time 2 "http://127.0.0.1:8100/health" >/dev/null 2>&1; then
    echo "[go.sh] Starting Memoria via scripts/start_memoria.sh..." >&2
    "$ROOT_DIR/scripts/start_memoria.sh"
  else
    echo "[go.sh] Memoria already responding at http://127.0.0.1:8100" >&2
  fi
fi

if [[ "$FORCE_BUILD" -eq 1 || ! -x "$BIN" ]]; then
  echo "[go.sh] Building release binary..." >&2
  cargo build --release
fi

export RUST_LOG="${RUST_LOG:-clara=info}"

if [[ ${#PASS_ARGS[@]} -gt 0 ]]; then
  exec "$BIN" "${PASS_ARGS[@]}"
else
  exec "$BIN"
fi
