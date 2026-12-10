#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if command -v docker >/dev/null 2>&1; then
  docker compose -f docker-compose.memoria.yml up -d
elif command -v podman >/dev/null 2>&1; then
  podman compose -f docker-compose.memoria.yml up -d
else
  echo "Error: neither docker nor podman is installed." >&2
  exit 1
fi

echo "Memoria service started on http://127.0.0.1:8100"
echo "Check health: curl -fsS http://127.0.0.1:8100/health"
