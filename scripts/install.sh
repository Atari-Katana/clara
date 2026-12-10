#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${CLARA_INSTALL_PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/clara"

cd "$ROOT_DIR"

echo "Building release binary..."
cargo build --release

mkdir -p "$BIN_DIR" "$DATA_DIR/palace" "$DATA_DIR/models/parakeet" "$DATA_DIR/models/kokoro"
install -m 0755 "$ROOT_DIR/target/release/clara" "$BIN_DIR/clara"

echo "Installed binary: $BIN_DIR/clara"
echo "Data directory:   $DATA_DIR"
echo ""
echo "Next optional steps:"
echo "  1. Start local Memoria + MatrixOne: ./scripts/start_memoria.sh"
echo "  2. Download Parakeet & Kokoro ONNX models: ./scripts/download_audio_models.sh"
echo "  3. Verify diagnostics: $BIN_DIR/clara --health-check"
echo "  4. Launch GUI: $BIN_DIR/clara"
