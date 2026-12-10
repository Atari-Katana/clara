#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/clara/models"
PARAKEET_DIR="$DATA_DIR/parakeet"
KOKORO_DIR="$DATA_DIR/kokoro"

mkdir -p "$PARAKEET_DIR" "$KOKORO_DIR"

echo "Downloading Kokoro-82M ONNX model & voice pack..."
curl -fL "https://github.com/8b-is/kokoro-tiny/raw/main/models/0.onnx" -o "$KOKORO_DIR/0.onnx"
curl -fL "https://github.com/8b-is/kokoro-tiny/raw/main/models/0.bin" -o "$KOKORO_DIR/0.bin"

echo "Downloading NVIDIA Parakeet-TDT 0.6B v2/v3 ONNX assets (istupakov/parakeet-tdt-0.6b-v3-onnx)..."
BASE="https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main"
for f in encoder-model.onnx encoder-model.onnx.data decoder_joint-model.onnx vocab.txt nemo128.onnx; do
  echo "  fetching $f..."
  curl -fL "$BASE/$f" -o "$PARAKEET_DIR/$f" || echo "  note: $f optional or unavailable at $BASE/$f"
done

echo ""
echo "Models saved under:"
echo "  Parakeet dir: $PARAKEET_DIR"
echo "  Kokoro ONNX:  $KOKORO_DIR/0.onnx"
echo "  Kokoro voice: $KOKORO_DIR/0.bin"
