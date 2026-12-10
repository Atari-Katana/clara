#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/4] Checking Rust toolchain..."
rustc --version
cargo --version

echo "[2/4] Running cargo check --all-targets..."
cargo check --all-targets

echo "[3/4] Running automated test suite..."
cargo test --all-targets

echo "[4/4] Building release binary..."
cargo build --release

echo "Build complete: $ROOT_DIR/target/release/clara"
