#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR=".venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REQ_FILE="requirements.txt"
STAMP_FILE="${VENV_DIR}/.requirements.sha256"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: $PYTHON_BIN not found in PATH." >&2
  exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
  echo "[setup] Creating virtual environment..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

REQ_HASH="$(sha256sum "$REQ_FILE" | awk '{print $1}')"
OLD_HASH=""
if [[ -f "$STAMP_FILE" ]]; then
  OLD_HASH="$(cat "$STAMP_FILE")"
fi

if [[ "$REQ_HASH" != "$OLD_HASH" ]]; then
  echo "[setup] Installing/updating dependencies..."
  python -m pip install --upgrade pip
  python -m pip install -r "$REQ_FILE"
  printf '%s' "$REQ_HASH" > "$STAMP_FILE"
else
  echo "[setup] Dependencies unchanged. Skipping pip install."
fi

echo "[run] Starting bot..."
python src/self_evolving_vertex_agent.py
