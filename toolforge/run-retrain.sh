#!/usr/bin/env bash
# Monthly feedback retraining job (collect labels, retrain, guarded promote).
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export ZWVB_SQLITE_JOURNAL=DELETE
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/venv/bin/python}"
if [[ "$PYTHON_BIN" == */* ]]; then
  [[ -x "$PYTHON_BIN" ]] || { echo "python not found: $PYTHON_BIN (run toolforge/setup.sh)" >&2; exit 1; }
else
  command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "python not found: $PYTHON_BIN" >&2; exit 1; }
fi
exec "$PYTHON_BIN" -m tools.monthly_retrain --config "$PROJECT_DIR/config/config.toml"
