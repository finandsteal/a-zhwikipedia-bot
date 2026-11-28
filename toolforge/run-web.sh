#!/usr/bin/env bash
# Toolforge webservice: local annotation UI, protected by HTTP Basic auth.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/venv/bin/python}"
if [[ "$PYTHON_BIN" == */* ]]; then
  [[ -x "$PYTHON_BIN" ]] || { echo "python not found: $PYTHON_BIN (run toolforge/setup.sh)" >&2; exit 1; }
else
  command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "python not found: $PYTHON_BIN" >&2; exit 1; }
fi

if [[ -z "${ANNOTATOR_PASSWORD:-}" ]]; then
  echo "ANNOTATOR_PASSWORD is required before exposing the annotator" >&2
  echo "run: toolforge envvars create ANNOTATOR_PASSWORD" >&2
  exit 1
fi

exec "$PYTHON_BIN" -m tools.annotate \
  --data "${ANNOTATOR_DATA:-$PROJECT_DIR/data/annotation_queue.jsonl}" \
  --db "${ANNOTATOR_DB:-$PROJECT_DIR/data/annotations.sqlite3}" \
  --host 0.0.0.0 \
  --port "${PORT:-8080}"
