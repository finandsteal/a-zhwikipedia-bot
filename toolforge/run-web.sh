#!/usr/bin/env bash
# Toolforge webservice: annotation UI, protected by MediaWiki OAuth login.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/venv/bin/python}"
if [[ "$PYTHON_BIN" == */* ]]; then
  [[ -x "$PYTHON_BIN" ]] || { echo "python not found: $PYTHON_BIN (run toolforge/setup.sh)" >&2; exit 1; }
else
  command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "python not found: $PYTHON_BIN" >&2; exit 1; }
fi

for var in ANNOTATOR_OAUTH_CLIENT_ID ANNOTATOR_OAUTH_CLIENT_SECRET ANNOTATOR_OAUTH_REDIRECT_URI; do
  if [[ -z "${!var:-}" ]]; then
    echo "$var is required before exposing the annotator" >&2
    exit 1
  fi
done

exec "$PYTHON_BIN" -m tools.annotate \
  --data "${ANNOTATOR_DATA:-$PROJECT_DIR/reports/review_queue.jsonl}" \
  --db "${ANNOTATOR_DB:-$PROJECT_DIR/data/annotations.sqlite3}" \
  --auth oauth \
  --host 0.0.0.0 \
  --port "${PORT:-8080}"
