#!/usr/bin/env bash
# Create/update all Toolforge jobs from jobs.yaml and show their status.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ ! -x "$PROJECT_DIR/venv/bin/python" ]]; then
  echo "venv/bin/python not found; run bash toolforge/setup.sh inside a Toolforge job first" >&2
  exit 1
fi
if ! command -v toolforge >/dev/null 2>&1; then
  echo "toolforge CLI not found; run this as the tool account" >&2
  exit 1
fi

tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
# Make jobs.yaml point at this actual checkout (the repo default assumes the
# tool home is the project root; this deployment uses an app/ subdirectory).
sed -E \
  -e "s#/data/project/zhwiki-vandal-bot/app/#${PROJECT_DIR}/#g" \
  -e "s#/data/project/zhwiki-vandal-bot/#${PROJECT_DIR}/#g" \
  toolforge/jobs.yaml > "$tmp"

toolforge jobs load "$tmp"

# Remove the old weekly job name after the monthly migration.
if toolforge jobs show weekly-retrain >/dev/null 2>&1; then
  toolforge jobs delete weekly-retrain
  echo "removed legacy job: weekly-retrain"
fi

toolforge jobs list
