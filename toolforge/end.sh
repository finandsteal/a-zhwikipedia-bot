#!/usr/bin/env bash
# Stop the bot, annotator and monthly retraining jobs.
set -euo pipefail

if ! command -v toolforge >/dev/null 2>&1; then
  echo "toolforge CLI not found; run this as the tool account" >&2
  exit 1
fi

JOBS=(vandal-bot annotator monthly-retrain candidate-evaluator weekly-retrain)
for job in "${JOBS[@]}"; do
  if toolforge jobs show "$job" >/dev/null 2>&1; then
    toolforge jobs delete "$job"
    echo "deleted: $job"
  else
    echo "not found: $job"
  fi
done

toolforge jobs list || true
