#!/usr/bin/env bash
# Toggle policy.trial_mode and restart the patrol worker.
# Usage: bash toolforge/trial-mode.sh off|on
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="$PROJECT_DIR/config/config.toml"
MODE="${1:-}"

case "$MODE" in
  off) VALUE="false" ;;
  on)  VALUE="true" ;;
  *)
    echo "usage: bash toolforge/trial-mode.sh off|on" >&2
    exit 2
    ;;
esac

if [[ ! -f "$CONFIG" ]]; then
  echo "config not found: $CONFIG" >&2
  exit 1
fi
if ! grep -qE '^[[:space:]]*trial_mode[[:space:]]*=[[:space:]]*(true|false)' "$CONFIG"; then
  echo "trial_mode setting not found in $CONFIG" >&2
  exit 1
fi

if grep -qE '^[[:space:]]*dry_run[[:space:]]*=[[:space:]]*true' "$CONFIG" && [[ "$MODE" == "off" ]]; then
  echo "WARNING: dry_run=true; the bot will still not write after trial mode is disabled." >&2
fi

tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
sed -E "s/^([[:space:]]*trial_mode[[:space:]]*=[[:space:]]*)true/\1${VALUE}/; s/^([[:space:]]*trial_mode[[:space:]]*=[[:space:]]*)false/\1${VALUE}/" \
  "$CONFIG" > "$tmp"

# Keep the file valid TOML before replacing the live config.
if command -v python3 >/dev/null 2>&1; then
  python3 -c 'import sys, tomllib; tomllib.load(open(sys.argv[1], "rb"))' "$tmp"
fi
mv "$tmp" "$CONFIG"

echo "trial mode set to: $VALUE"
grep -nE '^[[:space:]]*(dry_run|trial_mode)[[:space:]]*=' "$CONFIG"

if command -v toolforge >/dev/null 2>&1; then
  toolforge jobs restart vandal-bot
  echo "restarted vandal-bot"
else
  echo "WARNING: toolforge CLI not found; config changed but job was not restarted." >&2
fi
