#!/usr/bin/env bash
# One-time / after-pull setup for a Toolforge tool account.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "project: $PROJECT_DIR"
python3 --version

if [[ ! -d venv ]]; then
  python3 -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate
python -m pip install --upgrade pip wheel
if compgen -G "vendor/wheels/*.whl" > /dev/null; then
  python -m pip install --no-index --find-links vendor/wheels -r requirements.txt
else
  python -m pip install -r requirements.txt
fi

mkdir -p data reports
if [[ ! -f config/config.toml ]]; then
  echo "ERROR: config/config.toml missing (it ships with the repo; do not delete it)" >&2
  exit 1
fi
echo "config/config.toml present (shipped default: GBDT, dry_run=true)"
if [[ ! -f data/sections.jsonl ]]; then
  echo "warning: data/sections.jsonl missing; GBDT retraining will need it" >&2
fi

chmod +x toolforge/run-bot.sh toolforge/run-web.sh toolforge/run-retrain.sh toolforge/trial-mode.sh toolforge/start.sh toolforge/end.sh toolforge/setup.sh
python -m vandalbot.daemon --config config/config.toml --check || true
echo
echo "model artifacts:"
python - <<'PY2'
from pathlib import Path
for name in ("artifacts", "artifacts_gbdt"):
    d = Path(name)
    print(f"  {name}: " + ("ok" if d.exists() else "MISSING (upload with toolforge/upload_artifacts.sh)"))
PY2
echo
echo "next:"
echo "  1. edit config/config.toml (user_agent, run_page, auth mode; keep dry_run=true)"
echo "  2. create envvars: toolforge envvars create ZWVB_OAUTH_TOKEN"
echo "  3. upload models: bash toolforge/upload_artifacts.sh"
echo "  4. load jobs: toolforge jobs load toolforge/jobs.yaml"
