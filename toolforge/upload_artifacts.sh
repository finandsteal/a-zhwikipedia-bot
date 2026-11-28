#!/usr/bin/env bash
# Copy model artifacts to the tool account's persistent NFS (/data/project/<tool>).
# Usage: bash toolforge/upload_artifacts.sh zhwiki-vandal-bot
set -euo pipefail

TOOL="${1:-zhwiki-vandal-bot}"
HOST="login.toolforge.org"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="/data/project/${TOOL}/zhwiki-vandal-bot"
SSH="ssh"

echo "tool: ${TOOL}"
echo "from: ${PROJECT_DIR}"
echo "to:   ${HOST}:${DEST}"

if [ ! -d "${PROJECT_DIR}/artifacts" ]; then
  echo "ERROR: ${PROJECT_DIR}/artifacts is missing (train first)" >&2
  exit 1
fi

read -r -p "Type the tool name again to confirm: " CONFIRM
if [ "${CONFIRM}" != "${TOOL}" ]; then
  echo "aborted" >&2
  exit 1
fi

${SSH} "${HOST}" "mkdir -p '${DEST}/artifacts' '${DEST}/artifacts_gbdt' '${DEST}/artifacts_transformer'"

# Model files are small (~11 MB); copy only what the daemon loads.
${SSH} "${HOST}" "cat > '${DEST}/artifacts/model.npz'" < "${PROJECT_DIR}/artifacts/model.npz"
${SSH} "${HOST}" "cat > '${DEST}/artifacts/vocab.json'" < "${PROJECT_DIR}/artifacts/vocab.json"
${SSH} "${HOST}" "cat > '${DEST}/artifacts/feature_meta.json'" < "${PROJECT_DIR}/artifacts/feature_meta.json"
${SSH} "${HOST}" "cat > '${DEST}/artifacts/thresholds.json'" < "${PROJECT_DIR}/artifacts/thresholds.json"

for f in model.joblib feature_meta.json thresholds.json; do
  if [ -f "${PROJECT_DIR}/artifacts_gbdt/${f}" ]; then
    ${SSH} "${HOST}" "cat > '${DEST}/artifacts_gbdt/${f}'" < "${PROJECT_DIR}/artifacts_gbdt/${f}"
  fi
done

echo "uploaded. verify with:"
echo "  ssh ${HOST} 'ls -l ${DEST}/artifacts'"
