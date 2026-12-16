#!/usr/bin/env bash
# Copy the experiment's artifacts (metrics JSON, figures, rollout logs) and the raw stage logs from the
# Colab VM into experiments/groot_toy_blocks/{artifacts,runs/vm_logs}. Large files (datasets,
# checkpoints) stay on the VM unless listed with --extra.
#
# Usage: bash scripts/colab/pull_artifacts.sh <session> [--extra <remote path relative to the repo> ...]
set -euo pipefail
SESSION="${1:?usage: pull_artifacts.sh <session> [--extra PATH ...]}"
shift
extra=()
while [ $# -gt 0 ]; do
    case "$1" in --extra) extra+=("$2"); shift 2 ;; *) echo "unknown argument $1" >&2; exit 2 ;; esac
done
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../experiments/groot_toy_blocks" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

colab ssh -s "${SESSION}" -- bash -s "${extra[@]}" <<'EOF'
set -euo pipefail
cd /content/physicalai
mkdir -p /content/pull && rm -f /content/pull/pull.tgz
paths=(experiments/groot_toy_blocks/artifacts)
for p in "$@"; do paths+=("$p"); done
tar czf /content/pull/pull.tgz "${paths[@]}" -C /content logs
EOF
colab download -s "${SESSION}" /content/pull/pull.tgz "${TMP}/pull.tgz" >/dev/null
mkdir -p "${TMP}/x" "${EXP}/runs/vm_logs"
tar xzf "${TMP}/pull.tgz" -C "${TMP}/x"
cp -r "${TMP}/x/experiments/groot_toy_blocks/artifacts/." "${EXP}/artifacts/"
cp -r "${TMP}/x/logs/." "${EXP}/runs/vm_logs/"
for p in "${extra[@]}"; do
    mkdir -p "$(dirname "${EXP}/../../${p}")"
    cp -r "${TMP}/x/${p}" "$(dirname "${EXP}/../../${p}")/"
done
echo "pulled: $(ls "${EXP}/artifacts" | wc -l) artifact files, $(ls "${EXP}/runs/vm_logs" | wc -l) VM logs ${extra[*]:-}"
