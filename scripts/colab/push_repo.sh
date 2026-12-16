#!/usr/bin/env bash
# Ship the current local branch (committed state) to a Colab session as a git
# bundle, and check it out at /content/physicalai. Nothing is pushed to any
# git remote; the bundle only travels over the Colab session.
#
# Usage: bash scripts/colab/push_repo.sh <session-name>
set -euo pipefail
SESSION="${1:?usage: push_repo.sh <session-name>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BRANCH="$(git -C "${ROOT}" rev-parse --abbrev-ref HEAD)"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# Only what the VM lacks: nothing when it is at our HEAD, else the commits since its HEAD (a full bundle
# for a new VM). Sent over SSH: `colab upload` timed out on a 13 MB bundle when the VM's inbound link
# ran at ~70 KB/s (2026-12-15), while SSH stdin got it through intact.
REMOTE_HEAD="$(colab ssh -s "${SESSION}" -- bash -c "git -C /content/physicalai rev-parse HEAD 2>/dev/null" </dev/null 2>/dev/null | tail -1)"
if [ "${REMOTE_HEAD}" = "$(git -C "${ROOT}" rev-parse HEAD)" ]; then
    echo "VM checkout already at $(git -C "${ROOT}" rev-parse --short HEAD)"
    exit 0
fi
range="${BRANCH}"
if [ -n "${REMOTE_HEAD}" ] && git -C "${ROOT}" merge-base --is-ancestor "${REMOTE_HEAD}" HEAD 2>/dev/null; then
    range="${REMOTE_HEAD}..${BRANCH}"
fi
git -C "${ROOT}" bundle create "${TMP}/repo.bundle" "${range}" >/dev/null 2>&1
echo "bundle: ${range} @ $(git -C "${ROOT}" rev-parse --short HEAD) ($(du -h "${TMP}/repo.bundle" | cut -f1))"
colab ssh -s "${SESSION}" -- bash -c "cat > /content/repo.bundle" < "${TMP}/repo.bundle"

colab ssh -s "${SESSION}" -- bash -s "${BRANCH}" <<'EOF'
set -euo pipefail
BRANCH="$1"
cd /content
if [ ! -d physicalai/.git ]; then
    git clone -q --branch "${BRANCH}" repo.bundle physicalai
else
    git -C physicalai fetch -q /content/repo.bundle "${BRANCH}"
    # -f: files the VM generated (e.g. artifacts later committed locally) may be overwritten.
    git -C physicalai checkout -q -f -B "${BRANCH}" FETCH_HEAD
fi
cd physicalai
# The submodule URL in .gitmodules is public (github.com/isaac-sim/IsaacLab).
git submodule update --init --recursive -q
echo "VM checkout: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
EOF
