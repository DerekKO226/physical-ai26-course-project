#!/usr/bin/env bash
# Move the state that must survive a reclaimed free-tier Colab VM between the VM and this machine.
#
#   bash scripts/colab/sync_state.sh pull-cache <session>             # Isaac Sim RTX shader caches -> local
#   bash scripts/colab/sync_state.sh pull-ckpt  <session> <job>       # trained checkpoint (2.6 GB) -> local
#   bash scripts/colab/sync_state.sh push       <session>             # local shader cache + checkpoints -> VM
#
# Local copies live in checkpoints/ (git-ignored) and in
# .colab_state/shader_cache.tgz (git-ignored). The shader cache spares a new VM the ~25 min RTX
# pipeline compilation of the first Isaac Sim start (valid for the same driver/GPU).
set -euo pipefail
CMD="${1:?pull-cache|pull-ckpt|push}"
SESSION="${2:?session}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STATE="${ROOT}/.colab_state"
mkdir -p "${STATE}" "${ROOT}/checkpoints"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT
VM=/content/physicalai
CACHE_PATHS="/root/.cache/ov /root/.nv /var/tmp/OptixCache_root ${VM}/.venv-sim/lib/python3.11/site-packages/isaacsim/kit/cache"

remote_tar() {  # remote_tar <tgz on VM> <tar args...>: build a tarball on the VM and download it
    local out="$1"; shift
    colab ssh -s "${SESSION}" -- env TAR_MODE="${TAR_MODE:-czf}" bash -s "${out}" "$@" <<'EOF'
set -euo pipefail
out="$1"; shift
mkdir -p "$(dirname "${out}")"
tar "${TAR_MODE:-czf}" "${out}" "$@" 2>/dev/null || [ $? -eq 1 ]   # exit 1 = "file changed as we read it": fine for caches
EOF
    colab download -s "${SESSION}" "${out}" "${TMP}/x.tgz" >/dev/null
}

case "${CMD}" in
pull-cache)
    # shellcheck disable=SC2086
    remote_tar /content/pull/shader_cache.tgz -P ${CACHE_PATHS}
    mv "${TMP}/x.tgz" "${STATE}/shader_cache.tgz"
    echo "pulled shader cache: $(du -h "${STATE}/shader_cache.tgz" | cut -f1)"
    ;;
pull-ckpt)
    JOB="${3:?job name}"
    # One tar stream over SSH, checked by SHA-256 (up to 3 tries). `colab download` passes files through the
    # VM's jupyter-server, which holds them in RAM: a 2.6 GB checkpoint once drove it to 12 GB and the OOM
    # killer took a running training with it. SSH streams (~7 MB/s VM -> here on 2026-12-15) need no buffer.
    CK=${VM}/outputs/train/${JOB}/checkpoints/last
    STEP="$(colab ssh -s "${SESSION}" -- bash -c "basename \$(readlink -f ${CK})" </dev/null | tail -1)"
    WANT="$(colab ssh -s "${SESSION}" -- bash -c "sha256sum ${CK}/pretrained_model/model.safetensors | cut -c1-64" </dev/null | tail -1)"
    for try in 1 2 3; do
        rm -rf "${TMP}/ck" && mkdir -p "${TMP}/ck"
        colab ssh -s "${SESSION}" -- bash -c "tar cf - -C ${CK} pretrained_model" </dev/null | tar xf - -C "${TMP}/ck" || true
        GOT="$(sha256sum "${TMP}/ck/pretrained_model/model.safetensors" 2>/dev/null | cut -c1-64)"
        [ -n "${WANT}" ] && [ "${GOT}" = "${WANT}" ] && break
        echo "checkpoint stream try ${try}: sha256 mismatch (${GOT:-none} != ${WANT})" >&2
        GOT=""
    done
    [ -n "${GOT}" ] || { echo "checkpoint pull failed" >&2; exit 1; }
    rm -rf "${ROOT}/checkpoints/${JOB}/pretrained_model"
    mkdir -p "${ROOT}/checkpoints/${JOB}"
    mv "${TMP}/ck/pretrained_model" "${ROOT}/checkpoints/${JOB}/"
    echo "${STEP}" > "${ROOT}/checkpoints/${JOB}/step.txt"
    echo "pulled checkpoint ${JOB} step ${STEP} (sha256 ${GOT:0:12}): $(du -sh "${ROOT}/checkpoints/${JOB}" | cut -f1)"
    ;;
push)
    # SKIP_PUSH=cache: leave the shader cache out (a slow inbound link). The dataset is not pushed:
    # 03_fetch downloads it on the VM.
    items=()
    for c in "${ROOT}"/checkpoints/groot_toyblocks_t4_*/; do
        [ -d "${c}pretrained_model" ] && items+=("checkpoints/$(basename "${c}")")
    done
    if [ ${#items[@]} -gt 0 ]; then
        tar czf "${TMP}/state.tgz" -C "${ROOT}" "${items[@]}"
        colab upload -s "${SESSION}" "${TMP}/state.tgz" /content/state.tgz >/dev/null
        colab ssh -s "${SESSION}" -- bash -c "mkdir -p ${VM} && tar xzf /content/state.tgz -C ${VM} && rm /content/state.tgz" </dev/null
        echo "pushed: ${items[*]}"
    fi
    if [ -f "${STATE}/shader_cache.tgz" ] && [[ ",${SKIP_PUSH:-}," != *,cache,* ]]; then
        # Optional: without it the first Isaac Sim start compiles shaders (~25 min), so a failure is not fatal.
        if colab upload -s "${SESSION}" "${STATE}/shader_cache.tgz" /content/shader_cache.tgz >/dev/null &&
            colab ssh -s "${SESSION}" -- bash -c "tar xzPf /content/shader_cache.tgz && rm /content/shader_cache.tgz" </dev/null; then
            echo "pushed shader cache"
        else
            echo "WARNING: shader cache push failed; the first Isaac Sim start will compile shaders" >&2
        fi
    fi
    ;;
*) echo "unknown command ${CMD}" >&2; exit 2 ;;
esac
