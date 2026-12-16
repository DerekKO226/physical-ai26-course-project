#!/usr/bin/env bash
# Run the GR00T toy-blocks experiment end to end on free-tier Colab T4s, surviving reclaimed VMs:
# 03_fetch (published dataset) -> 04_train -> 06_benchmark -> 05_rollout (one chunk per seed).
#
# Resumes from local state, so it can be restarted at any time:
#   dataset done   <=> artifacts/dataset_<DATASET>.json pulled and the dataset is on the current VM
#   training done  <=> checkpoints/groot_toyblocks_t4_<TAG>/pretrained_model exists (pulled)
#   benchmark done <=> artifacts/offline_<TAG>.json
#   rollout done   <=> artifacts/rollout_<TAG>_s<seed>.json, for each seed of ROLLOUT_SEEDS
# A new VM is set up (01_setup), then the pulled checkpoint and RTX shader cache are pushed back
# (sync_state.sh push) and the dataset is downloaded again. T4 allocation is retried every RETRY_S
# seconds while the free tier refuses. Artifacts are pulled after every stage, and every PULL_EVERY_S
# during a rollout, so a reclaimed VM loses at most a few episodes.
#
# Usage: bash scripts/colab/pipeline.sh     (parameters via environment; the defaults are the run in RESULTS.md)
set -uo pipefail
SESSION="${SESSION:-t4}"
HF_DATASET="${HF_DATASET:-Eric-Hong/toyblocks-collection-act-v6}"
HF_REVISION="${HF_REVISION:-288aa9f868a1099ad164ba37af6ddb2e6f397881}"
DATASET="${DATASET:-toyblocks-v6}"
STEPS="${STEPS:-2000}"; SAVE_FREQ="${SAVE_FREQ:-500}"; BATCH="${BATCH:-8}"; HOLDOUT="${HOLDOUT:-2}"
EVAL_ROUNDS="${EVAL_ROUNDS:-5}"; HORIZON="${HORIZON:-16}"; TAG="${TAG:-v6}"
ROLLOUT_SEEDS="${ROLLOUT_SEEDS:-42 0}"; PULL_EVERY_S="${PULL_EVERY_S:-300}"
RETRY_S="${RETRY_S:-600}"; MAX_TRIES="${MAX_TRIES:-3}"
export SKIP_PUSH="${SKIP_PUSH:-}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
C="${ROOT}/scripts/colab"
ART="${ROOT}/experiments/groot_toy_blocks/artifacts"
JOB="groot_toyblocks_t4_${TAG}"
cd "${ROOT}"

log() { echo "[pipeline $(date -u +%H:%M:%S)] $*"; }
q() { "$@" > >(grep -v "new version\|update\|silence") 2>&1; }   # colab CLI without update nags; keeps "$@"'s status
# Colab allows one SSH connection per runtime: every SSH user (this script, the sync/pull helpers)
# takes this lock, so a refused second connection is never mistaken for a lost VM.
LOCK="${ROOT}/.colab_state/ssh.lock"; mkdir -p "${ROOT}/.colab_state"
L() { flock "${LOCK}" "$@"; }
remote() { L colab ssh -s "${SESSION}" -- bash -c "$1" </dev/null 2>/dev/null; }
alive() {   # listed and reachable; a VM is only declared lost after 3 failed probes over ~1 min
    colab sessions 2>/dev/null | grep -q "\[${SESSION}\]" || return 1
    for d in 0 20 40; do sleep "${d}"; remote true && return 0; done
    return 1
}

export_history() {
    colab log -s "${SESSION}" -o "${ROOT}/experiments/groot_toy_blocks/runs/session_history_${SESSION}.ipynb" \
        >/dev/null 2>&1 || true
}

ensure_vm() {
    while ! alive; do
        log "allocating a T4 (${SESSION})"
        colab stop -s "${SESSION}" >/dev/null 2>&1 || true
        if colab new -s "${SESSION}" --gpu T4 >/dev/null 2>&1 && alive; then
            log "T4 allocated"
            break
        fi
        log "no T4 available; retrying in ${RETRY_S}s"
        sleep "${RETRY_S}"
    done
    if ! remote "test -f /content/.pipeline_ready"; then
        log "setting up the VM"
        q L bash "${C}/push_repo.sh" "${SESSION}" || return 1
        bash "${C}/run_stage.sh" "${SESSION}" 01_setup || return 1
        remote "test -x /content/physicalai/.venv-sim/bin/python" || return 1
        q L bash "${C}/sync_state.sh" push "${SESSION}" || return 1
        remote "touch /content/.pipeline_ready"
        log "VM ready"
    fi
}

pull() { q L bash "${C}/pull_artifacts.sh" "${SESSION}" || true; export_history; }

# run_until <check command> <stage> [KEY=VALUE ...]: run a stage until its check passes (MAX_TRIES)
# PULL_DURING=1: also pull artifacts + outputs/rollout every PULL_EVERY_S while the stage runs.
run_until() {
    local check="$1"; shift
    for try in $(seq 1 "${MAX_TRIES}"); do
        eval "${check}" && return 0
        ensure_vm || { log "VM setup failed (try ${try})"; continue; }
        log "stage $* (try ${try})"
        local puller=""
        if [ "${PULL_DURING:-0}" = 1 ]; then
            ( while sleep "${PULL_EVERY_S}"; do q L bash "${C}/pull_artifacts.sh" "${SESSION}" --extra outputs/rollout >/dev/null 2>&1; done ) &
            puller=$!
        fi
        bash "${C}/run_stage.sh" "${SESSION}" "$@"
        [ -n "${puller}" ] && { kill "${puller}" 2>/dev/null; wait "${puller}" 2>/dev/null; }
        alive || { log "VM lost during $1"; continue; }
        pull   # the checks of most stages look at pulled artifacts
    done
    eval "${check}"
}

# ---- dataset: download + relabel + coverage check on the VM (a new VM has no dataset) -------------
remote_ds() { remote "test -f /content/physicalai/datasets/local/${DATASET}/meta/info.json"; }
fetch() {
    run_until "remote_ds && test -f ${ART}/dataset_${DATASET}.json" 03_fetch "DATASET=${DATASET}" \
        "HF_DATASET=${HF_DATASET}" "HF_REVISION=${HF_REVISION}" "TAG=${DATASET}"
}
log "dataset: ${HF_DATASET}@${HF_REVISION} -> local/${DATASET}"

# ---- training -------------------------------------------------------------------------------------
# Training saves a checkpoint every SAVE_FREQ steps on the VM; it is pulled right after training
# (a pull during training needs host RAM the run does not have). Later stages use the VM's
# checkpoint or, on a new VM, the pulled one pushed back.
remote_ckpt() { remote "test -f /content/physicalai/outputs/train/${JOB}/checkpoints/last/pretrained_model/model.safetensors"; }
remote_step() { remote "basename \$(readlink -f /content/physicalai/outputs/train/${JOB}/checkpoints/last) 2>/dev/null"; }
local_step() { cat "checkpoints/${JOB}/step.txt" 2>/dev/null; }
pull_new_ckpt() {
    local s; s="$(remote_step)"
    [ -n "${s}" ] && [ "${s}" != "$(local_step)" ] && remote_ckpt && \
        { log "pulling checkpoint step ${s}"; q L bash "${C}/sync_state.sh" pull-ckpt "${SESSION}" "${JOB}"; }
}
if [ -f "checkpoints/${JOB}/pretrained_model/model.safetensors" ]; then
    log "training: using the pulled checkpoint (step $(local_step))"
else
    for try in $(seq 1 "${MAX_TRIES}"); do
        remote_ckpt && break
        fetch || continue   # a VM lost mid-training is replaced by one without the dataset
        run_until "remote_ckpt" 04_train "DATASET=${DATASET}" "STEPS=${STEPS}" "SAVE_FREQ=${SAVE_FREQ}" "BATCH=${BATCH}" \
            "HOLDOUT=${HOLDOUT}" "TAG=${TAG}" FRESH=1 && break
    done
    remote_ckpt || { log "training failed"; exit 1; }
    log "model: checkpoint $(remote_step) on the VM"
    pull
    pull_new_ckpt || log "WARNING: checkpoint pull failed (retried at the end)"
fi

# ---- testing: offline benchmark first (cheap), then the closed-loop rollout one seed at a time ----
if ! test -f "${ART}/offline_${TAG}.json"; then ensure_vm && { remote_ds || fetch; }; fi
run_until "test -f ${ART}/offline_${TAG}.json" 06_benchmark "DATASET=${DATASET}" "TAG=${TAG}" "HOLDOUT=${HOLDOUT}" || log "benchmark failed"
pull
for seed in ${ROLLOUT_SEEDS}; do
    PULL_DURING=1 run_until "test -f ${ART}/rollout_${TAG}_s${seed}.json" 05_rollout "DATASET=${DATASET}" "TAG=${TAG}" \
        "SEED=${seed}" "EVAL_ROUNDS=${EVAL_ROUNDS}" "HORIZON=${HORIZON}" || log "rollout seed ${seed} failed"
    pull
done
# the probe reads dataset frames: a new VM needs the dataset first
if ! test -f "${ART}/probe_${TAG}.json"; then ensure_vm && { remote_ds || fetch; }; fi
run_until "test -f ${ART}/probe_${TAG}.json" 07_probe "DATASET=${DATASET}" "TAG=${TAG}" || log "probe failed"
pull
pull_new_ckpt || log "WARNING: checkpoint pull failed (the model is only on the VM)"
log "done"
