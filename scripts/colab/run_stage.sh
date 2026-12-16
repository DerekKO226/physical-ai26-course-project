#!/usr/bin/env bash
# Execute one stage notebook of experiments/groot_toy_blocks on a Colab session and file the
# executed copy (with all outputs) under runs/ as the record of the run.
#
# Usage: bash scripts/colab/run_stage.sh <session> <stage> [KEY=VALUE ...]
#   e.g. bash scripts/colab/run_stage.sh t4 04_train STEPS=2000 TAG=v6
# The KEY=VALUE pairs become environment variables of the notebook's kernel (the notebooks read their
# parameters from os.environ). Output: runs/<stage>[_<label>]_<UTC timestamp>.ipynb and .log
#
# COLAB_RUN=nbconvert (default): the notebook runs ON the VM, detached (`nohup jupyter nbconvert --execute`,
# fresh kernel), and this script polls it over SSH every POLL_S seconds. A dropped client connection
# (`colab exec` lost it 10 min into a setup on 2026-12-15) then costs nothing, and a retry of the same stage
# attaches to the run still going instead of restarting it. The notebook is the VM's checkout (push_repo.sh).
# COLAB_RUN=exec: the former `colab exec -f` path (the notebook is sent from here; dies with the connection).
set -uo pipefail
SESSION="${1:?usage: run_stage.sh <session> <stage> [KEY=VALUE ...]}"
STAGE="${2:?stage, e.g. 04_train}"
shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP="${ROOT}/experiments/groot_toy_blocks"
NB="${EXP}/notebooks/${STAGE}.ipynb"
[ -f "${NB}" ] || { echo "no notebook ${NB}" >&2; exit 2; }
MODE="${COLAB_RUN:-nbconvert}"
POLL_S="${POLL_S:-60}"
LOCK="${ROOT}/.colab_state/ssh.lock"; mkdir -p "${ROOT}/.colab_state"

envs=()
label=""
for kv in "$@"; do
    envs+=(--env "${kv}")
    case "${kv}" in TAG=*) label="_${kv#TAG=}" ;; SMOKE=1) label="_smoke" ;; esac
done
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
base="${EXP}/runs/${STAGE}${label}_${stamp}"
mkdir -p "${EXP}/runs"
echo "[run_stage] ${STAGE} on ${SESSION} $* -> ${base}.ipynb (${MODE})"

if [ "${MODE}" = exec ]; then
    # Every stage starts in a fresh kernel: --env values and variables would otherwise persist from
    # the previous stage (the session's kernel is shared by all colab exec calls).
    colab restart-kernel -s "${SESSION}" >/dev/null 2>&1 || echo "[run_stage] warning: kernel restart failed" >&2
    (cd "${EXP}/notebooks" && colab exec -s "${SESSION}" --timeout 0 -f "${STAGE}.ipynb" "${envs[@]}") \
        > "${base}.log" 2>&1
    rc=$?
    out="${EXP}/notebooks/${STAGE}_output.ipynb"
    [ -f "${out}" ] && mv "${out}" "${base}.ipynb"
    echo "[run_stage] exit ${rc}; notebook: ${base}.ipynb"
    exit "${rc}"
fi

r() { flock "${LOCK}" colab ssh -s "${SESSION}" -- bash -c "$1" </dev/null 2>/dev/null; }
key="${STAGE}${label}"                       # one run per stage+label on the VM at a time
RUNS=/content/stage_runs
envline="$(printf '%q ' "$@")"
# start, unless the same stage is still running there (a retry after a lost connection: attach to it)
started="$(r "mkdir -p ${RUNS}; cd /content/physicalai/experiments/groot_toy_blocks/notebooks || exit 3
if [ -f ${RUNS}/${key}.pid ] && kill -0 \$(cat ${RUNS}/${key}.pid) 2>/dev/null; then echo attach:\$(cat ${RUNS}/${key}.name); exit 0; fi
name=${key}_${stamp}; echo \${name} > ${RUNS}/${key}.name; rm -f ${RUNS}/\${name}.rc
nohup env ${envline} bash -c 'jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=python3 --output ${RUNS}/'\${name}'.ipynb ${STAGE}.ipynb; echo \$? > ${RUNS}/'\${name}'.rc' \
    > ${RUNS}/\${name}.log 2>&1 &
echo \$! > ${RUNS}/${key}.pid; echo start:\${name}")"
case "${started}" in
    attach:*) name="${started#attach:}"; echo "[run_stage] attached to ${name}, still running on the VM" ;;
    start:*) name="${started#start:}" ;;
    *) echo "[run_stage] could not start ${STAGE} on the VM: '${started}'" >&2; exit 1 ;;
esac
# wait for the rc file; the notebook's own logs (/content/logs) are what pull_artifacts.sh collects
fails=0
while sleep "${POLL_S}"; do
    st="$(r "if [ -f ${RUNS}/${name}.rc ]; then echo rc:\$(cat ${RUNS}/${name}.rc); \
             elif kill -0 \$(cat ${RUNS}/${key}.pid) 2>/dev/null; then echo running; else echo gone; fi")"
    case "${st}" in
        rc:*) rc="${st#rc:}"; break ;;
        running) fails=0 ;;
        gone) rc=1; echo "[run_stage] ${name}: process gone without an exit code" >&2; break ;;
        *) fails=$((fails + 1)); [ "${fails}" -ge 10 ] && { echo "[run_stage] VM unreachable for 10 polls" >&2; exit 1; } ;;
    esac
done
# the executed notebook (a few MB at most) and nbconvert's own output, over SSH
flock "${LOCK}" colab ssh -s "${SESSION}" -- bash -c "cat ${RUNS}/${name}.ipynb" </dev/null > "${base}.ipynb" 2>/dev/null \
    || echo "[run_stage] warning: executed notebook not fetched" >&2
flock "${LOCK}" colab ssh -s "${SESSION}" -- bash -c "cat ${RUNS}/${name}.log" </dev/null > "${base}.log" 2>/dev/null || true
[ -s "${base}.ipynb" ] || rm -f "${base}.ipynb"
echo "[run_stage] exit ${rc}; notebook: ${base}.ipynb"
exit "${rc}"
