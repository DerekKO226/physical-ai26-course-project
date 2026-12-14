#!/usr/bin/env bash
# Use ACT-Eric's pinned training code (credit Eric Hong) in a separate recording tree.
# Usage: bash scripts/smolvla/collect_act6.sh [check|pilot|base|extra]
set -eo pipefail
cd "$(dirname "$0")/../.."
rev=94cb8b11c73985acafd9d5f3c70f0e379c23ff8b
case "${1:-check}" in
  check) seed=1; demos=0 ;;
  pilot) seed=3; demos=8 ;;
  base) seed=1; demos=48 ;;
  extra) seed=2; demos=152 ;;
  *) echo "Expected check, pilot, base or extra" >&2; exit 2 ;;
esac
git cat-file -e "$rev^{commit}" || { echo "Fetch origin ACT-Eric first" >&2; exit 1; }
mkdir -p "$HOME/pai_jobs"
job=$(mktemp -d "$HOME/pai_jobs/smol_act6_XXXXXXXX")
echo "$job"
trap 'echo $? > "$job/status"' EXIT
# Use the course's corrected control, reset and randomization implementation.
git archive HEAD packages/simulator | tar -x -C "$job"
src=packages/simulator/src/simulator
git archive "$rev" scripts/datagen/generate.py \
  "$src/datagen/state_machine/overrides.py" \
  "$src/datagen/state_machine/toy_blocks_collection.py" \
  "$src/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py" | tar -x -C "$job"
source scripts/sim_env.sh
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 HF_LEROBOT_HOME="$job/datasets"
export PYTHONPATH="$job/packages/simulator/src:${PYTHONPATH:-}"
python - "$job" <<'PY'
import importlib.util
from pathlib import Path
import sys
root = Path(sys.argv[1])
src = root / "packages/simulator/src/simulator"
assert Path(importlib.util.find_spec("simulator").origin).parent == src
template = (src / "tasks/template/single_arm_franka_cfg.py").read_text()
assert "set_franka_joint_damping(self.scene.robot" in template and "self.num_rerenders_on_reset = 5" in template
sm = src / "datagen/state_machine/toy_blocks_collection.py"
lines = sm.read_text().splitlines(keepends=True)
sm.write_text("".join(line for line in lines if ".write_joint_damping_to_sim(" not in line))
for path in [*src.rglob("*.py"), root / "scripts/datagen/generate.py"]:
    contents = path.read_text()
    if any(f"write_joint_{gain}_to_sim" in contents for gain in ("damping", "stiffness")):
        raise ValueError(f"Unexpected runtime gain override in {path}")
cfg = src / "tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py"
text = cfg.read_text()
old = '{"name": 0.99, "color": 0.01}'
assert text.count(old) == 1
cfg.write_text(text.replace(old, '{"name": 0.5, "color": 0.5}'))
for file in [cfg, root / "scripts/datagen/generate.py", src / "datagen/state_machine/toy_blocks_collection.py"]:
    compile(file.read_text(), str(file), "exec")
PY
args=(python "$job/scripts/datagen/generate.py" --task HCIS-ToyBlocksCollection-SingleArm-v0
  --num_demos "$demos" --num_envs 4 --seed "$seed" --device cuda:0 --enable_cameras --headless
  --record --use_lerobot_recorder --lerobot_dataset_repo_id "local/act6_${1:-check}"
  --lerobot_dataset_fps 60 --sm_const _PREGRASP_ALIGN_STEPS=30
  --sm_const _PREGRASP_DESCENT_STEPS=70 --sm_const _PREGRASP_PERTURB_MAX_M=0.03
  --sm_const '_PHASE_DURATIONS_PER_OBJECT=(190,60,30,100,200,50,30)'
  --sm_const "_GRASP_XY_OFFSET_PER_OBJECT={'green_block':(-0.011,-0.01),'blue_block':(-0.04,0.015),'red_block':(0.0,0.0)}")
printf '%q ' "${args[@]}" > "$job/command"
if (( demos == 0 )); then echo "Source check passed. No simulator launched."; exit 0; fi
exec 9>>"$HOME/pai_jobs/.gpu0_launch.lock"
flock -w 900 9
apps=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$apps" ]]; then
  [[ -n "${GPU0_RESIDENT_PID:-}" && "$apps" = "$GPU0_RESIDENT_PID" && $(ps -o user= -p "$apps" | xargs) = root ]] || exit 75
fi
timeout 10h "${args[@]}" >"$job/record.log" 2>&1
grep -q 'Completed all' "$job/record.log"
flock -u 9
.venv/bin/python - "$HF_LEROBOT_HOME/local/act6_$1" "$demos" <<'PY'
import json, sys
from pathlib import Path
import pyarrow.parquet as pq
from collections import Counter
root = Path(sys.argv[1])
info = json.loads((root / "meta/info.json").read_text())
n = info["total_episodes"]
assert n >= int(sys.argv[2]) * 0.9 and info["fps"] == 60
ep = pq.read_table(root / "meta/episodes", columns=["length","tasks"])
assert ep["length"].to_pylist() == [2275] * n
counts = Counter(row[0] for row in ep["tasks"].to_pylist())
print(n, counts)
if n >= 40 and (len(counts) != 2 or min(counts.values()) < 0.3 * n):
    raise ValueError("Check instruction coverage before training")
PY
