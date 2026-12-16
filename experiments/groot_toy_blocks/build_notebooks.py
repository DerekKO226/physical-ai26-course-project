"""Generate the stage notebooks of the GR00T toy-blocks experiment.

Each notebook is executed on a Colab VM by scripts/colab/run_stage.sh, which
files the executed copy under runs/ as the record of the run. Keeping the cells here (instead of editing
.ipynb JSON by hand) keeps them reviewable in diffs.

Usage: python experiments/groot_toy_blocks/build_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB_DIR = HERE / "notebooks"

HELPERS = r'''# @title helpers (shared by every stage notebook)
import json, os, shlex, subprocess, sys, time
from pathlib import Path

REPO = Path("/content/physicalai")
ART = REPO / "experiments/groot_toy_blocks/artifacts"
LOGS = Path("/content/logs")
ART.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)
os.chdir(REPO)

HF_USER = "local"                      # datasets live in datasets/local/<name>; nothing is uploaded
DATASET = os.environ.get("DATASET", "toyblocks-v6")   # LeRobot repo id: local/<DATASET>
SIM = "source scripts/sim_env.sh >/dev/null && export PATH=$HOME/.local/bin:$PATH PYTHONUNBUFFERED=1 && "
T4 = "export PYTHONPATH=$PWD/scripts/colab/groot_t4:${PYTHONPATH:-} GROOT_T4_PATCH=1 && "

ALWAYS = ("Traceback", "Error", "ERROR", "error:", "Killed", "out of memory")

def sh(cmd, log=None, check=True, quiet_pattern=None, show=None):
    """Run a bash command, stream its output, tee it to LOGS/<log>, return (rc, seconds).

    quiet_pattern: lines containing any of these are not printed (still logged).
    show: if given, only lines containing one of these (or an error marker) are printed.
    """
    t0 = time.time()
    print(f"$ {cmd}", flush=True)
    fh = open(LOGS / log, "a") if log else None
    p = subprocess.Popen(["bash", "-lc", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, cwd=REPO)
    for line in p.stdout:
        if fh:
            fh.write(f"[+{time.time() - t0:8.1f}s] {line}")
        if quiet_pattern and any(q in line for q in quiet_pattern):
            continue
        if show is not None and not any(k in line for k in tuple(show) + ALWAYS):
            continue
        print(line, end="", flush=True)
    rc = p.wait()
    dt = time.time() - t0
    if fh:
        fh.close()
    print(f"[exit {rc} after {dt:.0f}s]", flush=True)
    if check and rc != 0:
        raise RuntimeError(f"command failed with exit code {rc}")
    return rc, dt

import threading

class GpuMonitor:
    """Samples GPU memory and host RAM every `period` seconds while a stage runs; keeps the peaks."""
    def __init__(self, period=2.0):
        self.period, self.peak_vram_mib, self.peak_ram_gib, self._stop = period, 0, 0.0, threading.Event()
    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True).stdout
                self.peak_vram_mib = max(self.peak_vram_mib, int(out.split()[0]))
                mem = dict(l.split(":", 1) for l in open("/proc/meminfo"))
                used = (int(mem["MemTotal"].split()[0]) - int(mem["MemAvailable"].split()[0])) / 2**20
                self.peak_ram_gib = max(self.peak_ram_gib, used)
            except Exception:
                pass
            self._stop.wait(self.period)
    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True); self._t.start(); return self
    def __exit__(self, *exc):
        self._stop.set(); self._t.join()
        print(f"[peak VRAM {self.peak_vram_mib} MiB, peak host RAM {self.peak_ram_gib:.1f} GiB]")

def save_metrics(name, data):
    path = ART / f"{name}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(data)
    path.write_text(json.dumps(old, indent=2, default=str))
    print(json.dumps(old, indent=2, default=str))
'''


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.strip("\n").splitlines(keepends=True),
    }


def notebook(cells: list[dict]) -> dict:
    cells = [dict(cell, id=f"cell-{i:02d}") for i, cell in enumerate(cells)]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


NOTEBOOKS: dict[str, list[dict]] = {}

# ---------------------------------------------------------------------------
NOTEBOOKS["01_setup"] = [
    md("""
# 01 Setup: Colab T4 VM for Isaac Sim + LeRobot GR00T

Bootstraps the VM with `scripts/colab/setup_colab_vm.sh`: registers the NVIDIA Vulkan ICD
(Colab ships the driver's RTX libraries but no ICD manifest), installs the apt libraries, and builds
`.venv-sim` (Isaac Sim 5.1, Isaac Lab, LeIsaac, LeRobot 0.4.4, GR00T dependencies) with the repository's
`scripts/install_sim_host.sh`.
"""),
    code(HELPERS),
    code("""# @title machine
sh("nvidia-smi; free -g; df -h /content; nproc; git log --oneline -1")"""),
    code("""# @title bootstrap (long: downloads ~20 GB on the first run)
rc, dt = sh("bash scripts/colab/setup_colab_vm.sh", log="01_setup.log",
            quiet_pattern=["Downloading", "Downloaded", " + ", "Prepared", "Built "])
save_metrics("setup", {"setup_seconds": round(dt)})"""),
    code(r'''# @title import check
sh(SIM + """python - <<'EOF'
import importlib.metadata as m, torch
for n in ("isaacsim", "isaaclab", "leisaac", "lerobot", "torch", "transformers", "peft", "flash_attn"):
    print(f"{n:13s} {m.version(n)}")
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability())
EOF""")
sh("du -sh .venv-sim; df -h /content")'''),
]

# ---------------------------------------------------------------------------
NOTEBOOKS["03_fetch"] = [
    md("""
# 03 Fetch: the teammates' published LeRobot dataset

Downloads a teammate's dataset from the Hugging Face Hub straight onto the VM (pinned revision). Then:

1. **Language relabel (`COLOR_SPLIT=1`)**: the evaluator refers to the blocks by name or by color, 50/50
   (`eval/toy_blocks_collection_eval.py`, `reference_weights`), but a dataset recorded with one fixed text has
   only the name form. GR00T is language-conditioned, so every odd episode is relabelled with the color form
   of the same instruction. The objects never change (bridge = green, cylinder = blue, triangle = red), so
   the two texts describe the same task.
2. **Statistics and coverage** of the evaluation distribution with `scripts/store.py verify` and this
   experiment's specs (`specs/`: block start areas, light bins, name/color references of the evaluator).
3. **Self-test of the rollout diagnostics** (`test_rollout_diag.py`, mock scene, no Isaac Sim), so a bug
   there shows up before a 10-minute-per-episode rollout.

Parameters: `HF_DATASET` (repo id), `HF_REVISION` (commit), `DATASET` (local name, `datasets/local/<DATASET>`),
`COLOR_SPLIT` (default 1).
"""),
    code(HELPERS),
    code(r'''# @title download (public dataset, no token needed)
HF_DATASET = os.environ["HF_DATASET"]
HF_REVISION = os.environ.get("HF_REVISION", "main")
DS_ROOT = REPO / "datasets" / HF_USER / DATASET
if not (DS_ROOT / "meta/info.json").exists():
    sh(SIM + f"""python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("{HF_DATASET}", repo_type="dataset", revision="{HF_REVISION}", local_dir="{DS_ROOT}.part", max_workers=4)
EOF
mv {DS_ROOT}.part {DS_ROOT}""", log="03_fetch.log", show=["Error"])
sh(f"du -sh {DS_ROOT}; rm -rf {DS_ROOT}/.cache")
info = json.loads((DS_ROOT / "meta/info.json").read_text())
print({k: info[k] for k in ("total_episodes", "total_frames", "fps", "codebase_version")})'''),
    code(r'''# @title relabel odd episodes with the color form of the instruction
import pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
NAME = "pick up the bridge, the cylinder and the triangle and place them into the storage box."
COLOR = "pick up the green object, the blue object and the red object and place them into the storage box."
tasks = pd.read_parquet(DS_ROOT / "meta/tasks.parquet")
print(tasks)
if os.environ.get("COLOR_SPLIT", "1") == "1" and COLOR not in tasks.index:
    assert list(tasks.index) == [NAME], tasks          # one task, the name form
    tasks.loc[COLOR] = 1                                # keeps the file's index name and dtype
    tasks.to_parquet(DS_ROOT / "meta/tasks.parquet")
    for f in sorted(DS_ROOT.glob("data/*/*.parquet")):  # pyarrow end to end: other columns keep their types
        t = pq.read_table(f)
        ti = pc.cast(pc.bit_wise_and(t["episode_index"], 1), t.schema.field("task_index").type)
        pq.write_table(t.set_column(t.schema.get_field_index("task_index"), "task_index", ti), f)
    for f in sorted(DS_ROOT.glob("meta/episodes/*/*.parquet")):
        e = pq.read_table(f)
        col = pa.array([[COLOR] if i % 2 else [NAME] for i in e["episode_index"].to_pylist()], type=e.schema.field("tasks").type)
        pq.write_table(e.set_column(e.schema.get_field_index("tasks"), "tasks", col), f)
    info["total_tasks"] = 2
    (DS_ROOT / "meta/info.json").write_text(json.dumps(info, indent=4))
df = pd.concat([pd.read_parquet(p, columns=["episode_index", "task_index"]) for p in sorted(DS_ROOT.glob("data/*/*.parquet"))])
per_task = df.groupby("task_index").episode_index.nunique().to_dict()
print(pd.read_parquet(DS_ROOT / "meta/tasks.parquet"), "\nepisodes per task_index:", per_task)
save_metrics(f"dataset_{DATASET}", {"hf_dataset": HF_DATASET, "hf_revision": HF_REVISION,
             "episodes": info["total_episodes"], "frames": info["total_frames"], "fps": info["fps"],
             "episodes_per_task_index": per_task,
             "relabel": "odd episodes -> color form" if per_task.get(1) else "none"})'''),
    code(r'''# @title load check: LeRobotDataset reads the relabelled dataset (one sample, both texts)
sh(SIM + f"""python - <<'EOF'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("{HF_USER}/{DATASET}", root="datasets/{HF_USER}/{DATASET}", episodes=[0, 1], video_backend="pyav")
for i in (0, len(ds) - 1):
    s = ds[i]
    print(int(s["episode_index"]), s["task"], {{k: tuple(v.shape) for k, v in s.items() if hasattr(v, "shape")}})
EOF""", log="03_fetch.log")'''),
    code(r'''# @title coverage of the evaluation distribution (store.py verify, this experiment's specs)
sh("export PATH=$HOME/.local/bin:$PATH && ([ -x .venv-dv/bin/python ] || uv venv -q .venv-dv --python 3.11) && "
   "uv pip install -q --python .venv-dv/bin/python -e packages/data_verification")
DV = ".venv-dv/bin/python scripts/store.py"
SPECS = " ".join(f"experiments/groot_toy_blocks/specs/{a}.ttl" for a in ("object_pose", "image_augmentation", "object_property"))
sh(f"rm -rf stores/{DATASET} && {DV} ingest --dataset datasets/{HF_USER}/{DATASET}", log="03_fetch_verify.log")
rc, _ = sh(f"COLUMNS=140 MPLBACKEND=Agg {DV} verify --store stores/{DATASET} --spec {SPECS}", log="03_fetch_verify.log", check=False)
sh(f"mkdir -p {ART}/store_{DATASET} && cp -r stores/{DATASET}/figures {ART}/store_{DATASET}/ 2>/dev/null; ls {ART}/store_{DATASET}/figures", check=False)
save_metrics(f"dataset_{DATASET}", {"verify_exit_code": rc})'''),
    code(r'''# @title self-test of the rollout diagnostics (mock scene)
sh(SIM + "python experiments/groot_toy_blocks/test_rollout_diag.py outputs/diag_test", log="03_fetch.log")'''),
]

# ---------------------------------------------------------------------------
NOTEBOOKS["04_train"] = [
    md("""
# 04 Train: GR00T N1.5 fine-tune on a Tesla T4

`lerobot-train --policy.type=groot` with the T4 patches of `scripts/colab/groot_t4` (SDPA instead of
FlashAttention 2, fp16 instead of bf16, half-precision frozen weights, fp32 trainable projector, fp16
GradScaler through `ACCELERATE_MIXED_PRECISION=fp16`). The LLM, the vision tower and the diffusion
transformer are frozen (`--policy.tune_diffusion_model=false`, as the repository recommends for 24 GB
GPUs); the action head's state/action encoders and decoder are trained. The last `HOLDOUT` episodes are
held out of training for the offline benchmark in 06.

Parameters: `STEPS` (default 3000), `SAVE_FREQ` (default `STEPS`: checkpoint every N steps, so a reclaimed
VM loses at most N steps once the checkpoint is pulled), `BATCH` (default 8), `HOLDOUT` (default 3), `TAG`,
`SMOKE=1` (20 steps, nothing kept).
"""),
    code(HELPERS),
    code(r'''# @title parameters
SMOKE = os.environ.get("SMOKE") == "1"
STEPS = 20 if SMOKE else int(os.environ.get("STEPS", "3000"))
SAVE_FREQ = int(os.environ.get("SAVE_FREQ", STEPS))  # mid-run checkpoints, pulled while training runs
BATCH = int(os.environ.get("BATCH", "8"))
HOLDOUT = int(os.environ.get("HOLDOUT", "3"))
TAG = os.environ.get("TAG", "smoke" if SMOKE else "main")
JOB = f"groot_toyblocks_t4_{TAG}"
OUT = REPO / "outputs/train" / JOB
info = json.loads((REPO / "datasets" / HF_USER / DATASET / "meta/info.json").read_text())
train_eps = list(range(info["total_episodes"] - HOLDOUT))
print(f"STEPS={STEPS} BATCH={BATCH} train episodes={len(train_eps)} holdout={HOLDOUT} out={OUT}")
if OUT.exists() and (SMOKE or os.environ.get("FRESH") == "1"):
    sh(f"rm -rf {OUT}")'''),
    code(r'''# @title train
args = [
    f"--dataset.repo_id={HF_USER}/{DATASET}", f"--dataset.root=datasets/{HF_USER}/{DATASET}",
    f"'--dataset.episodes={json.dumps(train_eps)}'",
    # .venv-sim's torchcodec 0.10 (cu128 build) needs CUDA NPP libraries that are not installed; PyAV decodes on the CPU.
    "--dataset.video_backend=pyav",
    "--policy.type=groot", "--policy.device=cuda", "--policy.push_to_hub=false",
    "--policy.tune_diffusion_model=false", "--policy.use_bf16=false",
    "--policy.n_action_steps=16", "--policy.warmup_ratio=0.01",
    f"--batch_size={BATCH}", f"--steps={STEPS}", f"--save_freq={SAVE_FREQ}", "--log_freq=10",
    "--num_workers=2", "--seed=1000", "--wandb.enable=false",
    f"--output_dir={OUT}", f"--job_name={JOB}",
]
cmd = SIM + T4 + "ACCELERATE_MIXED_PRECISION=fp16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True lerobot-train " + " ".join(args)
with GpuMonitor() as mon:
    rc, dt = sh(cmd, log=f"04_train_{TAG}.log", check=False,
                show=["step:", "groot-t4", "trainable", "num_learnable", "num_total", "Tune", "Start offline", "End of training", "Checkpoint", "cfg.steps"])'''),
    code(r'''# @title summary + loss curve
import re
log = (LOGS / f"04_train_{TAG}.log").read_text(errors="replace")
rows = [dict(step=int(m["step"].replace("K", "000")), loss=float(m["loss"]), updt=float(m["updt"]))
        for m in re.finditer(r"step:(?P<step>[\dK.]+)\S* .*?loss:(?P<loss>[\d.]+).*?updt_s:(?P<updt>[\d.]+)", log)]
learn = re.search(r"num_learnable_params=(\d+)\s*\((.*?)\)", log)
total = re.search(r"num_total_params=(\d+)\s*\((.*?)\)", log)
ckpt = OUT / "checkpoints/last/pretrained_model"
metrics = {
    "tag": TAG, "steps": STEPS, "batch_size": BATCH, "train_episodes": len(train_eps), "exit_code": rc,
    "wall_seconds": round(dt), "peak_vram_mib": mon.peak_vram_mib, "peak_host_ram_gib": round(mon.peak_ram_gib, 1),
    "learnable_params": learn.group(2) if learn else None, "total_params": total.group(2) if total else None,
    "s_per_step_median": round(float(np.median([r["updt"] for r in rows])), 3) if rows else None,
    "samples_per_second": round(BATCH / float(np.median([r["updt"] for r in rows])), 2) if rows else None,
    "loss_first": rows[0]["loss"] if rows else None, "loss_last": rows[-1]["loss"] if rows else None,
    "loss_min": min(r["loss"] for r in rows) if rows else None,
    "checkpoint": str(ckpt) if ckpt.exists() else None,
}
(ART / f"train_{TAG}_loss.json").write_text(json.dumps(rows))
save_metrics(f"train_{TAG}", metrics)
if ckpt.exists():
    sh(f"du -sh {ckpt}; ls -la {ckpt}")'''.replace("import re", "import re, numpy as np")),
]


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        path = NB_DIR / f"{name}.ipynb"
        path.write_text(json.dumps(notebook(cells), indent=1) + "\n")
        print("wrote", path.relative_to(HERE.parent.parent))


if __name__ == "__main__":
    main()
