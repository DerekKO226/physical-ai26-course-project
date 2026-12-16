"""Evaluate every checkpoint of models.json, one rollout per (seed, model).

    python3 evaluations/act_toy_blocks/run.py                                  # standard eval (+-3 cm)
    python3 evaluations/act_toy_blocks/run.py --out smoke --seeds 1 --rounds 4 # smoke test
    python3 evaluations/act_toy_blocks/run.py \\
        --task evaluations/act_toy_blocks/toy_blocks_collection_wide_eval.py \\
        --out wide --seeds 16180 14142                                         # blocks within +-5 cm

The simulator and rollout code must match main at COMMIT: HEAD may differ from it only inside this
folder, and tracked files must be unmodified. Finished runs are skipped, so the script can be restarted.
A run counts as finished when its log holds all episodes with an outcome; the exit code alone is not
enough, because Isaac Sim can hang on shutdown.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
COMMIT = "60e3e6ec4c347115e1da25fcbc75410c79f1bafd"
SHUTDOWN_GRACE_S = 120


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def check_code() -> None:
    here = HERE.relative_to(REPO).as_posix() + "/"
    changed = [p for p in git("diff", "--name-only", COMMIT, "HEAD").splitlines() if not p.startswith(here)]
    if changed:
        sys.exit(f"HEAD differs from {COMMIT} outside {here}: {changed}")
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("tracked files are modified")


def check_weights(model: dict) -> None:
    if sha256(REPO / model["path"] / "model.safetensors") != model["sha256"]:
        sys.exit(f"unexpected weights in {model['path']}")


def finished(path: Path, rounds: int) -> bool:
    if not path.is_file():
        return False
    try:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
    except ValueError:  # last line still being written
        return False
    done = [r["episode"] for r in rows if r["type"] == "episode" and r["status"] in ("succeeded", "failed")]
    return done == list(range(rounds))


def stop(process: subprocess.Popen) -> None:
    """Stop the process group of this run only."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
            process.wait(timeout=30)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def run(model: dict, seed: int, args: argparse.Namespace) -> None:
    out = HERE / args.out / model["name"]
    out.mkdir(parents=True, exist_ok=True)
    result = out / f"seed-{seed}.jsonl"
    if finished(result, args.rounds):
        print(f"{model['name']} seed {seed}: already finished", flush=True)
        return
    check_code()
    check_weights(model)
    command = (
        "source scripts/sim_env.sh && exec python -u scripts/rollout.py"
        f" --task={args.task} --policy_type=lerobot-act --policy_checkpoint_path={model['path']}"
        f" --device=cuda --enable_cameras --headless --num_envs {args.num_envs}"
        f" --eval_rounds {args.rounds} --seed {seed}"
    )
    stdout = out / f"seed-{seed}.stdout.log"
    print(f"{time.strftime('%F %T')} {model['name']} seed {seed}: start", flush=True)
    start = time.time()
    with stdout.open("w") as f:
        process = subprocess.Popen(
            ["bash", "-c", command], cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
        rollout_log, complete_since = None, None
        try:
            while process.poll() is None:
                time.sleep(5)
                if rollout_log is None:
                    match = re.search(r"per-episode log: (\S+)", stdout.read_text(errors="replace"))
                    rollout_log = REPO / match[1] if match else None
                elif complete_since is None:
                    complete_since = time.time() if finished(rollout_log, args.rounds) else None
                elif time.time() - complete_since > SHUTDOWN_GRACE_S:
                    print("  all episodes logged but the simulator did not exit; stopping it", flush=True)
                    break
                if time.time() - start > args.timeout_h * 3600:
                    print("  timeout", flush=True)
                    break
        finally:
            if process.poll() is None:
                stop(process)
    match = re.search(r"per-episode log: (\S+)", stdout.read_text(errors="replace"))
    if not match or not finished(REPO / match[1], args.rounds):
        sys.exit(f"{model['name']} seed {seed}: incomplete (exit code {process.returncode}), see {stdout}")
    shutil.copyfile(REPO / match[1], result)
    check_weights(model)
    statuses = [json.loads(line).get("status") for line in result.read_text().splitlines()]
    minutes = (time.time() - start) / 60
    print(f"{time.strftime('%F %T')} {model['name']} seed {seed}: "
          f"{statuses.count('succeeded')}/{args.rounds} in {minutes:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="eval/toy_blocks_collection_eval.py")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 31415, 27182])
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--timeout_h", type=float, default=4)
    args = parser.parse_args()
    models = json.loads((HERE / "models.json").read_text())
    for seed in args.seeds:
        for model in models:
            run(model, seed, args)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
