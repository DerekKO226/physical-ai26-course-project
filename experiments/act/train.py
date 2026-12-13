"""Merge only complete v6 batches, verify recorded inputs, and train a fresh ACT."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

import pyarrow.dataset as arrow
from lerobot.datasets.aggregate import aggregate_datasets

study = Path(__file__).resolve().parent
root = study.parents[1]
datasets = study / "datasets/local-validation"
merged = datasets / "toyblocks-v6-200"
train = study / "train"
target = train / "checkpoints/200000"
policy_dir = study / "te01/pretrained_model"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def positions(path):
    keys = ["object_position." + color + "_block" for color in ("green", "blue", "red")]
    data = arrow.dataset(path / "data", format="parquet")
    rows = data.to_table(columns=["episode_index", *keys], filter=arrow.field("frame_index") == 0)
    return [tuple(round(x, 6) for key in keys for x in row[key][:2])
            for row in rows.sort_by("episode_index").to_pylist()]


def merge():
    batches = sorted((read(f) for f in (study / "batches").glob("*/accepted.json")), key=lambda x: x["seed"])
    assert sum(b["accepted"] for b in batches) == 200
    seeds = {b["seed"] for b in batches}
    assert len(seeds) == len(batches) and seeds.isdisjoint(read(study / "protocol.json")["eval_seeds"])
    paths = [datasets / b["name"] for b in batches]
    starts = []
    for path, batch in zip(paths, batches, strict=True):
        info = read(path / "meta/info.json")
        assert info["total_episodes"] == batch["accepted"] and info["fps"] == 60
        starts.extend(positions(path))
    assert len(starts) == len(set(starts)) == 200, "Repeated demo or missing first frame"
    if not merged.exists():
        staging = datasets / ("merging-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
        aggregate_datasets(repo_ids=["local-validation/" + p.name for p in paths], roots=paths,
                           aggr_repo_id="local-validation/" + merged.name, aggr_root=staging)
        assert positions(staging) == starts
        staging.rename(merged)
    info = read(merged / "meta/info.json")
    assert positions(merged) == starts
    assert info["total_frames"] == 455000 and info["total_episodes"] == 200 and info["fps"] == 60
    episodes = arrow.dataset(merged / "meta/episodes", format="parquet").to_table()
    assert sorted(episodes["episode_index"].to_pylist()) == list(range(200))
    assert set(episodes["length"].to_pylist()) == {2275}
    report = dict(attempts=sum(b["attempts"] for b in batches), episodes=len(starts),
                  unique_positions=len(set(starts)), frames=info["total_frames"], batches=batches)
    if not (study / "collection.json").exists():
        with (study / "collection.json").open("x") as stream:
            json.dump(report, stream, indent=2)
    print("Validated", report, flush=True)


def run_training():
    if (target / "training_state/training_step.json").exists():
        return
    args = [sys.executable, "-m", "lerobot.scripts.lerobot_train"]
    if train.exists():
        checkpoints = sorted((train / "checkpoints").glob("[0-9]*/training_state/training_step.json"))
        if not checkpoints:
            raise RuntimeError("Training output exists without a complete checkpoint")
        config = checkpoints[-1].parents[1] / "pretrained_model/train_config.json"
        args.extend([f"--config_path={config}", "--resume=true"])
    else:
        args.extend(["--dataset.repo_id=local-validation/" + merged.name, f"--dataset.root={merged}",
                     "--dataset.video_backend=pyav", "--policy.type=act", "--policy.device=cuda",
                     "--policy.push_to_hub=false", "--batch_size=8", "--num_workers=4",
                     "--steps=200000", "--save_freq=10000", "--log_freq=500", "--seed=42",
                     "--wandb.enable=false", f"--output_dir={train}", "--job_name=act_v6_200"])
    print("Training", args, flush=True)
    subprocess.run(args, check=True)


def prepare_policy():
    assert read(target / "training_state/training_step.json")["step"] == 200000
    source = target / "pretrained_model"
    train_config = read(source / "train_config.json")
    assert train_config["batch_size"] == 8 and Path(train_config["dataset"]["root"]) == merged
    if not policy_dir.exists():
        staging = study / ("inference-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
        shutil.copytree(source, staging)
        config = read(staging / "config.json")
        assert config["chunk_size"] == 100 and config["n_obs_steps"] == 1
        config.update(n_action_steps=1, temporal_ensemble_coeff=0.01)
        (staging / "config.json").write_text(json.dumps(config, indent=2))
        policy_dir.parent.mkdir(exist_ok=True)
        staging.rename(policy_dir)
    print("Inference checkpoint ready", policy_dir, flush=True)


if __name__ == "__main__":
    os.chdir(root)
    os.environ.update(MPLBACKEND="Agg", HF_HUB_DISABLE_TELEMETRY="1", PYTHONUNBUFFERED="1")
    merge()
    run_training()
    prepare_policy()
