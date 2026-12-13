"""Continue v6 on fresh recovery demonstrations while retaining the 200 original demos."""
from pathlib import Path
import os
import json
import sys
import shutil
import subprocess
import numpy as np
from safetensors.numpy import load_file
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.scripts import lerobot_train
from train import positions, read, study, merged, target, root

repair = study / "repair"
data = repair / "datasets/local-validation/v6-edges"
output = repair / "train"
src = target / "pretrained_model"


def prepare():
    paths = [merged]
    expected = positions(merged)
    for region in ("left", "right", "wide"):
        batch = read(repair / region / "accepted.json")
        path = data.parent / batch["name"]
        added = positions(path)
        assert len(added) == batch["accepted"]
        if region != "wide":
            sign = -1 if region == "left" else 1
            assert all(0.04499 <= sign * (pos[0]-3.45) <= 0.06701 and 0.03499 <= pos[1]-0.82 <= 0.06701 for pos in added)
        expected.extend(added)
        paths.append(path)
    assert len(expected) == len(set(expected))
    if not data.exists():
        stage = data.parent / "merging"
        if stage.exists():
            raise FileExistsError(stage)
        aggregate_datasets(repo_ids=[f"local-validation/{p.name}" for p in paths], roots=paths,
                           aggr_repo_id=f"local-validation/{data.name}", aggr_root=stage)
        assert positions(stage) == expected
        stage.rename(data)
    assert positions(data) == expected
    info = read(data / "meta/info.json")
    assert info["total_frames"] == len(expected)*2275 and info["total_episodes"] == len(expected)
    print("Verified demonstrations", len(expected), info["total_frames"], flush=True)


def train_replay():
    if output.exists():
        raise FileExistsError(output)
    original = lerobot_train.make_pre_post_processors

    def normalize_from_source(**kwargs):
        kwargs["preprocessor_overrides"]["normalizer_processor"].pop("stats", None)
        kwargs["postprocessor_overrides"]["unnormalizer_processor"].pop("stats", None)
        return original(**kwargs)

    lerobot_train.make_pre_post_processors = normalize_from_source
    sys.argv = ["lerobot-train", f"--config_path={src / 'train_config.json'}", "--resume=true",
                f"--dataset.repo_id=local-validation/{data.name}", f"--dataset.root={data}",
                f"--output_dir={output}", "--steps=220000", "--save_freq=10000"]
    lerobot_train.main()


def export():
    final = output / "checkpoints/220000/pretrained_model"
    config = read(final / "train_config.json")
    assert config["steps"] == 220000 and Path(config["dataset"]["root"]) == data
    for f in src.glob("policy_*processor*.safetensors"):
        a, b = load_file(f), load_file(final / f.name)
        # LeRobot serializes scalar metadata as either () or (1,) after resume.
        assert a.keys() == b.keys()
        for k in a:
            if k.endswith((".mean", ".std")):
                x, y = a[k], b[k]
                if k.split(".")[0] in {"timestamp", "episode_index", "frame_index", "index", "task_index"}:
                    x, y = x.reshape(1), y.reshape(1)
                assert np.array_equal(x, y), k
    for label, ref, donor, weight in [
        ("edges", study / "avg003/pretrained_model", final, 0.7),
        ("late", output / "checkpoints/210000/pretrained_model", final, 0.65),
    ]:
        dest = study / label / "pretrained_model"
        if not dest.exists():
            subprocess.run([sys.executable, study / "interpolate-act-checkpoints.py",
                            "--reference", ref, "--donor", donor, "--donor-weight", str(weight),
                            "--output", dest], check=True)


if __name__ == "__main__":
    os.chdir(root)
    os.environ.update(MPLBACKEND="Agg", HF_HUB_DISABLE_TELEMETRY="1")
    prepare()
    if not (output / "checkpoints/220000/training_state/training_step.json").exists():
        train_replay()
    export()
