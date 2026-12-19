"""Resume v6 with time-compressed action labels. Observations keep their original timestamps."""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

# Must be set before the LeRobot / Hugging Face imports.
os.environ.update(MPLBACKEND="Agg", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1")

import numpy as np
import torch
from safetensors.numpy import load_file
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts import lerobot_train

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
CHECKPOINT = STUDY / "train/checkpoints/200000"
SRC = CHECKPOINT / "pretrained_model"
START = 200_000
ACTION = "action"
RATE_ENV = "ACT_FAST_RATE"
ORIGINAL_QUERY = LeRobotDataset._get_query_indices


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text())


def fast_query(self, abs_idx, ep_idx):
    query, padding = ORIGINAL_QUERY(self, abs_idx, ep_idx)
    if ACTION in self.delta_indices:
        rate = float(os.environ[RATE_ENV])
        ep = self.meta.episodes[ep_idx]
        start, end = ep["dataset_from_index"], ep["dataset_to_index"]
        wanted = [abs_idx + math.floor(d * rate + 0.5) for d in self.delta_indices[ACTION]]
        query[ACTION] = [max(start, min(end - 1, i)) for i in wanted]
        padding[f"{ACTION}_is_pad"] = torch.BoolTensor([i < start or i >= end for i in wanted])
    return query, padding


def install():
    LeRobotDataset._get_query_indices = fast_query


# Forked workers inherit the patch; spawned workers re-import this file as __mp_main__.
if __name__ == "__mp_main__" and RATE_ENV in os.environ:
    install()


class Probe(torch.utils.data.Dataset):
    """Runs index queries inside DataLoader workers without decoding video."""

    def __init__(self, dataset, points):
        self.dataset, self.points = dataset, points

    def __len__(self):
        return len(self.points)

    def __getitem__(self, i):
        abs_idx, ep_idx = self.points[i]
        query, padding = self.dataset._get_query_indices(abs_idx, ep_idx)
        in_worker = torch.utils.data.get_worker_info() is not None
        return abs_idx, ep_idx, in_worker, torch.tensor(query[ACTION]), padding[f"{ACTION}_is_pad"]


def verify_patch(dataset, rate):
    check(isinstance(dataset, LeRobotDataset), f"Unexpected dataset type: {type(dataset)}")
    check(list(dataset.delta_indices[ACTION]) == list(range(100)), "Expected action deltas 0..99")
    points = []
    for ep_idx in (0, dataset.meta.total_episodes - 1):
        ep = dataset.meta.episodes[ep_idx]
        start, end = ep["dataset_from_index"], ep["dataset_to_index"]
        points += [(i, ep_idx) for i in (start, (start + end) // 2, end - 50, end - 1)]

    offsets = np.floor(np.arange(100) * rate + 0.5).astype(np.int64)
    check(offsets[0] == 0 and offsets[-1] > 99, "Rate does not accelerate the chunk")

    # Non-action queries must match the original implementation exactly.
    for abs_idx, ep_idx in points:
        old_q, old_p = ORIGINAL_QUERY(dataset, abs_idx, ep_idx)
        new_q, new_p = dataset._get_query_indices(abs_idx, ep_idx)
        check(old_q.keys() == new_q.keys() and old_p.keys() == new_p.keys(), "Query keys changed")
        check(all(old_q[k] == new_q[k] for k in old_q if k != ACTION), "Observation query changed")
        check(all(torch.equal(old_p[k], new_p[k]) for k in old_p if k != f"{ACTION}_is_pad"),
              "Observation padding changed")

    seen = 0
    loader = torch.utils.data.DataLoader(Probe(dataset, points), batch_size=None, num_workers=2)
    for abs_idx, ep_idx, in_worker, indices, pad in loader:
        ep = dataset.meta.episodes[ep_idx]
        start, end = ep["dataset_from_index"], ep["dataset_to_index"]
        wanted = abs_idx + offsets
        check(in_worker, "Probe did not run in a worker")
        check(indices[0].item() == abs_idx and not pad[0].item(), "Sample zero is misaligned")
        check(np.array_equal(indices.numpy(), np.clip(wanted, start, end - 1)),
              "Fast action indices are not active in workers")
        check(np.array_equal(pad.numpy(), wanted >= end), "Wrong boundary padding")
        seen += 1
    check(seen == len(points), "Incomplete worker verification")
    print(f"Verified fast action patch in workers: rate={rate}, last offset={offsets[-1]}", flush=True)


def verify_normalization(final):
    files = list(SRC.glob("policy_*processor*.safetensors"))
    check(files, "No source normalization files found")
    for path in files:
        a, b = load_file(path), load_file(final / path.name)
        check(a.keys() == b.keys(), f"Normalization keys changed: {path.name}")
        for key in a:
            if key.endswith((".mean", ".std")):
                # Scalar metadata may be serialized as () or (1,) after resume.
                check(np.array_equal(a[key].reshape(-1), b[key].reshape(-1)),
                      f"Normalization changed: {key}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rate", type=float, default=1.36, help="expert time compression, >1 and <=2")
    parser.add_argument("--extra", type=int, default=8000, help="training steps after 200k")
    parser.add_argument("--name", default="fast1360", help="new run directory inside experiments/act/speed")
    parser.add_argument("--data", choices=["base", "edges", "repair265"], default="edges", help="base: 200, edges: 229, repair265: 265")
    args = parser.parse_args()
    if not (math.isfinite(args.rate) and 1 < args.rate <= 2):
        parser.error("--rate must be >1 and <=2")
    if math.floor(99 * args.rate + 0.5) <= 99:
        parser.error("--rate is too close to 1 to change a 100-step chunk")
    if args.extra <= 0:
        parser.error("--extra must be positive")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.name):
        parser.error("--name must be a simple directory name")
    return args


def main():
    args = parse_args()
    output = HERE / args.name
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    os.chdir(ROOT)

    config = read(SRC / "train_config.json")
    data = Path(config["dataset"]["root"])
    episodes = 200
    if args.data == "edges":
        data, episodes = STUDY / "repair/datasets/local-validation/v6-edges", 229
    elif args.data == "repair265":
        data, episodes = HERE / "recovery19/datasets/local-validation/fix19-all", 265
    check(read(data / "meta/info.json")["total_episodes"] == episodes, "Unexpected demo count")
    check(config["policy"]["chunk_size"] == 100, "Expected 100-step chunks")
    check(read(CHECKPOINT / "training_state/training_step.json")["step"] == START,
          "Source checkpoint is not at step 200000")

    os.environ[RATE_ENV] = repr(args.rate)
    install()

    # Cached backbone weights still load; any attempted download fails.
    def no_download(url, *_, **__):
        raise RuntimeError(f"Download blocked: {url}")

    torch.hub.download_url_to_file = no_download

    original_make_dataset = lerobot_train.make_dataset
    original_processors = lerobot_train.make_pre_post_processors

    def make_verified_dataset(*a, **kw):
        dataset = original_make_dataset(*a, **kw)
        verify_patch(dataset, args.rate)
        output.mkdir(exist_ok=True)
        (output / "speed.json").write_text(json.dumps({
            "rate": args.rate, "extra": args.extra, "source": str(CHECKPOINT),
            "dataset": str(data), "sampling": "floor(delta * rate + 0.5)",
        }, indent=2) + "\n")
        return dataset

    def normalize_from_source(**kwargs):
        kwargs["preprocessor_overrides"]["normalizer_processor"].pop("stats", None)
        kwargs["postprocessor_overrides"]["unnormalizer_processor"].pop("stats", None)
        return original_processors(**kwargs)

    lerobot_train.make_dataset = make_verified_dataset
    lerobot_train.make_pre_post_processors = normalize_from_source

    steps = START + args.extra
    sys.argv = ["lerobot-train", f"--config_path={SRC / 'train_config.json'}", "--resume=true",
                f"--dataset.repo_id=local-validation/{data.name}", f"--dataset.root={data}",
                f"--output_dir={output}", f"--job_name=act_v6_200_{args.name}",
                f"--steps={steps}", "--save_freq=1000", "--log_freq=100"]
    lerobot_train.main()

    final = output / f"checkpoints/{steps:06d}"
    check(read(final / "training_state/training_step.json")["step"] == steps, "Final step mismatch")
    verify_normalization(final / "pretrained_model")
    print(f"Finished: {final / 'pretrained_model'}", flush=True)


if __name__ == "__main__":
    main()
