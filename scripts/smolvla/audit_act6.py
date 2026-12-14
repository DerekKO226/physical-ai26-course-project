"""Check run integrity and initial XY overlap, without feeding metadata to the policy."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def audit(dataset, log, seed):
    with log.open() as stream:
        header = json.loads(next(stream))
        rows = [json.loads(line) for line in stream if line.strip()]
    task = Path("eval/toy_blocks_collection_eval.py")
    expected = dict(type="header", seed=seed, num_envs=1, episode_length_s=60,
                    task="Public-ToyBlocksCollection-Eval-v0", smolvla_ensemble_stride=10,
                    eval_sha256=hashlib.sha256(task.read_bytes()).hexdigest())
    for key, value in expected.items():
        if header.get(key) != value:
            raise ValueError(f"Unexpected {key}")
    if [r["episode"] for r in rows] != list(range(50)):
        raise ValueError("Expected 50 complete, ordered episodes")
    if any(r["type"] != "episode" or r["status"] not in ("succeeded", "failed") for r in rows):
        raise ValueError("Unexpected episode result")
    blocks = ["green_block", "blue_block", "red_block"]
    columns = ["object_position." + b for b in blocks]
    table = pq.read_table(dataset / "data", columns=["episode_index", *columns],
                          filters=[("frame_index", "=", 0)])
    if sorted(table["episode_index"].to_pylist()) != list(range(198)):
        raise ValueError("Expected one initial frame per demonstration")
    train = np.stack([np.stack(table[c].to_numpy())[:, :2] for c in columns], axis=1)
    test = np.array([[r["factors"]["object_position"][b][:2] for b in blocks] for r in rows])
    if not (np.isfinite(train).all() and np.isfinite(test).all()):
        raise ValueError("Invalid position")
    # Nearest complete three-block layout under maximum per-block XY distance.
    nearest = np.linalg.norm(test[:, None] - train[None, :], axis=-1).max(axis=2).min(axis=1)
    return dict(seed=seed, success=sum(r["status"] == "succeeded" for r in rows),
                episodes=len(rows), unique_layouts=len(np.unique(test, axis=0)),
                instructions={s: dict(Counter(r["status"] for r in rows if r["instruction"] == s))
                              for s in sorted({r["instruction"] for r in rows})},
                matches_within_1mm=int((nearest <= 0.001).sum()),
                min_distance_mm=float(nearest.min() * 1000),
                median_distance_mm=float(np.median(nearest) * 1000))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset, args.log, args.seed), indent=2))
