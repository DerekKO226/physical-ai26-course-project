"""Offline benchmark of a trained GR00T checkpoint on its own dataset (no simulator).

Measures, on the current GPU:
  - action-chunk inference latency (preprocess + model + postprocess), median and p90 over N calls
  - peak VRAM during inference
  - open-loop action error: the first predicted action of each chunk versus the recorded action,
    per joint (L1, rad) and gripper open/close agreement, on evenly spaced frames of the last
    `--episodes` episodes of the dataset, which 04_train holds out of training

Run in .venv-sim with the T4 patches when the GPU is pre-Ampere:
    GROOT_T4_PATCH=1 PYTHONPATH=scripts/colab/groot_t4 python experiments/groot_toy_blocks/bench_offline.py \
        --checkpoint outputs/train/<job>/checkpoints/last/pretrained_model \
        --dataset-root datasets/local/toyblocks-v6 --repo-id local/toyblocks-v6 --out artifacts/offline_v6.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--episodes", type=int, default=3,
                    help="evaluate on the last N episodes (held out of training with --dataset.episodes)")
    ap.add_argument("--frames-per-episode", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.groot.modeling_groot import GrootPolicy

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    policy = GrootPolicy.from_pretrained(args.checkpoint)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.checkpoint)
    load_s = time.time() - t0
    weights_gb = torch.cuda.memory_allocated() / 1e9

    ds = LeRobotDataset(args.repo_id, root=args.dataset_root, video_backend="pyav")
    n_ep = ds.meta.total_episodes
    eps = list(range(max(0, n_ep - args.episodes), n_ep))
    ep_index = np.asarray(ds.hf_dataset["episode_index"])

    latencies, l1, grip_ok = [], [], []
    calls = 0
    for ep in eps:
        idx = np.nonzero(ep_index == ep)[0]
        picks = idx[np.linspace(0, len(idx) - 1, args.frames_per_episode).astype(int)]
        for i in picks:
            item = ds[int(i)]
            batch = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in item.items()
                     if k.startswith("observation.") or k == "task"}
            if isinstance(batch.get("task"), str):
                batch["task"] = [batch["task"]]
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.inference_mode():
                chunk = policy.predict_action_chunk(pre(batch))
                action = post(chunk[:, 0])
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t) * 1000
            calls += 1
            if calls > args.warmup:
                latencies.append(dt)
            pred = action.squeeze(0).float().cpu().numpy()
            gt = item["action"].float().numpy()
            if gt.ndim == 2:  # delta-indexed actions: (horizon, dim); first is the current step
                gt = gt[0]
            l1.append(np.abs(pred[:7] - gt[:7]))
            grip_ok.append(float((pred[7] >= 0) == (gt[7] >= 0)))  # rollout: < 0 closes, >= 0 opens

    l1 = np.stack(l1)
    result = {
        "checkpoint": args.checkpoint,
        "gpu": torch.cuda.get_device_name(0),
        "load_seconds": round(load_s, 1),
        "weights_vram_gb": round(weights_gb, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "inference_calls": len(latencies),
        "latency_ms_median": round(statistics.median(latencies), 1),
        "latency_ms_p90": round(float(np.percentile(latencies, 90)), 1),
        "eval_episodes": eps,
        "open_loop_joint_l1_rad_mean": round(float(l1.mean()), 4),
        "open_loop_joint_l1_rad_per_joint": [round(float(x), 4) for x in l1.mean(0)],
        "open_loop_gripper_agreement": round(float(np.mean(grip_ok)), 3),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
