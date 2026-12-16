"""Probe a GR00T checkpoint on dataset frames: what does it actually condition on?

Written after the v6 rollouts went straight to the storage box, never reaching a block, while the offline
benchmark's first-action error was small (0.016 rad). That benchmark compares only the first action of the
chunk, which for absolute joint targets at 60 Hz is close to the current joint state, so it cannot tell a
policy from one that echoes its input. This probe measures, per dataset frame:

1. horizon error: |pred[k] - gt[t+k]| for k = 0, 7, 15 of the 16-action chunk, against the "hold" baseline
   |state[t] - gt[t+k]| (a policy that does not move);
2. the same split by time in the episode (t = 0, 5, 10, 20, 30 s), held-out and training episodes;
3. sensitivity: how far the predicted chunk moves when the camera images are replaced (black, or the frames of
   t = 30 s of the same episode) or the instruction text is swapped (name <-> color form);
4. the rollout's input path: rollout.py builds the observation with raw_observation_to_observation from uint8
   HWC images and per-joint floats; its prediction must match the dataset path's for the same frame.

Every predict_action_chunk call is seeded the same way, so differences come from the inputs, not the
flow-matching noise. Usage (VM, GR00T T4 patches on the path):
  python experiments/groot_toy_blocks/probe_policy.py --checkpoint <dir> --dataset-root <dir> --repo-id <id> --out <json>
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

JOINTS = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
NAME = "pick up the bridge, the cylinder and the triangle and place them into the storage box."
COLOR = "pick up the green object, the blue object and the red object and place them into the storage box."
TIMES_S = [0, 5, 10, 20, 30]
KS = [0, 7, 15]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--episodes", default="196,197,0,1,100,101")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from lerobot.async_inference.helpers import raw_observation_to_observation
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.groot.modeling_groot import GrootPolicy

    dev = torch.device("cuda")
    policy = GrootPolicy.from_pretrained(args.checkpoint).to(dev).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.checkpoint)
    ds = LeRobotDataset(args.repo_id, root=args.dataset_root, video_backend="pyav")
    fps = ds.meta.fps
    ep_index = np.asarray(ds.hf_dataset["episode_index"])
    def column(name: str) -> np.ndarray:
        return np.stack([x.numpy() if hasattr(x, "numpy") else np.asarray(x) for x in ds.hf_dataset[name]]).astype(np.float32)

    actions, states = column("action"), column("observation.state")
    holdout = set(range(ds.meta.total_episodes - 2, ds.meta.total_episodes))
    cams = [k for k in ds.meta.features if k.startswith("observation.images.")]

    def chunk(batch: dict) -> np.ndarray:
        """Unnormalized 16-action chunk for one (unbatched) sample, fixed noise seed."""
        b = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        if isinstance(b.get("task"), str):
            b["task"] = [b["task"]]
        torch.manual_seed(0)
        with torch.inference_mode():
            c = policy.predict_action_chunk(pre(b))  # (1, H, 8) normalized
            out = torch.stack([post(c[:, k]) for k in range(c.shape[1])], 1)
        return out[0].float().cpu().numpy()

    def sample(i: int) -> dict:
        item = ds[int(i)]
        return {k: v for k, v in item.items() if k.startswith("observation.") or k == "task"}

    rows, sens, path = [], [], []
    for ep in [int(e) for e in args.episodes.split(",")]:
        idx = np.nonzero(ep_index == ep)[0]
        for t_s in TIMES_S:
            t = int(t_s * fps)
            if t + 16 > len(idx):
                continue
            i = idx[t]
            s = sample(i)
            pred = chunk(s)
            row = {"episode": ep, "holdout": ep in holdout, "t_s": t_s}
            for k in KS:
                gt = actions[idx[t + k]]
                row[f"model_l1_k{k}"] = float(np.abs(pred[k, :7] - gt[:7]).mean())
                row[f"hold_l1_k{k}"] = float(np.abs(states[i, :7] - gt[:7]).mean())
            row["model_move_k15"] = float(np.abs(pred[15, :7] - states[i, :7]).mean())
            row["gt_move_k15"] = float(np.abs(actions[idx[t + 15], :7] - states[i, :7]).mean())
            rows.append(row)
            if t_s in (0, 10):
                late = sample(idx[min(len(idx) - 1, int(30 * fps))])
                black = dict(s, **{c: torch.zeros_like(s[c]) for c in cams})
                swapped = dict(s, **{c: late[c] for c in cams})
                other = dict(s, task=COLOR if s["task"] == NAME else NAME)
                state_late = dict(s, **{"observation.state": late["observation.state"]})
                d = lambda p: float(np.abs(p[:, :7] - pred[:, :7]).mean())  # noqa: E731
                sens.append({"episode": ep, "t_s": t_s,
                             "black_images": d(chunk(black)), "images_from_t30": d(chunk(swapped)),
                             "other_text": d(chunk(other)), "state_from_t30": d(chunk(state_late)),
                             "gt_chunk_move": float(np.abs(actions[idx[t:t + 16], :7] - states[i, :7]).mean())})
            if t_s == 0 and len(path) < 2:
                raw = {c.split(".")[-1]: (s[c].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8) for c in cams}
                raw["task"] = s["task"]
                for j, name in enumerate(JOINTS):
                    raw[f"{name}.pos"] = float(s["observation.state"][j])
                feats = {"observation.state": {"dtype": "float32", "shape": (9,), "names": [f"{n}.pos" for n in JOINTS]}}
                for c in cams:
                    feats[c] = {"dtype": "image", "shape": tuple(ds.meta.features[c]["shape"]), "names": ["height", "width", "channels"]}
                obs = raw_observation_to_observation(raw, feats, policy.config.image_features)
                obs = {k: (v.squeeze(0) if isinstance(v, torch.Tensor) and v.dim() > 0 and v.shape[0] == 1 else v) for k, v in obs.items()}
                pr = chunk(obs)
                path.append({"episode": ep, "rollout_path_vs_dataset_path_l1": float(np.abs(pr[:, :7] - pred[:, :7]).mean()),
                             "obs_keys": sorted(obs), "task": obs.get("task")})
        print(f"episode {ep} done", flush=True)

    def mean(key, sel=lambda r: True):
        v = [r[key] for r in rows if sel(r)]
        return round(float(np.mean(v)), 4) if v else None

    summary = {
        "checkpoint": args.checkpoint,
        "horizon_error_all": {f"k{k}": {"model": mean(f"model_l1_k{k}"), "hold": mean(f"hold_l1_k{k}")} for k in KS},
        "horizon_error_k15_by_time": {
            t: {"model": mean("model_l1_k15", lambda r, t=t: r["t_s"] == t), "hold": mean("hold_l1_k15", lambda r, t=t: r["t_s"] == t),
                "model_move": mean("model_move_k15", lambda r, t=t: r["t_s"] == t), "gt_move": mean("gt_move_k15", lambda r, t=t: r["t_s"] == t)}
            for t in TIMES_S},
        "horizon_error_k15_holdout_vs_train": {"holdout": mean("model_l1_k15", lambda r: r["holdout"]),
                                               "train": mean("model_l1_k15", lambda r: not r["holdout"])},
        "sensitivity_mean_chunk_change_rad": {k: round(float(np.mean([s[k] for s in sens])), 4) for k in sens[0] if k not in ("episode", "t_s")} if sens else {},
        "rollout_input_path": path,
        "rows": rows,
        "sensitivity": sens,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "sensitivity")}, indent=2))


if __name__ == "__main__":
    main()
