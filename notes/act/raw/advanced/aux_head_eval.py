"""Accuracy of the trained aux head (train_act_aux.py) on episodes it was / was not trained on. (offline, CPU)

The aux head reads the encoder output at the robot state token with z = 0 and predicts the target bin of the block
being handled; training covers frames from the previous release up to close + aux_end. At inference ACT already runs
the encoder with z = 0, so the eval-mode forward gives the same encoder input as the aux pass in training.
If the head is right on unseen episodes (sorting_val), the encoder reads the color relation and the actions do not use
it; if it is only right on the training episodes, the head memorized the layouts.

usage: .venv/bin/python notes/act/raw/advanced/aux_head_eval.py <pretrained_model dir>
       [--root datasets/local/sorting_val --every 1] [--root datasets/local/sorting_paired_v1 --every 10] ...
"""

import argparse
import time

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

BLOCKS = ("bridge", "cylinder", "triangle")
BINS = ("bin_1", "bin_2", "bin_3")
CLOSE_FRAMES = (345, 1155, 1965)  # gripper closes on each block
OFFSETS = (-300, -150, -50, 0, 40, 80, 120)  # all inside the aux window (previous release .. close + 130)


def load_head(model_dir, d):
    head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, len(BINS)))
    with safe_open(f"{model_dir}/model.safetensors", "pt") as f:
        head.load_state_dict({k.removeprefix("model.aux_head."): f.get_tensor(k) for k in f.keys() if k.startswith("model.aux_head.")})
    return head.eval()


def run(policy, pre, head, root, every, batch_size):
    name = root.rstrip("/").split("/")[-1]
    ds = LeRobotDataset("local/" + name, root=root)
    starts = ds.meta.episodes["dataset_from_index"]
    samples = [(ep, bi, off, int(starts[ep]) + close + off)
               for ep in range(0, ds.meta.total_episodes, every)
               for bi, close in enumerate(CLOSE_FRAMES) for off in OFFSETS]
    cap = {}
    h = policy.model.encoder.register_forward_hook(lambda m, i, o: cap.__setitem__("enc", o))
    rec = {k: [] for k in ("ep", "block", "off", "target", "pred")}
    t0 = time.time()
    for s in range(0, len(samples), batch_size):
        chunk = samples[s : s + batch_size]
        items = [ds[g] for (_, _, _, g) in chunk]
        for (ep, bi, off, _), it in zip(chunk, items):
            colors = {k: tuple(np.round(it[f"object_color.{k}"].numpy(), 3)) for k in BLOCKS + BINS}
            tgt = [b for b in BINS if colors[b] == colors[BLOCKS[bi]]]
            assert len(tgt) == 1, (ep, colors)
            rec["ep"].append(ep); rec["block"].append(bi); rec["off"].append(off); rec["target"].append(BINS.index(tgt[0]))
        batch = {k: torch.stack([it[k] for it in items]) for k in ("observation.state", "observation.images.wrist", "observation.images.front")}
        batch = pre(batch)
        batch["observation.images"] = [batch[k] for k in policy.config.image_features]
        with torch.no_grad():
            policy.model(batch)
            rec["pred"].extend(head(cap["enc"][1]).argmax(-1).tolist())
        if s // batch_size % 20 == 0:
            print(f"  {name}: {s + len(chunk)}/{len(samples)} ({time.time() - t0:.0f} s)", flush=True)
    h.remove()
    return name, {k: np.array(v) for k, v in rec.items()}


def report(name, r):
    ok = r["pred"] == r["target"]
    n_ep = len(np.unique(r["ep"]))
    print(f"=== {name}: {n_ep} episodes, {len(ok)} frames, aux head accuracy {ok.mean():.1%} (chance 33%)")
    print("  by block:  " + "  ".join(f"{b} {ok[r['block'] == i].mean():.0%}" for i, b in enumerate(BLOCKS)))
    print("  by offset: " + "  ".join(f"{o:+d} {ok[r['off'] == o].mean():.0%}" for o in OFFSETS))
    print("  block x offset:")
    for i, b in enumerate(BLOCKS):
        print(f"    {b:9s}" + " ".join(f"{ok[(r['block'] == i) & (r['off'] == o)].mean():5.0%}" for o in OFFSETS))
    pred_counts = np.bincount(r["pred"], minlength=3)
    print(f"  predicted bin counts {pred_counts.tolist()}, target counts {np.bincount(r['target'], minlength=3).tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--root", action="append", default=None)
    ap.add_argument("--every", type=int, action="append", default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    roots = a.root or ["datasets/local/sorting_val"]
    every = a.every or [1] * len(roots)
    assert len(every) == len(roots), "give one --every per --root"
    torch.set_num_threads(a.threads)
    policy = ACTPolicy.from_pretrained(a.model).to("cpu").eval()
    pre, _ = make_pre_post_processors(policy.config, a.model, preprocessor_overrides={"device_processor": {"device": "cpu"}})
    head = load_head(a.model, policy.config.dim_model)
    print(f"model {a.model}")
    for root, e in zip(roots, every):
        report(*run(policy, pre, head, root, e, a.batch))


if __name__ == "__main__":
    main()
