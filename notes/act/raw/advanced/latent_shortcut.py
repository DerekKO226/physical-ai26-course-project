"""Does act_cs_v1 take the target bin from the CVAE latent instead of the images? (offline, CPU)

At frames after each grasp (the arm carries a block toward its bin), compare:
  - encoder mean mu (from the true future actions): can it tell the target bin? (leave-one-out nearest centroid)
  - decoder output with z = 0 (as in rollout) vs z = mu: L1 to the true chunk, and which bin the predicted
    chunk heads to (nearest per-bin mean of the true chunks, leave-one-out).
If mu separates the bins and z = mu fixes the bin while z = 0 is at chance, the decoder reads the bin from the
latent (a shortcut the rollout cannot use).

usage: .venv/bin/python notes/act/raw/advanced/latent_shortcut.py <pretrained_model dir> [--every 5] [--out x.npz]
       [--root datasets/local/sorting_test --templates <training run>.npz]  (episodes not trained on; bins classified
       against the training run's true chunks)
"""

import argparse
from collections import defaultdict

import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

BLOCKS = ("bridge", "cylinder", "triangle")  # pick order of the state machine
BINS = ("bin_1", "bin_2", "bin_3")
CLOSE_FRAMES = (345, 1155, 1965)  # gripper closes on each block (experiment_log 12.4)
OFFSETS = (60, 150, 250)  # frames after the close (default of --offsets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--root", default="datasets/local/sorting_v1")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--offsets", default=",".join(map(str, OFFSETS)), help="frames after each close, comma separated")
    ap.add_argument("--templates", default=None, help="npz of a training-set run: classify bins against its true chunks")
    a = ap.parse_args()
    offsets = tuple(int(x) for x in a.offsets.split(","))
    torch.set_num_threads(4)

    policy = ACTPolicy.from_pretrained(a.model).to("cpu")
    pre, _ = make_pre_post_processors(policy.config, a.model, preprocessor_overrides={"device_processor": {"device": "cpu"}})
    cs = policy.config.chunk_size
    ds = LeRobotDataset("local/" + a.root.rstrip("/").split("/")[-1], root=a.root, delta_timestamps={"action": [i / ds_fps(a.root) for i in range(cs)]})
    starts = ds.meta.episodes["dataset_from_index"]

    samples = []  # (episode, block index, offset, global index)
    for ep in range(0, ds.meta.total_episodes, a.every):
        for bi, close in enumerate(CLOSE_FRAMES):
            for off in offsets:
                samples.append((ep, bi, off, int(starts[ep]) + close + off))

    model = policy.model
    model.train()  # VAE encoder runs only in training mode
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.eval()

    rec = defaultdict(list)
    for s in range(0, len(samples), a.batch):
        chunk = samples[s : s + a.batch]
        items = [ds[g] for (_, _, _, g) in chunk]
        for (ep, bi, off, g), it in zip(chunk, items):
            colors = {k: tuple(np.round(it[f"object_color.{k}"].numpy(), 3)) for k in BLOCKS + BINS}
            tgt = [b for b in BINS if colors[b] == colors[BLOCKS[bi]]]
            assert len(tgt) == 1, (ep, colors)
            rec["ep"].append(ep); rec["block"].append(bi); rec["off"].append(off); rec["target"].append(BINS.index(tgt[0]))
        batch = {k: torch.stack([it[k] for it in items]) for k in ("observation.state", "observation.images.wrist", "observation.images.front", "action")}
        batch["action_is_pad"] = torch.stack([it["action_is_pad"] for it in items])
        batch = pre(batch)
        batch["observation.images"] = [batch[k] for k in policy.config.image_features]
        with torch.no_grad():
            orig = torch.randn_like
            torch.randn_like = torch.zeros_like  # z = mu exactly
            try:
                act_mu, (mu, _) = model(batch)
            finally:
                torch.randn_like = orig
            model.training = False  # z = 0 path, as in rollout (dropout already off)
            for m in model.modules():
                m.training = False
            act_0, _ = model(batch)
            model.train()
            for m in model.modules():
                if isinstance(m, torch.nn.Dropout):
                    m.eval()
        gt = batch["action"]
        rec["state"].append(batch["observation.state"].numpy())
        rec["mu"].append(mu.numpy()); rec["gt"].append(gt.numpy()); rec["p0"].append(act_0.numpy()); rec["pmu"].append(act_mu.numpy())
        print(f"{s + len(chunk)}/{len(samples)}", flush=True)

    R = {k: (np.concatenate(v) if k in ("mu", "gt", "p0", "pmu", "state") else np.array(v)) for k, v in rec.items()}
    if a.out:
        np.savez(a.out, **R)
    report(R, np.load(a.templates) if a.templates else None)


def ds_fps(root):
    import json

    return json.load(open(f"{root}/meta/info.json"))["fps"]


def loo_nearest(x, y, groups):
    """Leave-one-out nearest-centroid accuracy of x (N, D) for labels y within each group."""
    ok = np.zeros(len(y), bool)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        for i in idx:
            rest = idx[idx != i]
            cents = {c: x[rest][y[rest] == c].mean(0) for c in np.unique(y[rest])}
            pred = min(cents, key=lambda c: np.linalg.norm(x[i] - cents[c]))
            ok[i] = pred == y[i]
    return ok


def classify_to_templates(pred, gt, y, groups, T=None):
    """Which bin a predicted chunk heads to: nearest mean true chunk per bin (same block and offset; leave-one-out,
    or the true chunks of the training run T)."""
    out = np.zeros(len(y), int)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        for i in idx:
            if T is not None:
                tg = T["block"] * 1000 + T["off"]
                cents = {c: T["gt"][(tg == g) & (T["target"] == c)].mean(0).ravel() for c in range(3)}
                out[i] = min(cents, key=lambda c: np.linalg.norm(pred[i].ravel() - cents[c]))
                continue
            rest = idx[idx != i]
            cents = {c: gt[rest][y[rest] == c].mean(0).ravel() for c in np.unique(y[rest])}
            out[i] = min(cents, key=lambda c: np.linalg.norm(pred[i].ravel() - cents[c]))
    return out


def state_probe(R, T):
    """Can the current (normalized) robot state alone tell the target bin? Nearest centroid: leave-one-out, or T's."""
    y, groups = R["target"], R["block"] * 1000 + R["off"]
    if T is None:
        return loo_nearest(R["state"], y, groups)
    tg = T["block"] * 1000 + T["off"]; ok = np.zeros(len(y), bool)
    for i in range(len(y)):
        cents = {c: T["state"][(tg == groups[i]) & (T["target"] == c)].mean(0) for c in range(3)}
        ok[i] = min(cents, key=lambda c: np.linalg.norm(R["state"][i] - cents[c])) == y[i]
    return ok


def report(R, T=None):
    y, groups = R["target"], R["block"] * 1000 + R["off"]
    st_ok = state_probe(R, T)
    l1_0 = np.abs(R["p0"] - R["gt"]).mean((1, 2)); l1_mu = np.abs(R["pmu"] - R["gt"]).mean((1, 2))
    mu_ok = loo_nearest(R["mu"], y, groups)
    gt_bin = classify_to_templates(R["gt"], R["gt"], y, groups, T)
    p0_bin = classify_to_templates(R["p0"], R["gt"], y, groups, T)
    pmu_bin = classify_to_templates(R["pmu"], R["gt"], y, groups, T)
    print(f"\nN = {len(y)} samples (chance for bin = 33%)")
    print(f"{'block':9s} {'off':>4s} {'n':>4s} {'state->bin':>10s} {'mu->bin':>8s} {'gt->bin':>8s} {'z=0 bin':>8s} {'z=mu bin':>9s} {'L1 z=0':>7s} {'L1 z=mu':>8s} {'|mu|':>8s}")
    for bi, b in enumerate(BLOCKS):
        for off in np.unique(R["off"]):
            m = (R["block"] == bi) & (R["off"] == off)
            if not m.any():
                continue
            print(f"{b:9s} {off:4d} {m.sum():4d} {st_ok[m].mean()*100:9.0f}% {mu_ok[m].mean()*100:7.0f}% {(gt_bin[m]==y[m]).mean()*100:7.0f}% "
                  f"{(p0_bin[m]==y[m]).mean()*100:7.0f}% {(pmu_bin[m]==y[m]).mean()*100:8.0f}% {l1_0[m].mean():7.3f} {l1_mu[m].mean():8.3f} {np.linalg.norm(R['mu'][m],axis=1).mean():8.4f}")
    print(f"{'all':9s} {'':4s} {len(y):4d} {st_ok.mean()*100:9.0f}% {mu_ok.mean()*100:7.0f}% {(gt_bin==y).mean()*100:7.0f}% {(p0_bin==y).mean()*100:7.0f}% "
          f"{(pmu_bin==y).mean()*100:8.0f}% {l1_0.mean():7.3f} {l1_mu.mean():8.3f}")


if __name__ == "__main__":
    main()
