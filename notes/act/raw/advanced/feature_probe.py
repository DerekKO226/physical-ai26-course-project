"""Linear probe: do ACT's transformer features carry the target bin at the decision frames? (offline, CPU)

At frames after each grasp (the block is lifted, the arm has not yet headed to a bin), run the policy as in rollout
(z = 0) and keep:
  - enc_state: encoder output at the robot state token
  - enc_mean: encoder output averaged over all tokens
  - dec_mean: decoder output averaged over the chunk
Fit a logistic regression (target bin, 3 classes) on episodes the policy was trained on, test it on episodes it was not
trained on. If the features of unseen episodes tell the bin, the information is there and the decoder does not use it;
if not, the features do not carry the color relation.

usage: .venv/bin/python notes/act/raw/advanced/feature_probe.py <pretrained_model dir> --train_root datasets/local/<train>
       [--train_every 3] [--test_root datasets/local/sorting_val] [--out x.npz]
"""

import argparse
import time

import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

BLOCKS = ("bridge", "cylinder", "triangle")
BINS = ("bin_1", "bin_2", "bin_3")
CLOSE_FRAMES = (345, 1155, 1965)  # gripper closes on each block (experiment_log 12.4)
OFFSETS = (80, 100, 120, 140)  # as probe_val.sh: lifted, not yet moving toward the bin
FEATS = ("enc_state", "enc_mean", "dec_mean")


def extract(policy, pre, root, every, batch_size):
    name = root.rstrip("/").split("/")[-1]
    ds = LeRobotDataset("local/" + name, root=root)
    starts = ds.meta.episodes["dataset_from_index"]
    samples = [(ep, bi, off, int(starts[ep]) + close + off)
               for ep in range(0, ds.meta.total_episodes, every)
               for bi, close in enumerate(CLOSE_FRAMES) for off in OFFSETS]
    cap = {}
    h1 = policy.model.encoder.register_forward_hook(lambda m, i, o: cap.__setitem__("enc", o))
    h2 = policy.model.decoder.register_forward_hook(lambda m, i, o: cap.__setitem__("dec", o))
    rec = {k: [] for k in ("ep", "block", "off", "target") + FEATS}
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
        enc, dec = cap["enc"], cap["dec"]  # (S, B, D), (chunk, B, D)
        rec["enc_state"].append(enc[1].numpy()); rec["enc_mean"].append(enc.mean(0).numpy()); rec["dec_mean"].append(dec.mean(0).numpy())
        if s // batch_size % 20 == 0:
            print(f"  {name}: {s + len(chunk)}/{len(samples)} ({time.time() - t0:.0f} s)", flush=True)
    h1.remove(); h2.remove()
    out = {k: np.array(v) for k, v in rec.items() if k not in FEATS}
    out.update({k: np.concatenate(rec[k]) for k in FEATS})
    return out


def fit_logreg(x, y, wd, steps=500):
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xt = torch.tensor((x - mu) / sd, dtype=torch.float32); yt = torch.tensor(y)
    lin = torch.nn.Linear(x.shape[1], 3)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lin(xt), yt) + wd * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return lambda z: lin(torch.tensor((z - mu) / sd, dtype=torch.float32)).argmax(1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--train_root", required=True)
    ap.add_argument("--train_every", type=int, default=3)
    ap.add_argument("--test_root", default="datasets/local/sorting_val")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(8)
    policy = ACTPolicy.from_pretrained(a.model).to("cpu").eval()
    pre, _ = make_pre_post_processors(policy.config, a.model, preprocessor_overrides={"device_processor": {"device": "cpu"}})
    tr = extract(policy, pre, a.train_root, a.train_every, a.batch)
    te = extract(policy, pre, a.test_root, 1, a.batch)
    if a.out:
        np.savez(a.out, **{f"train_{k}": v for k, v in tr.items()}, **{f"test_{k}": v for k, v in te.items()})
    print(f"model {a.model}\ntrain {a.train_root} ({len(tr['target'])} samples), test {a.test_root} ({len(te['target'])} samples)")
    print("accuracy of the target bin (chance 33%); per block on the test set")
    for f in FEATS:
        for wd in (1e-2, 1e-1, 1.0):
            pred = fit_logreg(tr[f], tr["target"], wd)
            acc_tr = (pred(tr[f]) == tr["target"]).mean()
            p = pred(te[f]) == te["target"]
            per = " ".join(f"{b} {p[te['block'] == i].mean():.0%}" for i, b in enumerate(BLOCKS))
            print(f"  {f:9s} wd {wd:g}: train {acc_tr:.0%}  test {p.mean():.0%}  ({per})")


if __name__ == "__main__":
    main()
