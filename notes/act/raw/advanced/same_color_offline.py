"""Offline same-color check of the color matcher (exp log 12.24): on recorded start images (frame 25), block a is
recolored to block b's color (color_permute recoloring; the bins keep their pixels), then every block is read on its
own (ColorMatcher per-block argmax). "unused bin": the block is sent to the bin no block belongs in any more, i.e. it
was read by elimination (one block per bin) instead of by its own color.
usage (repo root): CUDA_VISIBLE_DEVICES="" .venv/bin/python notes/act/raw/advanced/same_color_offline.py CKPT [CKPT ...]
CKPT: color_matcher.py .pt or train_act_match.py model.safetensors
"""
import itertools, sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "scripts/advanced")
import color_matcher as cm  # noqa: E402
import color_permute as cp  # noqa: E402


def load(path):
    if path.endswith(".pt"):
        state = torch.load(path, map_location="cpu")["state_dict"]
    else:
        from safetensors.torch import load_file

        state = {k[len("model.matcher."):]: v for k, v in load_file(path).items() if k.startswith("model.matcher.")}
    m = cm.ColorMatcher(); m.load_state_dict(state)
    return m.eval()


imgs, colors, perm, _, _ = cm.load_frames("sorting_val", (25,))
truth = torch.tensor(cm.PERMS)[perm]
bins = torch.tensor(np.load(cm.MODEL_FILE)["bin_masks"].astype(np.float32)).amax(0)
keep = F.max_pool2d(bins[None, None], 31, 1, 15)[0, 0] > 0
permuter = cp.ColorPermuter()
pairs = list(itertools.permutations(range(3), 2))
x = imgs.float() / 255
edited = {}
for a, b in pairs:
    ys = []
    for i in range(len(x)):
        c = colors[i].tolist()
        mapping = {k: k for k in c}; mapping[c[a]] = c[b]
        ys.append(cm.ColorMatcher.downsample(torch.where(keep, x[i], permuter.apply(x[i], mapping))[None]))
    edited[a, b] = torch.cat(ys)
for path in sys.argv[1:]:
    m = load(path)
    with torch.no_grad():
        base = m(x).argmax(-1)
        print(f"== {path}: unedited, per block: all right {(base == truth).all(1).float().mean():.1%} (n {len(x)})")
        tot = []
        for a, b in pairs:
            pred = m(edited[a, b]).argmax(-1)
            t = truth.clone(); t[:, a] = truth[:, b]
            unused = truth[:, a]
            right = (pred == t).float().mean(0); un = (pred == unused[:, None]).float().mean(0)
            tot.append((pred == t).all(1).float())
            print(f"  {cm.BLOCKS[a]:8s} takes {cm.BLOCKS[b]:8s} color | right " + " ".join(f"{v:6.1%}" for v in right)
                  + " | unused bin " + " ".join(f"{v:6.1%}" for v in un) + "   (bridge cylinder triangle)")
        print(f"  all three right {torch.cat(tot).mean():.1%} (n {len(pairs) * len(x)})", flush=True)
