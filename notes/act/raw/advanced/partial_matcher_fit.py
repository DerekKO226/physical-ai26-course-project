"""Temporary: fit the BlockMatcher on an unfinished recording (video only; labels from hue). argv: root n_ep steps out"""
import sys, colorsys, types, torch, numpy as np
sys.path.insert(0, 'scripts/advanced'); import matcher_dev as m
from torchcodec.decoders import VideoDecoder
root, n, steps, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
HUE = dict(red=0, yellow=55, green=120, blue=225, purple=290)
W = torch.tensor(m.cm.matching_windows()) > .5
def name(px):  # (3, N)
    sat = (px.max(0).values - px.min(0).values); top = px[:, sat >= sat.quantile(.9)].mean(1)
    h = colorsys.rgb_to_hsv(*top.tolist())[0] * 360
    return min(HUE, key=lambda k: abs((h - HUE[k] + 180) % 360 - 180))
def start_images(_, frames):
    import glob
    vids = [VideoDecoder(v) for v in sorted(glob.glob(f'{root}/videos/observation.images.front/chunk-*/*.mp4'))]
    cum = np.cumsum([0] + [v.metadata.num_frames for v in vids]); xs, ts, names = [], [], []
    for e in range(n):
        fr = []
        for f in frames:
            g = e * 2155 + f; k = int(np.searchsorted(cum, g, 'right') - 1); fr.append(vids[k][int(g - cum[k])].float() / 255)
        c = [name(fr[-1][:, w]) for w in W]; bad = sorted(c[:3]) != sorted(c[3:])
        if bad or e < 8: print(e, c, 'SKIPPED' if bad else '', flush=True)
        if bad: continue
        names.append(tuple(c)); xs.append(m.cm.ColorMatcher.downsample(torch.stack(fr))); ts.append(torch.tensor([c[3:].index(b) for b in c[:3]]))
    print(len(xs), 'used;', len({c[:3] for c in names}), 'block colour cases', flush=True)
    return torch.stack(xs), torch.stack(ts)
m.start_images = start_images
m.fit(types.SimpleNamespace(root=root, out=out, frames='20,30,40,50,60', steps=steps, batch=8, lr=1e-4, recolor=.8, every=500, seed=0))
