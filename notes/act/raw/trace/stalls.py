# find stalls: windows >= 3 s where ee moves < 1.5 cm total and gripper command does not change sign
import numpy as np, glob, sys
for tr in sys.argv[1:]:
    tot = 0; out = []
    for f in sorted(glob.glob(f"{tr}/round_*.npz")):
        d = np.load(f)
        for e in range(d["episode"].shape[0]):
            if not d["valid"][e]: continue
            T = d["active"][:, e].sum(); ee = d["ee_pos"][:T, e]; g = d["action"][:T, e, 7]; ob = d["obj_pos"][:T, e]
            box = d["box_pos"][e]
            W = 180; i = 0; segs = []
            while i + W <= T:
                seg = ee[i:i+W]
                if np.ptp(seg, axis=0).max() < 0.015 and (np.sign(g[i:i+W]) == np.sign(g[i])).all():
                    j = i + W
                    while j < T and np.ptp(ee[i:j+1], axis=0).max() < 0.015 and np.sign(g[j]) == np.sign(g[i]): j += 1
                    c = ee[i:j].mean(0)
                    held = g[i] < 0
                    near = "box" if np.linalg.norm(c[:2] - box[:2]) < 0.08 else min(((np.linalg.norm(c[:2]-ob[i, k, :2]), n) for k, n in enumerate("gbr")))[1]
                    segs.append(f"{i/60:.1f}-{j/60:.1f}s z={c[2]:.2f} {'held' if held else 'open'} near {near}")
                    i = j
                else:
                    i += 30
            tot += sum(1 for s in segs)
            out.append(f"  ep{d['episode'][e]:02d} {'OK  ' if d['succeeded'][e] else 'FAIL'} " + ("; ".join(segs) if segs else "-"))
    print(f"== {tr}: stalls>=3s: {tot}"); print("\n".join(out))
