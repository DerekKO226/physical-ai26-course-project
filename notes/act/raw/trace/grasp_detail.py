"""Per close command on a block: hand-block dz / xy at the close command, hand vertical speed then, lowest hand
height reached in the 1 s before/after, finger width 0.5 s later, lifted or not. Usage: grasp_detail.py <trace dirs> [--block blue_block]"""
import numpy as np, glob, sys, json
args = [a for a in sys.argv[1:] if not a.startswith("--")]
block = sys.argv[sys.argv.index("--block") + 1] if "--block" in sys.argv else "blue_block"
if block in args: args.remove(block)
for tr in args:
    names = json.load(open(f"{tr}/meta.json"))["object_names"]; k = names.index(block)
    rows = []
    for f in sorted(glob.glob(f"{tr}/round_*.npz")):
        d = np.load(f)
        for e in range(d["episode"].shape[0]):
            if not d["valid"][e]: continue
            T = d["active"][:, e].sum(); g = d["action"][:T, e, 7]; ee = d["ee_pos"][:T, e]; ob = d["obj_pos"][:T, e]; fw = d["finger_width"][:T, e]
            closes = np.where((g[1:] < 0) & (g[:-1] >= 0))[0] + 1
            for c in closes:
                dist = np.linalg.norm(ee[c, :2] - ob[c, :, :2], axis=1)
                if dist.argmin() != k: continue
                dz = ee[c, 2] - ob[c, k, 2]; xy = dist[k]
                vz = (ee[c, 2] - ee[max(c - 6, 0), 2]) / (min(c, 6) / 60) if c else 0
                zmin_after = (ee[c:c + 60, 2] - ob[c, k, 2]).min()
                lifted = (ob[c:c + 120, k, 2] - ob[c, k, 2]).max() > 0.03
                w = fw[min(c + 30, T - 1)]
                rows.append((d["episode"][e], c / 60, dz, xy, vz, zmin_after, w, lifted))
    print(f"== {tr} [{block}] {len(rows)} closes, lifted {sum(r[-1] for r in rows)}")
    for r in rows:
        print(f"  ep{r[0]:02d} t={r[1]:5.1f}s dz={r[2]*100:5.1f}cm xy={r[3]*100:4.1f}cm vz={r[4]*100:6.1f}cm/s zmin1s={r[5]*100:5.1f}cm w0.5s={r[6]*1000:3.0f}mm {'LIFT' if r[7] else '-'}")
