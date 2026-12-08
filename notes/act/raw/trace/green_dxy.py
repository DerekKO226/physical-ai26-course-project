import numpy as np, glob, sys, json
print("== policy first green close: ee - obj (cm)")
for tr in sys.argv[1:]:
    k = json.load(open(f"{tr}/meta.json"))["object_names"].index("green_block")
    for f in sorted(glob.glob(f"{tr}/round_*.npz")):
        d = np.load(f)
        for e in range(d["episode"].shape[0]):
            if not d["valid"][e]: continue
            T = d["active"][:, e].sum(); g = d["action"][:T, e, 7]; ee = d["ee_pos"][:T, e]; ob = d["obj_pos"][:T, e]
            for c in np.where((g[1:] < 0) & (g[:-1] >= 0))[0] + 1:
                dist = np.linalg.norm(ee[c, :2] - ob[c, :, :2], axis=1)
                if dist.argmin() != k: continue
                lifted = (ob[c:c+120, k, 2] - ob[c, k, 2]).max() > 0.03
                dx, dy = (ee[c, :2] - ob[c, k, :2]) * 100
                print(f"  {tr.split('/')[-1]:16s} ep{d['episode'][e]:02d} dx={dx:5.2f} dy={dy:5.2f} {'LIFT' if lifted else '-'}")
                break
