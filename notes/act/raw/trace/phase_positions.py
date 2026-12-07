import numpy as np, glob, sys
tr = sys.argv[1]
for f in sorted(glob.glob(f"{tr}/round_*.npz")):
    d = np.load(f)
    for e in range(d["episode"].shape[0]):
        if not d["valid"][e]: continue
        ep = d["episode"][e]; act = d["active"][:, e]; T = act.sum()
        ee = d["ee_pos"][:T, e]; ob = d["obj_pos"][:T, e]; fw = d["finger_width"][:T, e]; box = d["box_pos"][e]
        a = d["action"][:T, e, 7]
        # sample every 2 s from 25 s
        print(f"ep{ep:02d} {'OK' if d['succeeded'][e] else 'FAIL'} T={T/60:.1f}s box={box[:2].round(3)}")
        for s in range(20, int(T/60), 2):
            i = s*60
            r = ob[i, 2]; b = ob[i, 1]
            print(f"  t={s:2d} ee=({ee[i,0]:.3f},{ee[i,1]:.3f},{ee[i,2]:.3f}) w={fw[i]*100:.1f}cm grip_act={a[i]:+.2f} | d_red_xy={np.linalg.norm(ee[i,:2]-r[:2])*100:5.1f} d_blue_xy={np.linalg.norm(ee[i,:2]-b[:2])*100:5.1f} blue_z={b[2]:.3f} red=({r[0]:.3f},{r[1]:.3f})")
