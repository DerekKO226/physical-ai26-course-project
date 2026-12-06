"""Write C:\\pai\\tol\\tol_<design>_x<e>_y<e>.cmd: diagnose runs with the grasp target shifted by an xy error.

Grasp tolerance test (experiment_log §9.17): how often the state machine still lifts each block when the whole
approach + grasp target is off by 1-2 cm, for the v0-v2 grasp (base) and the v3 pre-grasp alignment.
Shifts _GRASP_XY_OFFSET_PER_OBJECT (its values in toy_blocks_collection.py at commit 87f4aca) for all blocks.
Run from WSL: for f in /c/pai/tol/*.cmd; do cmd.exe /c "C:\\pai\\tol\\$(basename $f)"; done
"""
base = {"green_block": (-0.005, -0.01), "blue_block": (-0.04, 0.015), "red_block": (0.0, 0.0)}
v3 = "--sm_const _PREGRASP_ALIGN_STEPS=60 --sm_const _PREGRASP_DESCENT_STEPS=60"
errs = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)]  # cm
for design, extra in [("base", ""), ("v3", v3)]:
    for ex, ey in errs:
        d = {k: (round(v[0] + ex / 100, 4), round(v[1] + ey / 100, 4)) for k, v in base.items()}
        tag = f"tol_{design}_x{ex:+d}_y{ey:+d}".replace("+", "p").replace("-", "m")
        cmd = (f"@echo off\ncall C:\\pai\\sim.cmd scripts\\datagen\\diagnose_state_machine.py --num_episodes 16 --num_envs 4 --seed 1 "
               f"--step_hz 0 --device cuda --enable_cameras --out outputs/diagnose/{tag}.jsonl {extra} "
               f"--sm_const \"_GRASP_XY_OFFSET_PER_OBJECT={d}\"\n")
        open(f"/c/pai/tol/{tag}.cmd", "w", newline="\r\n").write(cmd)
