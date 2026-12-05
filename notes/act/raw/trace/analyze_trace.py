"""Analyze per-step rollout traces (scripts/rollout.py --trace_dir, commit e566f1b).

Usage:
  python analyze_trace.py --demo <lerobot dataset root> <trace_dir> [<trace_dir> ...] [--figures <dir>]

Per trace directory (one inference setting) it reports, over the steps where each env is still in its first episode:
- smoothness: arm-joint velocity reversals per second (sign flips of a joint's velocity, both sides above
  V_MIN), the same measure on the demonstrations (--demo) as the reference, and the size of the arm action
  change at steps where the policy started a new action chunk vs. inside a chunk;
- grasps: every gripper close command (action[7] crossing from > 0 to <= 0; +1 = open, -1 = close in the
  demonstrations): which block is nearest the hand, the hand-block offset at that moment, the finger width
  0.5 s later and whether the block was lifted (> LIFT m above its height at the close within 2 s);
- releases: every gripper open command while a block is held (lifted > HELD m): whether the block was above
  the storage box, and how long it had been held above the box before the release.
With --figures it writes, per episode, a time-series plot and a contact sheet of the front camera.
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

V_MIN = 0.02  # rad/s; joint velocities below this are treated as zero when counting reversals
LIFT = 0.05  # m above the height at the close that counts as a successful grasp (as diagnose_state_machine)
HELD = 0.03  # m above the start height that counts as held when the gripper opens
CHECK_WIDTH_AFTER = 30  # steps (0.5 s at 60 Hz) after a close command to read the finger width
LIFT_WINDOW = 120  # steps (2 s) after a close command to look for a lift


def reversals_per_s(q: np.ndarray, dt: float) -> float:
    """Sign flips of each joint's velocity per second, summed over joints. q: (T, J) joint positions."""
    if len(q) < 3:
        return float("nan")
    v = np.diff(q, axis=0) / dt
    moving = np.abs(v) > V_MIN
    flips = (np.sign(v[1:]) != np.sign(v[:-1])) & moving[1:] & moving[:-1]
    return flips.sum() / (len(q) * dt)


def demo_reversals(root: str, dt: float) -> list[float]:
    import pandas as pd

    out = []
    for f in sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet"))):
        df = pd.read_parquet(f, columns=["observation.state", "episode_index"])
        for _, e in df.groupby("episode_index"):
            out.append(reversals_per_s(np.stack(e["observation.state"].values)[:, :7], dt))
    return out


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate v by the inverse of quaternion q (w, x, y, z), IsaacLab convention."""
    w, xyz = q[0], -q[1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def release_events(grip, obj_pos, names, box_pos, box_quat, box_ranges, dt):
    """Gripper open commands while a block is held: block, over the box, hover time above the box, release height."""
    start_z = obj_pos[0, :, 2]
    opens = np.where((grip[1:] > 0) & (grip[:-1] <= 0))[0] + 1
    out = []
    for t in opens:
        lifted = obj_pos[t, :, 2] - start_z
        held = [k for k in range(len(names)) if lifted[k] > HELD]
        if not held:
            continue
        k = max(held, key=lambda k: lifted[k])
        inside = lambda p: _over_box(p, box_pos, box_quat, box_ranges)  # noqa: E731
        # Steps the block was held above the box (gripper closed, block lifted) right before this release.
        hover = 0
        while t - hover - 1 >= 0:
            s = t - hover - 1
            if grip[s] > 0 or obj_pos[s, k, 2] - start_z[k] <= HELD or not inside(obj_pos[s, k]):
                break
            hover += 1
        out.append({"t": t * dt, "block": names[k], "over_box": inside(obj_pos[t, k]), "hover_s": hover * dt,
                    "height": float(lifted[k])})
    return out


def _over_box(p, box_pos, box_quat, r) -> bool:
    off = quat_rotate_inverse(box_quat, p - box_pos)
    return r["x_range"][0] < off[0] < r["x_range"][1] and r["y_range"][0] < off[1] < r["y_range"][1]


def demo_releases(root: str, names: list[str], box_pos, box_quat, box_ranges, dt: float) -> list[dict]:
    import pandas as pd

    out = []
    cols = ["action", "episode_index"] + [f"object_position.{n}" for n in names]
    for f in sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet"))):
        df = pd.read_parquet(f, columns=cols)
        for _, e in df.groupby("episode_index"):
            grip = np.stack(e["action"].values)[:, 7]
            obj = np.stack([np.stack(e[f"object_position.{n}"].values) for n in names], axis=1)
            out += release_events(grip, obj, names, box_pos, box_quat, box_ranges, dt)
    return out


def print_releases(label: str, rel: list[dict]) -> None:
    inbox = [x for x in rel if x["over_box"]]
    if not inbox:
        print(f"  {label}: {len(rel)} releases of a held block, none over the box")
        return
    h = [x["hover_s"] for x in inbox]
    z = [x["height"] * 100 for x in inbox]
    print(f"  {label}: {len(rel)} releases of a held block, {len(inbox)} over the box; held above the box before "
          f"release median {np.median(h):.1f} s (p90 {np.percentile(h, 90):.1f}, max {max(h):.1f}); "
          f"block height at release median {np.median(z):.0f} cm (p90 {np.percentile(z, 90):.0f})")


def episodes(trace_dir: str):
    meta = json.load(open(os.path.join(trace_dir, "meta.json")))
    for f in sorted(glob.glob(os.path.join(trace_dir, "round_*.npz"))):
        z = np.load(f)
        for e in range(len(z["episode"])):
            if not z["valid"][e]:
                continue
            n = int(z["active"][:, e].sum())  # active is True for a prefix of the round
            ep = {
                "episode": int(z["episode"][e]),
                "succeeded": bool(z["succeeded"][e]),
                "n": n,
                "new_chunk": z["new_chunk"][:n],
                "action": z["action"][:n, e],
                "joint_pos": z["joint_pos"][:n, e],
                "ee_pos": z["ee_pos"][:n, e],
                "width": z["finger_width"][:n, e],
                "obj_pos": z["obj_pos"][:n, e],
                "box_pos": z["box_pos"][e],
                "box_quat": z["box_quat"][e],
            }
            if "image_t" in z.files:
                keep = z["image_t"] < n
                ep["image_t"] = z["image_t"][keep]
                ep["images"] = {k: z[f"images_{k}"][keep, e] for k in meta["camera_keys"]}
            yield meta, ep


def analyze_episode(meta, ep, dt):
    names = meta["object_names"]
    grip = ep["action"][:, 7]
    closes = np.where((grip[1:] <= 0) & (grip[:-1] > 0))[0] + 1
    grasps = []
    for t in closes:
        d = np.linalg.norm(ep["obj_pos"][t] - ep["ee_pos"][t], axis=1)
        k = int(np.argmin(d))
        rel = ep["ee_pos"][t] - ep["obj_pos"][t, k]
        later = ep["obj_pos"][t : t + LIFT_WINDOW, k, 2]
        grasps.append({
            "t": t * dt, "block": names[k], "dxy": float(np.linalg.norm(rel[:2])), "dz": float(rel[2]),
            "width_after": float(ep["width"][min(t + CHECK_WIDTH_AFTER, ep["n"] - 1)]),
            "lifted": bool(later.max() - ep["obj_pos"][t, k, 2] > LIFT),
        })
    releases = release_events(grip, ep["obj_pos"], names, ep["box_pos"], ep["box_quat"], meta["box_ranges"], dt)
    a = ep["action"][:, :7]
    jump = np.r_[0.0, np.linalg.norm(np.diff(a, axis=0), axis=1)]
    nc = ep["new_chunk"].copy()
    nc[0] = False  # the first inference of the episode has no previous action
    return {
        "reversals_per_s": reversals_per_s(ep["joint_pos"][:, :7], dt),
        "jump_new_chunk": jump[nc], "jump_inside": jump[~nc & (np.arange(len(jump)) > 0)],
        "grasps": grasps, "releases": releases,
    }


def plot_episode(meta, ep, res, dt, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(ep["n"]) * dt
    colors = {"green_block": "tab:green", "blue_block": "tab:blue", "red_block": "tab:red"}
    fig, ax = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    ax[0].plot(t, ep["ee_pos"][:, 2], "k", lw=1, label="hand z")
    for k, n in enumerate(meta["object_names"]):
        ax[0].plot(t, ep["obj_pos"][:, k, 2], color=colors.get(n), lw=1, label=n)
    ax[0].set_ylabel("z (m)")
    ax[0].legend(loc="upper right", fontsize=7)
    ax[1].plot(t, ep["width"], "k", lw=1, label="finger width")
    ax[1].plot(t, (ep["action"][:, 7] + 1) * 0.04, color="tab:orange", lw=1, label="gripper cmd (scaled)")
    ax[1].set_ylabel("m")
    ax[1].legend(loc="upper right", fontsize=7)
    speed = np.r_[0, np.linalg.norm(np.diff(ep["ee_pos"], axis=0), axis=1) / dt]
    ax[2].plot(t, speed, "k", lw=0.7)
    ax[2].set_ylabel("hand speed (m/s)")
    jump = np.r_[0, np.linalg.norm(np.diff(ep["action"][:, :7], axis=0), axis=1)]
    ax[3].plot(t, jump, "k", lw=0.7)
    for x in t[ep["new_chunk"]][1:]:
        ax[3].axvline(x, color="tab:purple", lw=0.4, alpha=0.5)
    ax[3].set_ylabel("|Δ arm action| (rad)\npurple = new chunk")
    ax[3].set_xlabel("s")
    for g in res["grasps"]:
        ax[1].axvline(g["t"], color=colors.get(g["block"]), ls="--", lw=0.8)
    status = "success" if ep["succeeded"] else "fail"
    fig.suptitle(f"episode {ep['episode']} ({status}) - {meta['checkpoint']} nas={meta['policy_action_horizon']}")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def contact_sheet(ep, camera, path, every=5, cols=10):
    from PIL import Image, ImageDraw

    imgs = ep["images"][camera][::every]
    ts = ep["image_t"][::every]
    if not len(imgs):
        return
    h, w = imgs.shape[1:3]
    rows = (len(imgs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), "white")
    for i, (img, t) in enumerate(zip(imgs, ts)):
        tile = Image.fromarray(img)
        ImageDraw.Draw(tile).text((3, 2), f"{t / 60:.1f}s", fill=(255, 255, 0))
        sheet.paste(tile, ((i % cols) * w, (i // cols) * h))
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--demo", default=None)
    ap.add_argument("--figures", default=None)
    args = ap.parse_args()
    dt = 1 / 60
    if args.demo:
        d = demo_reversals(args.demo, dt)
        print(f"== demonstrations ({len(d)} episodes): joint velocity reversals {np.median(d):.2f}/s median "
              f"(p10 {np.percentile(d, 10):.2f}, p90 {np.percentile(d, 90):.2f})")
        # The storage box is fixed; take its pose and the success ranges from the first trace.
        meta, ep = next(episodes(args.traces[0]))
        print_releases("demo releases", demo_releases(args.demo, meta["object_names"], ep["box_pos"], ep["box_quat"],
                                                      meta["box_ranges"], dt))
    for trace in args.traces:
        name = os.path.basename(os.path.normpath(trace))
        rows = []
        for meta, ep in episodes(trace):
            res = analyze_episode(meta, ep, dt)
            rows.append((ep, res))
            if args.figures:
                os.makedirs(args.figures, exist_ok=True)
                plot_episode(meta, ep, res, dt, os.path.join(args.figures, f"{name}_ep{ep['episode']:02d}.png"))
                if "images" in ep:
                    contact_sheet(ep, "front", os.path.join(args.figures, f"{name}_ep{ep['episode']:02d}_front.jpg"))
        ok = sum(ep["succeeded"] for ep, _ in rows)
        print(f"\n== {name}: {ok}/{len(rows)} succeeded")
        rev = [r["reversals_per_s"] for _, r in rows]
        print(f"  joint velocity reversals: {np.median(rev):.2f}/s median (per episode: {', '.join(f'{x:.1f}' for x in rev)})")
        jn = np.concatenate([r["jump_new_chunk"] for _, r in rows])
        ji = np.concatenate([r["jump_inside"] for _, r in rows])
        if len(jn) and len(ji):
            print(f"  |Δ arm action|: at new chunk median {np.median(jn):.4f} p90 {np.percentile(jn, 90):.4f}; "
                  f"inside chunk median {np.median(ji):.4f} p90 {np.percentile(ji, 90):.4f} rad "
                  f"(ratio of medians {np.median(jn) / max(np.median(ji), 1e-9):.1f}x)")
        per_block = defaultdict(list)
        for _, r in rows:
            for g in r["grasps"]:
                per_block[g["block"]].append(g)
        for b, gs in per_block.items():
            lifted = sum(g["lifted"] for g in gs)
            print(f"  grasps on {b}: {len(gs)} close commands, {lifted} lifted; "
                  f"hand-block xy offset median {np.median([g['dxy'] for g in gs]) * 100:.1f} cm "
                  f"(lifted {np.median([g['dxy'] for g in gs if g['lifted']] or [np.nan]) * 100:.1f} / "
                  f"not {np.median([g['dxy'] for g in gs if not g['lifted']] or [np.nan]) * 100:.1f}), "
                  f"dz median {np.median([g['dz'] for g in gs]) * 100:.1f} cm, "
                  f"width 0.5 s later median {np.median([g['width_after'] for g in gs]) * 1000:.0f} mm")
        per_ep = Counter()
        for ep, r in rows:
            for b in {g["block"] for g in r["grasps"]}:
                per_ep[b] += 0
            for g in r["grasps"]:
                per_ep[(ep["episode"], g["block"])] += 1
        tries = [v for k, v in per_ep.items() if isinstance(k, tuple)]
        if tries:
            print(f"  close commands per (episode, block): {dict(sorted(Counter(tries).items()))}")
        rel = [x for _, r in rows for x in r["releases"]]
        if rel:
            print_releases("policy releases", rel)
        for ep, r in rows:
            g = "; ".join(f"{x['t']:.1f}s {x['block'][0]} {'L' if x['lifted'] else '-'} {x['dxy'] * 100:.1f}cm"
                          for x in r["grasps"])
            rl = "; ".join(f"{x['t']:.1f}s {x['block'][0]} {'box' if x['over_box'] else 'out'} hover {x['hover_s']:.1f}s h {x['height'] * 100:.0f}cm"
                           for x in r["releases"])
            print(f"   ep{ep['episode']:02d} {'OK  ' if ep['succeeded'] else 'FAIL'} {ep['n'] * dt:4.1f}s rev {r['reversals_per_s']:.1f}/s"
                  f" | grasps: {g or '-'} | releases: {rl or '-'}")


if __name__ == "__main__":
    main()
