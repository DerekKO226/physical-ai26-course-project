"""Build every generated figure of the Entry Level report from report/data/.

Run from the repository root:
    python report/scripts/make_figures.py
Needs matplotlib, numpy and pyarrow; ffmpeg on PATH for the video frames.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "report" / "data"
FIG = ROOT / "report" / "figures"
DATASET = ROOT / "datasets" / "Eric-Hong" / "toyblocks-collection-act-v6"

# Evaluation-file nominal block centres (eval/toy_blocks_collection_eval.py), env frame, metres.
EVAL_CENTRE = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
DEFAULT_REC_CENTRE = {"green_block": (3.25, 0.95), "blue_block": (3.40, 0.80), "red_block": (3.50, 0.90)}
BLOCK_COLOUR = {"green_block": "#2e9e44", "blue_block": "#2f6fd0", "red_block": "#d13b3b"}
MODELS = [("eric", "act_v6 (Eric)"), ("jackson", "avg003 (Jackson)"), ("ashley", "v2b (ajcc3623)")]
MODEL_COLOUR = {"eric": "#2f6fd0", "jackson": "#e08a1e", "ashley": "#8c8c8c"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def read_runs(kind: str, model: str) -> dict[int, list[dict]]:
    out = {}
    for path in sorted((DATA / "eval" / kind / model).glob("seed-*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        seed = next(r["seed"] for r in rows if r["type"] == "header")
        out[seed] = [r for r in rows if r["type"] == "episode"]
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def fig_iteration() -> None:
    """Success per data version and inference mode (Eric's log, seed 42, 50 episodes, pre-fix simulator)."""
    versions = ["v0", "v1", "v2", "v3b", "v4", "v6"]
    modes = [("replan 100", "#b9b9b9"), ("replan 50", "#7fa7d9"), ("temporal ens.", "#1f4e9c")]
    vals = {  # successes out of 50; None = not run
        "replan 100": [0, 5, None, None, 10, None],
        "replan 50": [None, 19, 3, 14, 32, 43],
        "temporal ens.": [None, 17, None, 30, 40, 50],
    }
    x = np.arange(len(versions))
    w = 0.27
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for i, (m, col) in enumerate(modes):
        for j, v in enumerate(vals[m]):
            if v is None:
                continue
            ax.bar(x[j] + (i - 1) * w, v / 50 * 100, w, color=col, label=m if j == next(
                k for k, vv in enumerate(vals[m]) if vv is not None) else None)
            ax.text(x[j] + (i - 1) * w, v / 50 * 100 + 1.5, str(v), ha="center", fontsize=7)
    ax.set_xticks(x, [f"act_{v}" for v in versions])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_title("Evaluation-feedback iterations (seed 42, 50 episodes each; before course fix #4)", fontsize=9)
    fig.savefig(FIG / "fig_iteration.png")
    plt.close(fig)


def fig_final() -> None:
    """Per-seed success of the three ACT checkpoints on main 60e3e6e."""
    seeds = [("runs", 42), ("runs", 31415), ("runs", 27182), ("wide", 16180), ("wide", 14142)]
    runs = {m: {**read_runs("runs", m), **read_runs("wide", m)} for m, _ in MODELS}
    x = np.arange(len(seeds))
    w = 0.27
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    for i, (m, label) in enumerate(MODELS):
        ys = [sum(e["status"] == "succeeded" for e in runs[m][s]) for _, s in seeds]
        ax.bar(x + (i - 1) * w, ys, w, color=MODEL_COLOUR[m], label=label)
        for xi, y in zip(x, ys):
            ax.text(xi + (i - 1) * w, y + 0.8, str(y), ha="center", fontsize=7)
    ax.axvline(2.5, color="k", lw=0.6, ls="--")
    ax.text(1.0, 57, "official eval (±3 cm)", ha="center", fontsize=8)
    ax.text(3.5, 57, "harder eval (±5 cm)", ha="center", fontsize=8)
    ax.set_xticks(x, [f"seed {s}" for _, s in seeds])
    ax.set_ylabel("Successes / 50")
    ax.set_ylim(0, 62)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, -0.42))
    fig.savefig(FIG / "fig_final_seeds.png")
    plt.close(fig)


def fig_v2b_failures() -> None:
    """Li v2b failure rate by green-block y offset, both evaluations pooled."""
    eps = [e for kind in ("runs", "wide") for v in read_runs(kind, "ashley").values() for e in v]
    edges = [-0.05, -0.03, -0.01, 0.01, 0.03, 0.05001]
    labels = ["−5…−3", "−3…−1", "−1…+1", "+1…+3", "+3…+5"]
    fails, totals = [0] * 5, [0] * 5
    for e in eps:
        dy = e["factors"]["object_position"]["green_block"][1] - EVAL_CENTRE["green_block"][1]
        b = next(i for i in range(5) if edges[i] <= dy < edges[i + 1])
        totals[b] += 1
        fails[b] += e["status"] != "succeeded"
    rates = [f / t * 100 for f, t in zip(fails, totals)]
    fig, ax = plt.subplots(figsize=(4.2, 2.3))
    ax.bar(labels, rates, color=["#8c8c8c"] * 4 + ["#d13b3b"])
    for i, (f, t) in enumerate(zip(fails, totals)):
        ax.text(i, rates[i] + 2, f"{f}/{t}", ha="center", fontsize=7)
    ax.set_xlabel("Green block y offset from eval centre (cm; + = away from robot)")
    ax.set_ylabel("Failure rate (%)")
    ax.set_ylim(0, 95)
    fig.savefig(FIG / "fig_v2b_green_y.png")
    plt.close(fig)
    print("v2b by green y:", list(zip(labels, fails, totals)))


def fig_v2b_te() -> None:
    """Harder evaluation: v2b open loop (graded runs) vs. the same weights with temporal ensembling (REMOTE_TESTS
    item 4, report/incoming/4), paired episodes, failure rate by green-block y offset."""
    te_dir = ROOT / "report" / "incoming" / "4"
    series = {"open loop (100-step chunks)": [e for v in read_runs("wide", "ashley").values() for e in v]}
    te = []
    for path in sorted(te_dir.glob("v2b_te_seed-*.jsonl")):
        te += [r for r in map(json.loads, path.read_text().splitlines()) if r["type"] == "episode"]
    series["temporal ensembling (k = 0.01)"] = te
    edges = [-0.05, -0.03, -0.01, 0.01, 0.03, 0.05001]
    labels = ["−5…−3", "−3…−1", "−1…+1", "+1…+3", "+3…+5"]
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    x = np.arange(5)
    for k, ((name, eps), col) in enumerate(zip(series.items(), ("#8c8c8c", MODEL_COLOUR["eric"]))):
        fails, totals = [0] * 5, [0] * 5
        for e in eps:
            dy = e["factors"]["object_position"]["green_block"][1] - EVAL_CENTRE["green_block"][1]
            b = next(i for i in range(5) if edges[i] <= dy < edges[i + 1])
            totals[b] += 1
            fails[b] += e["status"] != "succeeded"
        rates = [f / t * 100 for f, t in zip(fails, totals)]
        ok = sum(e["status"] == "succeeded" for e in eps)
        ax.bar(x + (k - 0.5) * 0.38, rates, width=0.38, color=col, label=f"{name}: {ok}/{len(eps)}")
        for i, (f, t) in enumerate(zip(fails, totals)):
            ax.text(x[i] + (k - 0.5) * 0.38, rates[i] + 2, f"{f}/{t}", ha="center", fontsize=6)
        print(f"v2b wide {name} by green y:", list(zip(labels, fails, totals)))
    ax.set_xticks(x, labels)
    ax.set_xlabel("Green block y offset from eval centre (cm; + = away from robot)")
    ax.set_ylabel("Failure rate (%)")
    ax.set_ylim(0, 95)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(FIG / "fig_v2b_te_green_y.png")
    plt.close(fig)


def dataset_first_positions() -> dict[str, np.ndarray]:
    import pyarrow.dataset as ds

    keys = [f"object_position.{b}" for b in EVAL_CENTRE]
    t = ds.dataset(DATASET / "data", format="parquet").to_table(
        columns=["episode_index", *keys], filter=ds.field("frame_index") == 0)
    rows = t.sort_by("episode_index").to_pylist()
    return {b: np.array([r[f"object_position.{b}"][:2] for r in rows]) for b in EVAL_CENTRE}


def fig_ranges() -> None:
    """Recording vs evaluation placement ranges, with the v6 demo start positions and eval starts."""
    demo = dataset_first_positions()
    evals = {b: [] for b in EVAL_CENTRE}
    for v in read_runs("runs", "eric").values():
        for e in v:
            for b in EVAL_CENTRE:
                evals[b].append(e["factors"]["object_position"][b][:2])
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for b, (cx, cy) in DEFAULT_REC_CENTRE.items():
        ax.add_patch(Rectangle((cx - .05, cy - .05), .1, .1, fill=False, ls=":", ec=BLOCK_COLOUR[b], lw=1))
    for b, (cx, cy) in EVAL_CENTRE.items():
        ax.add_patch(Rectangle((cx - .05, cy - .05), .1, .1, fill=False, ls="--", ec=BLOCK_COLOUR[b], lw=1))
        ax.add_patch(Rectangle((cx - .03, cy - .03), .06, .06, fill=True, alpha=.12, fc=BLOCK_COLOUR[b],
                               ec=BLOCK_COLOUR[b], lw=1.2))
        ax.scatter(*demo[b].T, s=5, color=BLOCK_COLOUR[b], alpha=.7, lw=0)
        ev = np.array(evals[b])
        ax.scatter(*ev.T, s=7, marker="x", color="k", alpha=.35, lw=.6)
    ax.plot([], [], ls=":", color="k", label="course default recording (±5 cm)")
    ax.plot([], [], ls="--", color="k", label="v6 recording (eval centre ±5 cm)")
    ax.add_patch(Rectangle((0, 0), 0, 0, fc="0.85", ec="k", label="official eval (±3 cm)"))
    ax.scatter([], [], s=6, color="0.3", label="v6 demo start (198)")
    ax.scatter([], [], s=7, marker="x", color="k", label="eval start, seeds 42/31415/27182 (150)")
    ax.set_aspect("equal")
    ax.set_xlim(3.17, 3.58)
    ax.set_ylim(0.64, 1.03)
    ax.set_xlabel("x (m, env frame)")
    ax.set_ylabel("y (m)")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(FIG / "fig_ranges.png")
    plt.close(fig)


def parse_loss(path: Path) -> tuple[np.ndarray, np.ndarray]:
    losses = [float(m.group(1)) for m in re.finditer(r"loss:([0-9.]+)", path.read_text())]
    steps = np.arange(1, len(losses) + 1) * 200  # log_freq 200
    return steps, np.array(losses)


def fig_loss() -> None:
    fig, ax = plt.subplots(figsize=(4.4, 2.4))
    for name, col in (("v0", "#b9b9b9"), ("v1", "#1f4e9c")):
        s, l = parse_loss(DATA / "eric" / "train" / f"act_{name}_loss.txt")
        ax.plot(s / 1000, l, color=col, lw=1, label=f"act_{name} (final {l[-1]:.3f})")
    ax.set_yscale("log")
    ax.set_xlabel("Training step (k)")
    ax.set_ylabel("Training loss (L1 + 10·KL)")
    ax.legend(frameon=False)
    fig.savefig(FIG / "fig_loss_v0_v1.png")
    plt.close(fig)


def grab(video: Path, t: float, out: Path, crop: str | None = None) -> None:
    vf = ["-vf", crop] if crop else []
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                    *vf, str(out)], check=True)


def montage(paths: list[list[Path]], titles: list[str], rows: list[str], out: Path, w: float = 6.4) -> None:
    nr, nc = len(paths), len(paths[0])
    fig, axes = plt.subplots(nr, nc, figsize=(w, w / nc * 0.75 * nr + 0.3))
    axes = np.atleast_2d(axes)
    for i in range(nr):
        for j in range(nc):
            ax = axes[i, j]
            ax.imshow(plt.imread(paths[i][j]))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(titles[j], fontsize=8)
            if j == 0:
                ax.set_ylabel(rows[i], fontsize=8)
    fig.subplots_adjust(wspace=0.03, hspace=0.05)
    fig.savefig(out)
    plt.close(fig)


def fig_frames() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Dataset episode 0 (frames 0-2274, 60 Hz; grasp closures near frames 345 / 1155 / 1965).
        times = [(0.05, "t = 0 s (reset)"), (5.9, "5.9 s: grasp bridge"), (19.4, "19.4 s: grasp cylinder"),
                 (37.85, "37.9 s: done")]
        grid = []
        for cam in ("front", "wrist"):
            v = DATASET / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
            row = []
            for k, (t, _) in enumerate(times):
                p = tmp / f"ds_{cam}_{k}.png"
                grab(v, t, p)
                row.append(p)
            grid.append(row)
        montage(grid, [n for _, n in times], ["front", "wrist"], FIG / "fig_dataset_frames.png")
        # Rollout video on the corrected simulator (REMOTE_TESTS item 3): left half wrist, right half front
        # (1280x480, 30 fps, 38 s). Not committed (7.5 MB); report/incoming/3/command.txt regenerates it.
        # Block-in-box times from act_v6_fixed_seed42.jsonl: bridge 11.87 s, cylinder 24.45 s, triangle 37.05 s.
        video = ROOT / "report" / "incoming" / "3" / "ep001_success.mp4"
        if not video.exists():
            print(f"skip fig_rollout_frames.png: {video.relative_to(ROOT)} missing (REMOTE_TESTS item 3)")
            return
        times = [(0.5, "0.5 s"), (7.0, "7 s: bridge lifted"), (18.0, "18 s: cylinder"), (30.0, "30 s: triangle"),
                 (37.0, "37 s (success)")]
        grid = [[], []]
        for k, (t, _) in enumerate(times):
            for r, crop in enumerate(("crop=640:480:640:0", "crop=640:480:0:0")):
                p = tmp / f"ro_{r}_{k}.png"
                grab(video, t, p, crop)
                grid[r].append(p)
        montage(grid, [n for _, n in times], ["front", "wrist"], FIG / "fig_rollout_frames.png")


def fig_coverage_panels() -> None:
    """Combine the verifier's own heatmaps (store.py verify output) into report panels."""
    v = DATA / "eric" / "verify"
    cov, fine = FIG / "coverage_v6", FIG / "coverage_v6_fine"
    names = ["object_pose__green_block", "object_pose__blue_block", "object_pose__red_block",
             "image_augmentation__rect_light"]
    grid = [[v / "v0" / f"{n}.png" for n in names], [v / "v1" / f"{n}.png" for n in names],
            [cov / f"{n}.png" for n in names]]
    montage(grid, ["green (bridge)", "blue (cylinder)", "red (triangle)", "lighting"],
            ["v0 (default)", "v1", "v6 (final)"], FIG / "fig_coverage_v0_v1_v6.png", w=7.0)
    grid = [[fine / f"{n.replace('__', '_fine__')}.png" for n in names]]
    montage(grid, ["green 6×6, ≥2", "blue 6×6, ≥2", "red 6×6, ≥2", "lighting 5×5, ≥5"], ["v6, strict"],
            FIG / "fig_coverage_v6_strict.png", w=7.0)


def fig_placeholder(name: str, text: str, size=(6.4, 2.2)) -> None:
    fig, ax = plt.subplots(figsize=size)
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="0.93", ec="0.5", ls="--", transform=ax.transAxes))
    ax.text(.5, .5, "PLACEHOLDER\n" + text, ha="center", va="center", fontsize=10, color="0.35",
            transform=ax.transAxes)
    ax.axis("off")
    fig.savefig(FIG / name)
    plt.close(fig)


def print_stats() -> None:
    for kind in ("runs", "wide"):
        for m, label in MODELS:
            k = n = 0
            for v in read_runs(kind, m).values():
                n += len(v)
                k += sum(e["status"] == "succeeded" for e in v)
            lo, hi = wilson(k, n)
            print(f"{kind:5s} {label:15s} {k}/{n}  Wilson95 {lo*100:.1f}-{hi*100:.1f}%")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_iteration()
    fig_final()
    fig_v2b_failures()
    fig_v2b_te()
    fig_ranges()
    fig_loss()
    fig_frames()
    fig_coverage_panels()
    fig_placeholder("placeholder_loss_v6.png",
                    "act_v6 training-loss curve (200k steps)\nlog not archived; see REMOTE_TESTS.md item 1")
    # Figure 3 (wrist_front.png, actions_observations.png) is a screenshot of
    # the LeRobot dataset visualizer Space, added by hand; not generated here.
    print_stats()
