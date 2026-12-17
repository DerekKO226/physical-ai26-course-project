"""Photo figures of the report (CPU): one matching_v1 episode (front and wrist camera) and one scene of each test.
Usage: CUDA_VISIBLE_DEVICES="" .venv/bin/python notes/act/raw/advanced/report_photos.py"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lerobot.datasets.lerobot_dataset import LeRobotDataset

OUT = "notes/act/figures/"
EP, FRAMES = 0, (25, 300, 480, 640, 1020, 1360, 1740, 2140)
ds = LeRobotDataset("local/matching_v1", root="datasets/local/matching_v1")
start = int(ds.meta.episodes["dataset_from_index"][EP])
fig, ax = plt.subplots(2, len(FRAMES), figsize=(16, 3.2))
for j, f in enumerate(FRAMES):
    it = ds[start + f]
    for i, cam in enumerate(("front", "wrist")):
        ax[i, j].imshow(it[f"observation.images.{cam}"].permute(1, 2, 0).numpy()); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    ax[0, j].set_title(f"{f / ds.fps:.1f} s", fontsize=10)
ax[0, 0].set_ylabel("front"); ax[1, 0].set_ylabel("wrist")
fig.tight_layout(pad=0.3); fig.savefig(OUT + "matching_episode.jpg", dpi=130, bbox_inches="tight", pad_inches=0.05); plt.close(fig)

fig, ax = plt.subplots(1, 4, figsize=(14, 2.9))
for a, t in zip(ax, ("seen", "novel", "same2", "same1")):
    z = np.load(f"outputs/cm_dev/{t}.npz"); i = 0
    a.imshow(z["front"][i]); a.set_xticks([]); a.set_yticks([])
    a.set_title(f"{t}: blocks " + ", ".join(map(str, z["blocks"][i])), fontsize=9)
fig.tight_layout(pad=0.3); fig.savefig(OUT + "test_scenes.jpg", dpi=130, bbox_inches="tight", pad_inches=0.05)
