"""Make a local copy of lerobot/smolvla_base whose features match the toy-blocks data.

    uv run python scripts/smolvla/prepare_base_model.py [out_dir]   (default: models/smolvla_base_toyblocks)

The pretrained VLM and action expert weights are unchanged; only input_features and
output_features in config.json are replaced (9-dim state, wrist and front 480x640 cameras,
8-dim action), so lerobot-train can fine-tune from it with --policy.path.
"""

import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REVISION = "d9f33c94a60fb382c90dea2164c96845bd955e28"
FEATURES = {
    "input_features": {
        "observation.state": {"type": "STATE", "shape": [9]},
        "observation.images.wrist": {"type": "VISUAL", "shape": [3, 480, 640]},
        "observation.images.front": {"type": "VISUAL", "shape": [3, 480, 640]},
    },
    "output_features": {"action": {"type": "ACTION", "shape": [8]}},
}

out = Path(sys.argv[1] if len(sys.argv) > 1 else "models/smolvla_base_toyblocks")
src = Path(snapshot_download("lerobot/smolvla_base", revision=REVISION))
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(src, out, ignore=shutil.ignore_patterns("*.gif", "*.ipynb"))

config_path = out / "config.json"
config = json.loads(config_path.read_text())
config.update(FEATURES)
config_path.write_text(json.dumps(config, indent=4))
print(f"base model ready at {out}")
