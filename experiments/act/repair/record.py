"""V6 expert with training-only sampling of the upper corners and wider workspace."""
import os
from pathlib import Path
import runpy
import traceback

study = Path(__file__).resolve().parents[1]
entry = runpy.run_path(str(study / "source/scripts/datagen/generate.py"))["main"]
configure = entry.__globals__["_configure_env_cfg"]


def configure_extra(env_cfg, *args):
    region = os.environ["ACT_V6_REGION"]
    terms = [event.params["pose_ranges"] for event in vars(env_cfg.events).values()
             if "pose_ranges" in getattr(event, "params", {})]
    poses, = terms
    for block in poses.values():
        block.update(x=(-0.065, 0.065), y=(-0.065, 0.065))
    if region in ("left", "right"):
        x = (-0.067, -0.045) if region == "left" else (0.045, 0.067)
        poses["green_block"].update(x=x, y=(0.035, 0.067))
    elif region != "wide":
        raise ValueError(region)
    print("Extra training positions", poses, flush=True)
    configure(env_cfg, *args)


entry.__globals__["_configure_env_cfg"] = configure_extra
try:
    entry()
except Exception:
    traceback.print_exc()
    os._exit(1)
