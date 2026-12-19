"""V6 expert with training-only sampling of the lower Y band and low lighting."""
import os
from pathlib import Path
import runpy
import traceback

study = Path(__file__).resolve().parents[2]
entry = runpy.run_path(str(study / "source/scripts/datagen/generate.py"))["main"]
configure = entry.__globals__["_configure_env_cfg"]


def configure_extra(env_cfg, *args):
    region = os.environ["ACT_V6_REGION"]
    terms = [event.params["pose_ranges"] for event in vars(env_cfg.events).values()
             if "pose_ranges" in getattr(event, "params", {})]
    poses, = terms
    for block in poses.values():
        block.update(x=(-0.065, 0.065), y=(-0.065, 0.065))
    green=poses["green_block"]
    green.update(y=(-0.065,-0.043))
    if region == "southwest":
        green.update(x=(-0.065,-0.018))
    elif region == "southeast":
        green.update(x=(0.005,0.065))
    elif region == "dusk":
        green.update(x=(-0.035,0.045),y=(-0.056,-0.029))
        lights, = [event.params for event in vars(env_cfg.events).values() if "intensity_range" in getattr(event,"params",{})]
        lights.update(intensity_range=(1200.,2400.), color_temperature_range=(3000.,6500.))
        print("Training lights",lights,flush=True)
    else: raise ValueError(region)
    print("Extra training positions", poses, flush=True)
    configure(env_cfg, *args)


entry.__globals__["_configure_env_cfg"] = configure_extra
try:
    entry()
except Exception:
    traceback.print_exc()
    os._exit(1)
