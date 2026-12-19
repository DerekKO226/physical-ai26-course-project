"""Average the last three checkpoints without changing the training directory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("run", choices=["fast1360", "fast1200", "trainfix19"])
args = parser.parse_args()
label = {"fast1360": "m1360", "fast1200": "mean678", "trainfix19": "fix19"}[args.run]
out = here / label
out.mkdir(exist_ok=False)


def checkpoint(step):
    root = here / args.run / "checkpoints" / str(step)
    meta = json.loads((root / "training_state/training_step.json").read_text())
    if meta["step"] != step:
        raise ValueError(f"Incorrect step in {root}")
    return root / "pretrained_model"


def mix(reference, donor, fraction, destination):
    subprocess.run([sys.executable, here.parent / "interpolate-act-checkpoints.py",
                    "--reference", reference, "--donor", donor,
                    "--donor-weight", str(fraction), "--output", destination], check=True)


mix(checkpoint(206000), checkpoint(207000), 0.5, out / "mid")
mix(checkpoint(208000), out / "mid", 2 / 3, out / "pretrained_model")
cfg = out / "pretrained_model/config.json"
config = json.loads(cfg.read_text())
config.update(pretrained_path=None, push_to_hub=False, n_action_steps=1, temporal_ensemble_coeff=0.003)
cfg.write_text(json.dumps(config, indent=2) + "\n")
