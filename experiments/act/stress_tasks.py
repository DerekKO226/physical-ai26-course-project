"""Generate separate local stress tasks. Never edit the public evaluator."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
base = (root.parents[1] / "eval/toy_blocks_collection_eval.py").read_text()
expected = json.loads((root / "protocol.json").read_text())["eval_sha256"]
assert hashlib.sha256(base.encode()).hexdigest().upper() == expected
for name in ("wide", "outer", "dim", "left", "right", "south", "combo"):
    code = base.replace("Public-ToyBlocksCollection-Eval-v0", f"Local-ToyBlocksCollection-{name}-v0")
    if name == "dim":
        code = code.replace("intensity_range=(2500.0, 8000.0)", "intensity_range=(1200.0, 2400.0)")
    else:
        limits = "(-0.05, 0.05)" if name in ("wide", "combo") else "(-0.065, 0.065)"
        assert code.count("(-0.03, 0.03)") == 6
        code = code.replace("(-0.03, 0.03)", limits)
        if name in ("left", "right"):
            x = "(-0.065, -0.045)" if name == "left" else "(0.045, 0.065)"
            code = code.replace(limits, x, 1).replace(limits, "(0.035, 0.065)", 1)
        if name == "combo":
            code = code.replace("intensity_range=(2500.0, 8000.0)", "intensity_range=(1200.0, 2400.0)")
        if name == "south":
            code = code.replace('"y": (-0.065, 0.065)', '"y": (-0.065, -0.043)', 1)
    dest = root / "robustness" / (name + ".py")
    if dest.exists():
        assert dest.read_text() == code
    else:
        with dest.open("x", newline="\n") as f:
            f.write(code)
