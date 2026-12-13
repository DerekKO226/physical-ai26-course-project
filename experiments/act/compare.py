"""Select an ACT variant on a development seed and compare on separate test seeds."""
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import sys

study = Path(__file__).resolve().parent
variants = {"te01": 0.01, "avg01": 0.01, "avg003": 0.003}
weights = {180000: 0.2, 190000: 0.3, 200000: 0.5}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, result):
    if path.exists():
        assert read(path) == result
    else:
        with path.open("x") as f:
            json.dump(result, f, indent=2)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build():
    import torch
    from safetensors.torch import load_file, save_file

    original = study / "te01/pretrained_model"
    assert digest(original / "model.safetensors") == digest(study / "train/checkpoints/200000/pretrained_model/model.safetensors")
    average = {}
    for step, ratio in weights.items():
        src = study / f"train/checkpoints/{step}/pretrained_model"
        assert read(src.parent / "training_state/training_step.json")["step"] == step
        for file in original.glob("policy_*processor*.safetensors"):
            first = load_file(file)
            other = load_file(src / file.name)
            assert first.keys() == other.keys() and all(torch.equal(first[k], other[k]) for k in first)
        tensors = load_file(src / "model.safetensors")
        if average:
            assert tensors.keys() == average.keys()
        for key, tensor in tensors.items():
            if not tensor.is_floating_point():
                if key in average:
                    assert torch.equal(average[key], tensor)
                average[key] = tensor
            elif key in average:
                average[key].add_(tensor, alpha=ratio)
            else:
                average[key] = tensor * ratio
    assert all(torch.isfinite(t).all().item() for t in average.values())
    hashes = {}
    for name, coef in variants.items():
        dest = study / name / "pretrained_model"
        if name != "te01" and not dest.exists():
            stage = study / name / "staging"
            stage.mkdir(parents=True)
            for file in original.glob("policy_*"):
                shutil.copy2(file, stage / file.name)
            config = read(original / "config.json")
            config["temporal_ensemble_coeff"] = coef
            save(stage / "config.json", config)
            save_file(average, stage / "model.safetensors", metadata={"format": "pt"})
            stage.rename(dest)
        hashes[name] = digest(dest / "model.safetensors")
    assert hashes["avg01"] == hashes["avg003"] != hashes["te01"]
    save(study / "variants.json", dict(hashes=hashes, coefficients=variants,
        step_weights={str(k): v for k, v in weights.items()}, validation_seed=73517,
        validation_trials=20, criterion="Highest successes, then shortest median success time, then lower p95"))


def episodes(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    return rows[1:]


def summarize(rows):
    successes = [row for row in rows if row["status"] == "succeeded"]
    times = sorted((row["progress"]["tracked_steps"] + 1) / 60 for row in successes)
    misses = {color: sum(row["status"] == "failed" and row["progress"]["lift_m"][color + "_block"] < 0.035
                        for row in rows) for color in ("green", "blue", "red")}
    return dict(trials=len(rows), successes=len(times), success_rate=len(times) / len(rows),
                median_success_seconds=round(statistics.median(times), 4) if times else None,
                p95_success_seconds=round(times[(95*len(times)-1)//100], 4) if times else None,
                failures_with_lift_below_35mm=misses)


def match(a, b):
    return all(a[key] == b[key] for key in ["episode", "factors", "instruction"])


def select():
    data = {name: episodes(study / "development" / name / "seed-73517/rollout.jsonl") for name in variants}
    scores = {name: summarize(rows) for name, rows in data.items()}
    assert all(len(rows) == 20 for rows in data.values())
    def score(name):
        s = scores[name]
        return (-s["successes"], s["median_success_seconds"] or 60, s["p95_success_seconds"] or 60)
    choice = min(["avg01", "avg003"], key=score)
    matched = {name: sum(match(x, y) for x, y in zip(data["te01"], rows, strict=True)) for name, rows in data.items()}
    save(study / "selection.json", dict(optimized=choice, scores=scores, exact_matches_to_base=matched))


def compare():
    choice = read(study / "selection.json")["optimized"]
    seeds = read(study / "protocol.json")["eval_seeds"]
    data = {name: [row for seed in seeds for row in episodes(study / "test" / name / f"seed-{seed}/rollout.jsonl")]
            for name in ("te01", choice)}
    assert all(len(rows) == 200 for rows in data.values())
    pairs = [(x, y) for x, y in zip(data["te01"], data[choice], strict=True) if match(x, y)]
    result = dict(scores={name: summarize(rows) for name, rows in data.items()}, exact_matches=len(pairs),
        recovered=sum(x["status"] == "failed" and y["status"] == "succeeded" for x, y in pairs),
        lost=sum(x["status"] == "succeeded" and y["status"] == "failed" for x, y in pairs))
    save(study / "results.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    {"build": build, "select": select, "compare": compare}[sys.argv[1]]()
