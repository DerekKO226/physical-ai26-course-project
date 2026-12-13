"""Prepare one ACT inference checkpoint by interpolation in a common normalization space."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copy2

import numpy as np
from safetensors.numpy import load_file, save_file


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def processor(directory, filename, name):
    steps = json.loads((directory / filename).read_text())["steps"]
    step, = (step for step in steps if step["registry_name"] == name)
    return load_file(str(directory / step["state_file"])), step["config"]


def stats(table, key, epsilon=0.0):
    mean = table[f"{key}.mean"].astype(np.float64)
    scale = table[f"{key}.std"].astype(np.float64) + epsilon
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError(f"Invalid {key} normalization")
    return mean, scale


def adjust_input(weights, layer, original, common):
    old_mean, old_scale = original
    new_mean, new_scale = common
    key_w, key_b = f"model.{layer}.weight", f"model.{layer}.bias"
    weight, bias = weights[key_w], weights[key_b]
    new_weight = (weight * (new_scale / old_scale)[None, :]).astype(weight.dtype)
    new_bias = (bias + weight @ ((new_mean - old_mean) / old_scale)).astype(bias.dtype)
    probe = new_mean + np.linspace(-2, 2, len(new_mean)) * new_scale
    np.testing.assert_allclose(weight @ ((probe - old_mean) / old_scale) + bias,
                               new_weight @ ((probe - new_mean) / new_scale) + new_bias, atol=1e-5, rtol=1e-6)
    weights[key_w], weights[key_b] = new_weight, new_bias


def adjust_output(weights, original, common):
    old_mean, old_scale = original
    new_mean, new_scale = common
    key_w, key_b = "model.action_head.weight", "model.action_head.bias"
    weight, bias = weights[key_w], weights[key_b]
    new_weight = (weight * (old_scale / new_scale)[:, None]).astype(weight.dtype)
    new_bias = ((old_scale * bias + old_mean - new_mean) / new_scale).astype(bias.dtype)
    probe = np.linspace(-2, 2, weight.shape[1])
    np.testing.assert_allclose(old_scale * (weight @ probe + bias) + old_mean,
                               new_scale * (new_weight @ probe + new_bias) + new_mean, atol=1e-5, rtol=1e-6)
    weights[key_w], weights[key_b] = new_weight, new_bias


def rebase(old, donor, reference):
    pre = "policy_preprocessor.json"
    post = "policy_postprocessor.json"
    donor_in, donor_cfg = processor(donor, pre, "normalizer_processor")
    ref_in, ref_cfg = processor(reference, pre, "normalizer_processor")
    donor_out, _ = processor(donor, post, "unnormalizer_processor")
    ref_out, _ = processor(reference, post, "unnormalizer_processor")
    if donor_cfg["norm_map"] != ref_cfg["norm_map"] or any(value != "MEAN_STD" for value in ref_cfg["norm_map"].values()):
        raise ValueError("Expected matching mean/std normalization")
    for key in ref_in:
        if key.startswith("observation.images.") and key.endswith((".mean", ".std")):
            np.testing.assert_array_equal(donor_in[key], ref_in[key], err_msg=key)
    if donor_cfg["eps"] != ref_cfg["eps"]:
        raise ValueError("Different normalization epsilons")
    ep = ref_cfg["eps"]
    for layer in ("encoder_robot_state_input_proj", "vae_encoder_robot_state_input_proj"):
        adjust_input(old, layer, stats(donor_in, "observation.state", ep), stats(ref_in, "observation.state", ep))
    adjust_input(old, "vae_encoder_action_input_proj", stats(donor_in, "action", ep), stats(ref_in, "action", ep))
    adjust_output(old, stats(donor_out, "action"), stats(ref_out, "action"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--donor-weight", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.donor_weight < 1 or args.output.exists():
        raise ValueError("Choose a new output and a donor weight strictly between zero and one")
    reference = json.loads((args.reference / "config.json").read_text())
    donor = json.loads((args.donor / "config.json").read_text())
    architecture = ("type", "input_features", "output_features", "n_obs_steps", "chunk_size",
                    "vision_backbone", "replace_final_stride_with_dilation", "pre_norm", "dim_model",
                    "n_heads", "dim_feedforward", "feedforward_activation", "n_encoder_layers",
                    "n_decoder_layers", "use_vae", "latent_dim", "n_vae_encoder_layers")
    if reference["type"] != "act" or any(reference[key] != donor[key] for key in architecture):
        raise ValueError("Expected two matching ACT architectures")
    ref_file = args.reference / "model.safetensors"
    donor_file = args.donor / "model.safetensors"
    model = load_file(str(ref_file))
    old = load_file(str(donor_file))
    if model.keys() != old.keys():
        raise ValueError("Checkpoint parameter keys differ")
    rebase(old, args.donor, args.reference)
    for key, weight in model.items():
        source = old[key]
        if (weight.shape, weight.dtype) != (source.shape, source.dtype):
            raise ValueError(f"Shape or dtype mismatch in {key}")
        if np.issubdtype(weight.dtype, np.floating):
            model[key] = np.ascontiguousarray((1 - args.donor_weight) * weight + args.donor_weight * source)
        else:
            np.testing.assert_array_equal(weight, source, err_msg=key)
    args.output.mkdir(parents=True)
    for path in args.reference.glob("policy_*"):
        copy2(path, args.output / path.name)
    reference.update(n_action_steps=1, temporal_ensemble_coeff=0.003)
    (args.output / "config.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
    save_file(model, str(args.output / "model.safetensors"), metadata={"format": "pt"})
    result = dict(reference_sha256=digest(ref_file), donor_sha256=digest(donor_file), donor_weight=args.donor_weight,
                  vision_stats_equal=True, normalization="reference", affine_transform_checks="passed",
                  model_sha256=digest(args.output / "model.safetensors"))
    (args.output / "interpolation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
