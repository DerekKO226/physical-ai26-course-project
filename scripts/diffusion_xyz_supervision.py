"""Train the existing Diffusion RGB encoder to estimate the target block offset."""

from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

XYZ_TARGET = "aux.block_minus_tip_xyz"
# The Toy Blocks collection scene's Franka base pose, in environment coordinates.
BASE_POSE = [3.3, 0.35, 0.28, 0.707, 0.0, 0.0, 0.707]
TIP_OFFSET = [0.0, 0.0, 0.1034]
XYZ_SCALE_M = 0.20


class GeometryPreprocessor:
    """Compute labels from raw, unnormalized joint measurements."""

    def __init__(self, preprocessor, block_position_key):
        self.preprocessor = preprocessor
        self.block_position_key = block_position_key

    def __call__(self, batch):
        from rollout_trajectory import franka_hand_pose

        joints = batch["observation.state"][:, -1, :7].detach().cpu().numpy()
        block_positions = batch[self.block_position_key][:, 0].detach().cpu().numpy()
        tips = []
        for angles in joints:
            hand, orientation = franka_hand_pose(angles, BASE_POSE)
            tips.append(hand + orientation.apply(TIP_OFFSET))
        relative = block_positions - np.asarray(tips)
        result = self.preprocessor(batch)
        result[XYZ_TARGET] = torch.as_tensor(
            relative / XYZ_SCALE_M,
            dtype=torch.float32,
            device=result["observation.state"].device,
        )
        return result

    def save_pretrained(self, *args, **kwargs):
        return self.preprocessor.save_pretrained(*args, **kwargs)


def make_xyz_head(policy, output_dim=3):
    encoder = policy.diffusion.rgb_encoder
    if policy.config.use_separate_rgb_encoder_per_camera:
        encoder = encoder[0]
    feature_dim = encoder.feature_dim * len(policy.config.image_features)
    return nn.Sequential(nn.Linear(feature_dim, 128), nn.ReLU(), nn.Linear(128, output_dim))


def geometry_visual_features(policy, batch):
    images = torch.stack([batch[key] for key in policy.config.image_features], dim=1)
    encoder = policy.diffusion.rgb_encoder
    if policy.config.use_separate_rgb_encoder_per_camera:
        visual = torch.cat(
            [camera_encoder(image) for camera_encoder, image in zip(encoder, images.unbind(1), strict=True)],
            dim=-1,
        )
    else:
        visual = encoder(images.flatten(0, 1)).reshape(images.shape[0], -1)
    return visual


class GeometryPredictor:
    """Predict offsets in metres from preprocessed, batched camera images."""

    def __init__(self, policy, checkpoint):
        self.policy = policy
        parameter = next(policy.diffusion.parameters())
        self.head = make_xyz_head(policy).to(device=parameter.device, dtype=parameter.dtype)
        self.head.load_state_dict(load_file(str(Path(checkpoint) / "xyz_aux_head.safetensors")))
        self.head.eval()

    @torch.inference_mode()
    def __call__(self, batch):
        visual = geometry_visual_features(self.policy, batch)
        xyz = self.head(visual) * XYZ_SCALE_M
        return {"offset_xyz_m": xyz, "xy_error_m": xyz[:, :2].norm(dim=-1)}


def enable_xyz_supervision(policy, weight, *, block_name):
    """Train a geometry head and export it alongside the standard checkpoint."""
    encoder = policy.diffusion.rgb_encoder
    separate = policy.config.use_separate_rgb_encoder_per_camera
    encoders = list(encoder) if separate else [encoder]
    head = make_xyz_head(policy)
    # The standard Diffusion optimizer already uses diffusion.parameters().
    parameter = next(policy.diffusion.parameters())
    policy.diffusion.xyz_aux_head = head.to(device=parameter.device, dtype=parameter.dtype)
    original_forward = policy.forward
    original_save = policy._save_pretrained

    def forward(self, batch):
        features = []
        handles = [
            rgb.register_forward_hook(lambda _module, _input, output: features.append(output))
            for rgb in encoders
        ]
        try:
            loss, metrics = original_forward(batch)
        finally:
            for handle in handles:
                handle.remove()

        batch_size = batch[XYZ_TARGET].shape[0]
        if separate:
            visual = torch.cat(
                [feature.reshape(batch_size, self.config.n_obs_steps, -1)[:, -1] for feature in features],
                dim=-1,
            )
        else:
            visual = features[0].reshape(batch_size, self.config.n_obs_steps, -1)[:, -1]
        estimate = self.diffusion.xyz_aux_head(visual)
        target = batch[XYZ_TARGET]
        xyz_loss = F.smooth_l1_loss(estimate, target)
        error = estimate.detach() - target
        metrics = {
            **(metrics or {}),
            "diffusion_loss": loss.detach().item(),
            "xyz_aux_loss": xyz_loss.detach().item(),
            "xyz_mae_cm": error.abs().mean().item() * XYZ_SCALE_M * 100,
            "xy_offset_error_cm": error[:, :2].norm(dim=-1).mean().item() * XYZ_SCALE_M * 100,
        }
        return loss + weight * xyz_loss, metrics

    def save(self, directory):
        # Store the learned encoder and denoiser in an ordinary LeRobot checkpoint.
        auxiliary_head = self.diffusion.xyz_aux_head
        del self.diffusion.xyz_aux_head
        try:
            original_save(directory)
        finally:
            self.diffusion.xyz_aux_head = auxiliary_head
        save_file(
            {name: value.detach().cpu().contiguous() for name, value in auxiliary_head.state_dict().items()},
            str(Path(directory) / "xyz_aux_head.safetensors"),
            metadata={"target_block": block_name, "output": "block_minus_tip_xyz", "scale_m": str(XYZ_SCALE_M)},
        )

    policy.forward = MethodType(forward, policy)
    policy._save_pretrained = MethodType(save, policy)
    return policy
