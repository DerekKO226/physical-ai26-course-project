from __future__ import annotations

import hashlib
import random
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.assets import NVIDIA_NUCLEUS_DIR

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

DEFAULT_HDR_TEXTURES = [
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/abandoned_parking_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/evening_road_01_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/lakeside_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/autoshop_01_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/carpentry_shop_01_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/hospital_room_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/hotel_room_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/old_bus_depot_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/small_empty_house_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/surgery_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Studio/photo_studio_01_4k.hdr",
]


class randomize_light(ManagerTermBase):
    """Randomize a USD light (DomeLight, RectLight, ...) on each reset.

    Normal collection samples come from a private RNG seeded with
    ``env.cfg.seed`` and the asset name. Rollout supplies counted episode ids;
    in that mode each sample is keyed by the seed and counted episode id, and
    auto-resets restore the current value instead of advancing the sequence.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        asset_name = cfg.params["asset_cfg"].name
        seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = random.Random(f"{seed}:{asset_name}")

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        intensity_range: tuple[float, float],
        color_variation: float,
        textures: list[str],
        color_temperature_range: tuple[float, float] | None = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("light"),
    ):
        from .scene_factors import env_prims, is_env_scoped

        ids = list(range(env.num_envs) if env_ids is None else sorted(env_ids.tolist()))
        prims = env_prims(env.scene, asset_cfg.name, ids)
        # A global (non env-scoped) light has a single prim shared by all envs: sample it once.
        if not is_env_scoped(env.scene, asset_cfg.name):
            ids = ids[:1]
            prims = prims[:1]

        stored = getattr(env, "_rollout_light_values", {})
        for env_id, prim in zip(ids, prims):
            episode_id = _rollout_episode_id(env, env_id)
            if episode_id is not None and not _is_explicit_rollout_reset(env):
                # IsaacLab auto-reset of an env that finished early: keep the light of its counted episode.
                previous = stored.get((asset_cfg.name, env_id))
                if previous is not None:
                    _apply_light(prim, previous)
                continue
            rng = self._rng if episode_id is None else _episode_rng(env, f"light:{asset_cfg.name}", episode_id)
            values = _sample_light(rng, intensity_range, color_variation, textures, color_temperature_range)
            _apply_light(prim, values)
            if episode_id is not None:
                stored[(asset_cfg.name, env_id)] = values
        if stored:
            env._rollout_light_values = stored


def _sample_light(rng, intensity_range, color_variation, textures, color_temperature_range) -> dict:
    """One light sample (the draws, in order, of ``randomize_light``)."""
    values = {"intensity": rng.uniform(*intensity_range)}
    offsets = [rng.uniform(-color_variation, color_variation) for _ in range(3)]
    avg = sum(offsets) / 3
    values["color"] = tuple(max(0.0, min(1.0, 0.75 + o - avg)) for o in offsets)
    if color_temperature_range is not None:
        values["color_temperature"] = rng.uniform(*color_temperature_range)
    if textures:
        values["texture"] = rng.choice(textures)
    return values


def _apply_light(prim, values: dict) -> None:
    prim.GetAttribute("inputs:intensity").Set(values["intensity"])
    prim.GetAttribute("inputs:color").Set(values["color"])
    if "color_temperature" in values:
        prim.GetAttribute("inputs:enableColorTemperature").Set(True)
        prim.GetAttribute("inputs:colorTemperature").Set(values["color_temperature"])
    if "texture" in values:
        prim.GetAttribute("inputs:texture:file").Set(values["texture"])


class randomize_light_layouts(randomize_light):
    """``randomize_light`` that keeps each light sample for ``repeats`` consecutive resets of its env.

    For paired demonstrations: the same scene layout is recorded several times with only another factor (e.g. the
    object colors) changed. Each prim (one per env, or the shared one of a global light) counts its own resets.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._count: dict[str, int] = {}
        self._values: dict[str, dict] = {}

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        intensity_range: tuple[float, float],
        color_variation: float,
        textures: list[str],
        color_temperature_range: tuple[float, float] | None = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("light"),
        repeats: int = 1,
    ):
        from .scene_factors import env_prims, is_env_scoped

        ids = range(env.num_envs) if env_ids is None else sorted(env_ids.tolist())
        prims = env_prims(env.scene, asset_cfg.name, ids)
        if not is_env_scoped(env.scene, asset_cfg.name):
            prims = prims[:1]
        for prim in prims:
            key = str(prim.GetPath())
            count = self._count.get(key, 0)
            if count % repeats == 0:
                self._values[key] = _sample_light(self._rng, intensity_range, color_variation, textures, color_temperature_range)
            self._count[key] = count + 1
            _apply_light(prim, self._values[key])


def randomize_light_conditions(
    name: str = "light",
    intensity_range: tuple[float, float] = (1500.0, 3000.0),
    color_variation: float = 0.4,
    textures: list[str] | None = None,
    color_temperature_range: tuple[float, float] | None = None,
    repeats: int = 1,
) -> EventTerm:
    """Reset event: random light; with ``repeats`` > 1 each sample is kept for that many resets of its env."""
    params = {
        "asset_cfg": SceneEntityCfg(name),
        "intensity_range": intensity_range,
        "color_variation": color_variation,
        "textures": textures if textures is not None else DEFAULT_HDR_TEXTURES,
        "color_temperature_range": color_temperature_range,
    }
    if repeats == 1:
        return EventTerm(func=randomize_light, mode="reset", params=params)
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    return EventTerm(func=randomize_light_layouts, mode="reset", params={**params, "repeats": repeats})


class choose_object_references(ManagerTermBase):
    """Pick the episode's reference form on each reset (STAR-Gen S-PROP, Object Properties).

    A form (``"name"``, ``"color"``, ...) says how the task text refers to the objects of
    ``env.cfg.object_references``: by name ("the fork") or by a property ("the pink object"). The
    objects themselves never change. One form per episode, for every object, drawn with ``weights``
    (``env.cfg.reference_weights``) from a private RNG seeded with ``env.cfg.seed``. Rollout
    instead keys the form by the counted episode id, so auto-resets cannot shift later episodes.
    The chosen form is kept in ``env.object_reference_forms[env_id]``, which
    ``SingleArmFrankaTaskEnvCfg.task_text`` reads.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        from simulator.utils.scene_factors import reference_form_errors

        errors = reference_form_errors(env.cfg.object_references, cfg.params["weights"])
        if errors:
            raise ValueError("; ".join(errors))
        seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = random.Random(f"{seed}:object_references")
        weights = cfg.params["weights"]
        env.object_reference_forms = [max(weights, key=weights.get)] * env.num_envs

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, weights: dict[str, float]):
        from simulator.utils.scene_factors import pick_reference_form

        ids = list(range(env.num_envs) if env_ids is None else sorted(env_ids.tolist()))
        stored = getattr(env, "_rollout_reference_forms", {})
        for env_id in ids:
            episode_id = _rollout_episode_id(env, env_id)
            if episode_id is not None and not _is_explicit_rollout_reset(env):
                if env_id in stored:
                    env.object_reference_forms[env_id] = stored[env_id]
                continue
            rng = self._rng if episode_id is None else _episode_rng(env, "object_references", episode_id)
            env.object_reference_forms[env_id] = pick_reference_form(rng, weights)
            if episode_id is not None:
                stored[env_id] = env.object_reference_forms[env_id]
        if stored:
            env._rollout_reference_forms = stored


def choose_object_reference_forms(weights: dict[str, float]) -> EventTerm:
    """Reset event: each episode's task text refers to the objects in one form (see ``choose_object_references``)."""
    return EventTerm(func=choose_object_references, mode="reset", params={"weights": weights})


_POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def _rollout_episode_id(env, env_id: int) -> int | None:
    """Stable counted-episode id installed by ``scripts/rollout.py``, as the key of the episode's random factors.

    With ``env.cfg.rollout_scene_repeats`` = k > 1 (counterfactual evaluation), k consecutive counted episodes
    share one key and so the same scene; ``_rollout_scene_variant`` tells them apart.
    """
    episode_ids = getattr(env, "_rollout_episode_ids", None)
    return None if episode_ids is None else int(episode_ids[env_id]) // _rollout_scene_repeats(env)


def _rollout_scene_repeats(env) -> int:
    repeats = int(getattr(env.cfg, "rollout_scene_repeats", 1) or 1)
    if repeats < 1:
        raise ValueError(f"rollout_scene_repeats must be >= 1, got {repeats}")
    return repeats


def _rollout_scene_variant(env, env_id: int) -> int | None:
    """Index of the counted episode within its group of ``rollout_scene_repeats`` (0 without grouping)."""
    episode_ids = getattr(env, "_rollout_episode_ids", None)
    return None if episode_ids is None else int(episode_ids[env_id]) % _rollout_scene_repeats(env)


def _is_explicit_rollout_reset(env) -> bool:
    return bool(getattr(env, "_rollout_explicit_reset", False))


def _episode_seed(env, factor: str, episode_id: int) -> int:
    base = env.cfg.seed if env.cfg.seed is not None else 0
    payload = f"{base}:{factor}:{episode_id}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") & ((1 << 63) - 1)


def _episode_rng(env, factor: str, episode_id: int) -> random.Random:
    return random.Random(_episode_seed(env, factor, episode_id))


def _episode_torch_sample(env, factor: str, episode_id: int, low, high) -> torch.Tensor:
    generator = torch.Generator(device=env.device)
    generator.manual_seed(_episode_seed(env, factor, episode_id))
    low = torch.as_tensor(low, device=env.device)
    high = torch.as_tensor(high, device=env.device)
    return low + (high - low) * torch.rand((6,), generator=generator, device=env.device)


def reset_objects_apart(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_ranges: dict[str, dict[str, tuple[float, float]]],
    min_distance: float,
    max_retries: int,
):
    """Reset several objects to uniform random poses that keep them apart.

    Each object is offset from its default root pose by a sample from its ``pose_ranges`` entry, like
    ``reset_root_state_uniform``. An env whose objects end up closer than ``min_distance`` (xy distance
    between root positions) is resampled, up to ``max_retries`` times. If it is still too close after
    that, the last sample is used. In rollout the samples are keyed by the counted episode id, and an
    auto-reset restores the env's current offsets (see ``_rollout_episode_id``).
    """
    names = list(pose_ranges)
    rollout_ids = [_rollout_episode_id(env, int(env_id)) for env_id in env_ids.tolist()]
    stored = getattr(env, "_rollout_object_offsets", {})
    if rollout_ids and rollout_ids[0] is not None and not _is_explicit_rollout_reset(env):
        _write_object_offsets(env, env_ids, {name: stored[name][env_ids] for name in names})
        return
    offsets = _sample_apart_offsets(env, env_ids, pose_ranges, min_distance, max_retries, rollout_ids)
    _write_object_offsets(env, env_ids, offsets)
    if rollout_ids and rollout_ids[0] is not None:
        if not stored:
            stored = {name: torch.zeros((env.num_envs, 6), device=env.device) for name in names}
        for name in names:
            stored[name][env_ids] = offsets[name]
        env._rollout_object_offsets = stored


def _sample_apart_offsets(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_ranges: dict[str, dict[str, tuple[float, float]]],
    min_distance: float,
    max_retries: int,
    episode_ids: list[int | None] | None = None,
) -> dict[str, torch.Tensor]:
    """Object name -> ``(len(env_ids), 6)`` pose offsets (x, y, z, roll, pitch, yaw), see ``reset_objects_apart``.

    ``episode_ids`` (one per env id, rollout only): draw each row from the seed and that counted episode id instead
    of the global torch RNG.
    """
    names = list(pose_ranges)
    device = env.device
    num = len(env_ids)
    ranges = {
        name: torch.tensor([pose_ranges[name].get(key, (0.0, 0.0)) for key in _POSE_KEYS], device=device)
        for name in names
    }
    defaults = {name: env.scene[name].data.default_root_state[env_ids].clone() for name in names}
    if episode_ids is None:
        episode_ids = [None] * num

    def sample(row_episode_ids, attempt: int = 0) -> dict[str, torch.Tensor]:
        result = {}
        for name in names:
            rows = []
            for episode_id in row_episode_ids:
                if episode_id is None:
                    rows.append(
                        math_utils.sample_uniform(ranges[name][:, 0], ranges[name][:, 1], (1, 6), device=device)[0]
                    )
                else:
                    rows.append(
                        _episode_torch_sample(
                            env, f"object:{name}:attempt:{attempt}", episode_id, ranges[name][:, 0], ranges[name][:, 1]
                        )
                    )
            result[name] = torch.stack(rows)
        return result

    def too_close(offsets: dict[str, torch.Tensor], idx: torch.Tensor) -> torch.Tensor:
        xy = torch.stack([defaults[name][idx, :2] + offsets[name][:, :2] for name in names], dim=1)
        dist = torch.cdist(xy, xy)
        dist = dist + torch.eye(len(names), device=device) * min_distance
        return (dist < min_distance).flatten(1).any(dim=1)

    offsets = sample(episode_ids)
    redo = torch.nonzero(too_close(offsets, torch.arange(num, device=device))).flatten()
    for attempt in range(1, max_retries + 1):
        if len(redo) == 0:
            break
        resampled = sample([episode_ids[index] for index in redo.tolist()], attempt)
        for name in names:
            offsets[name][redo] = resampled[name]
        redo = redo[too_close(resampled, redo)]
    return offsets


def _write_object_offsets(env: ManagerBasedEnv, env_ids: torch.Tensor, offsets: dict[str, torch.Tensor]) -> None:
    for name, offset in offsets.items():
        asset = env.scene[name]
        root = asset.data.default_root_state[env_ids].clone()
        positions = root[:, 0:3] + env.scene.env_origins[env_ids] + offset[:, 0:3]
        rotations = math_utils.quat_from_euler_xyz(offset[:, 3], offset[:, 4], offset[:, 5])
        orientations = math_utils.quat_mul(root[:, 3:7], rotations)
        asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=env_ids)


class reset_objects_apart_layouts(ManagerTermBase):
    """``reset_objects_apart`` that keeps each env's sample for ``repeats`` consecutive resets of that env.

    For paired demonstrations (see ``randomize_light_layouts``). Each env counts its own resets.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._offsets = {
            name: torch.zeros(env.num_envs, 6, device=env.device) for name in cfg.params["pose_ranges"]
        }

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        pose_ranges: dict[str, dict[str, tuple[float, float]]],
        min_distance: float,
        max_retries: int,
        repeats: int,
    ):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        fresh = env_ids[self._count[env_ids] % repeats == 0]
        if len(fresh) > 0:
            sampled = _sample_apart_offsets(env, fresh, pose_ranges, min_distance, max_retries)
            for name in self._offsets:
                self._offsets[name][fresh] = sampled[name]
        self._count[env_ids] += 1
        _write_object_offsets(env, env_ids, {name: self._offsets[name][env_ids] for name in self._offsets})


def randomize_objects_apart(
    pose_ranges: dict[str, dict[str, tuple[float, float]]],
    min_distance: float,
    max_retries: int = 5,
    repeats: int = 1,
) -> EventTerm:
    """Reset event: uniform random poses for several objects, resampled when two spawn too close.

    Args:
        pose_ranges: Object name -> pose range (keys ``x``, ``y``, ``z``, ``roll``, ``pitch``, ``yaw``), as offsets
            from the object's ``init_state``.
        min_distance: Smallest allowed xy distance (m) between any two of these objects' root positions.
        max_retries: How many times an env with objects too close is resampled.
        repeats: Keep each env's sample for this many consecutive resets of that env (paired demonstrations).
    """
    params = {"pose_ranges": pose_ranges, "min_distance": min_distance, "max_retries": max_retries}
    if repeats == 1:
        return EventTerm(func=reset_objects_apart, mode="reset", params=params)
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    return EventTerm(func=reset_objects_apart_layouts, mode="reset", params={**params, "repeats": repeats})
