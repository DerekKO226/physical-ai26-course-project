"""Color assignment, success check and task text of the Toy Blocks Color Sorting task.

At every reset each env draws three distinct colors from ``PALETTE`` (optionally only from an allowed list of
color sets, to hold some sets out for evaluation). The three blocks get the three colors in random order, and
the three bins, which stay at fixed positions, get the same three colors in an independent random order. A block
belongs in the bin of its own color.

The assignment of the current episode is kept on the env:

- ``env.sorting_block_colors[env_id]``: ``{block: color name}``;
- ``env.sorting_bin_colors[env_id]``: ``{bin: color name}``;
- ``env.sorting_target_bin``: ``(num_envs, num_blocks)`` long tensor, the index (in ``BIN_NAMES`` order) of the
  bin each block (in ``BLOCK_NAMES`` order) belongs in.

Paired demonstrations (``layout_repeats`` = 3): each env keeps its layout (block positions, light) for three
consecutive episodes, and over those three the bins are assigned as a Latin square, so that every block goes to
every bin once. The layout then tells nothing about the bin; only the colors do.

Counterfactual evaluation (env cfg ``rollout_scene_repeats`` = 3, rollout only): three consecutive counted
episodes share the scene (block positions, light, block colors) and differ only in the bins, whose colors are
rotated by one bin per episode, so that every block's answer is each bin once and nothing but the bin colors
changes.

Same-color evaluation (env cfg ``same_color_blocks`` = 2, rollout only): two of the three blocks share one color, the
third has another, and the three bins keep three distinct colors (the unused one is a distractor), so two blocks
belong in the same bin and the assignment is no longer one block per bin.
"""

from __future__ import annotations

import itertools
import random
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

BLOCK_NAMES = ("bridge", "cylinder", "triangle")
BIN_NAMES = ("bin_1", "bin_2", "bin_3")

# Linear RGB of the UsdPreviewSurface diffuse color. Six hues spread around the color wheel, saturated, so that
# they stay apart under the 3000-6500 K lighting.
PALETTE: dict[str, tuple[float, float, float]] = {
    "red": (0.75, 0.04, 0.04),
    "yellow": (0.85, 0.65, 0.02),
    "green": (0.05, 0.50, 0.06),
    "cyan": (0.02, 0.55, 0.60),
    "blue": (0.04, 0.12, 0.80),
    "purple": (0.42, 0.06, 0.62),
}

# Colors no demonstration has, for the new-color evaluation only (the group proposal's out-of-distribution colors without
# cyan, which is a training color here). Fixed on 12-16 before any rollout with them. Kept out of PALETTE, whose
# combinations define the color sets of the demonstrations.
NOVEL_PALETTE: dict[str, tuple[float, float, float]] = {
    "orange": (0.85, 0.25, 0.02),
    "pink": (0.85, 0.22, 0.42),
    "brown": (0.20, 0.07, 0.02),
    "white": (0.80, 0.80, 0.80),
}
RGB: dict[str, tuple[float, float, float]] = {**PALETTE, **NOVEL_PALETTE}
NOVEL_COLOR_SETS: tuple[tuple[str, str, str], ...] = tuple(itertools.combinations(NOVEL_PALETTE, 3))

ALL_COLOR_SETS: tuple[tuple[str, str, str], ...] = tuple(itertools.combinations(PALETTE, 3))
# Color sets held out of the demonstrations, for the evaluation of unseen color combinations. Every color is in two
# of them and no pair of colors is in two, so every color is in 8 of the 16 training sets and every pair of colors in
# 3 or 4: the held-out sets are new combinations of colors and color pairs the training data has.
HELDOUT_COLOR_SETS: tuple[tuple[str, str, str], ...] = (
    ("red", "yellow", "cyan"),
    ("red", "blue", "purple"),
    ("yellow", "green", "purple"),
    ("green", "cyan", "blue"),
)
TRAIN_COLOR_SETS: tuple[tuple[str, str, str], ...] = tuple(
    s for s in ALL_COLOR_SETS if frozenset(s) not in {frozenset(h) for h in HELDOUT_COLOR_SETS}
)


def _set_diffuse(stage, root_path: str, rgb: tuple[float, float, float]) -> None:
    from pxr import Gf

    from simulator.utils.scene_factors import diffuse_shaders

    shaders = diffuse_shaders(stage, root_path)
    if not shaders:
        raise RuntimeError(f"No material with a diffuse color under {root_path}")
    for shader in shaders:
        shader.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(*rgb))


class assign_sorting_colors(ManagerTermBase):
    """Reset event: recolor the blocks and the bins (see the module docstring).

    Samples come from a private RNG seeded with ``env.cfg.seed``, as in ``randomize_light``, so the color sequence
    is reproducible for a given seed and independent of the other random draws. In rollout (counted episode ids from
    ``scripts/rollout.py``) each episode's colors are drawn from the seed and its episode id instead, and an auto-reset
    of an env that finished early keeps its colors, so every model sees the same colors in the same episode.

    With ``layout_repeats`` = n > 1 (paired demonstrations; n <= number of bins), each env's resets come in groups
    of n: the first draws a random bin order of the blocks and an order of n distinct cyclic shifts; reset r of the
    group sends block b to bin ``(base[b] + shift[r]) % num_bins``. So within a group no block goes to the same bin
    twice (with n = 3, each block goes to each bin once). The color set and which block gets which of its colors are
    drawn anew at every reset; the bins get the colors that the assignment asks for.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = random.Random(f"{seed}:sorting_colors")
        color_sets = cfg.params.get("color_sets") or ALL_COLOR_SETS
        unknown = sorted({c for s in color_sets for c in s} - set(RGB))
        if unknown or any(len(set(s)) != len(BLOCK_NAMES) for s in color_sets):
            raise ValueError(f"color_sets must hold {len(BLOCK_NAMES)} distinct colors of {list(RGB)}; got {color_sets}")
        self._color_sets = [tuple(s) for s in color_sets]
        self._repeats = int(cfg.params.get("layout_repeats") or 1)
        if not 1 <= self._repeats <= len(BIN_NAMES):
            raise ValueError(f"layout_repeats must be in 1..{len(BIN_NAMES)}; got {self._repeats}")
        self._same_color = int(cfg.params.get("same_color_blocks") or 1)
        if self._same_color not in (1, 2) or (self._same_color == 2 and self._repeats != 1):
            raise ValueError("same_color_blocks must be 1 or 2, and 2 needs layout_repeats = 1")
        self._count = [0] * env.num_envs
        self._base = [list(range(len(BLOCK_NAMES))) for _ in range(env.num_envs)]
        self._shifts = [list(range(len(BIN_NAMES))) for _ in range(env.num_envs)]
        default_blocks = dict(zip(BLOCK_NAMES, self._color_sets[0]))
        env.sorting_block_colors = [dict(default_blocks) for _ in range(env.num_envs)]
        env.sorting_bin_colors = [dict(zip(BIN_NAMES, self._color_sets[0])) for _ in range(env.num_envs)]
        env.sorting_target_bin = torch.arange(len(BLOCK_NAMES), device=env.device).repeat(env.num_envs, 1)

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, color_sets=None, layout_repeats=None,
                 same_color_blocks=None):
        import omni.usd

        from simulator.utils.domain_randomization import (
            _episode_rng,
            _is_explicit_rollout_reset,
            _rollout_episode_id,
            _rollout_scene_variant,
        )
        from simulator.utils.scene_factors import object_prim_path

        stage = omni.usd.get_context().get_stage()
        ids = range(env.num_envs) if env_ids is None else sorted(env_ids.tolist())
        stored = getattr(env, "_rollout_sorting_colors", {})
        for env_id in ids:
            episode_id = _rollout_episode_id(env, env_id)
            if episode_id is not None and not _is_explicit_rollout_reset(env):
                if env_id not in stored:
                    continue
                block_colors, bin_colors = stored[env_id]
            elif episode_id is not None:
                block_colors, bin_colors = self.draw(
                    env_id, _episode_rng(env, "sorting_colors", episode_id), episode_id
                )
                bin_colors = rotate_bins(bin_colors, _rollout_scene_variant(env, env_id))
                stored[env_id] = (block_colors, bin_colors)
            else:
                block_colors, bin_colors = self.draw(env_id)
            env.sorting_block_colors[env_id] = block_colors
            env.sorting_bin_colors[env_id] = bin_colors
            bin_order = [bin_colors[b] for b in BIN_NAMES]
            for b, block in enumerate(BLOCK_NAMES):
                env.sorting_target_bin[env_id, b] = bin_order.index(block_colors[block])
            for name, color in {**block_colors, **bin_colors}.items():
                _set_diffuse(stage, object_prim_path(env.scene, name, env_id), RGB[color])
        if stored:
            env._rollout_sorting_colors = stored

    def draw(
        self, env_id: int, rng: random.Random | None = None, episode_id: int | None = None
    ) -> tuple[dict[str, str], dict[str, str]]:
        """The next ``({block: color}, {bin: color})`` of env ``env_id`` (see the class docstring).

        ``rng``: draw from it instead of the private RNG (rollout, one RNG per counted episode).
        ``episode_id``: the counted episode, for subclasses with a fixed schedule; not used here.
        """
        rng = self._rng if rng is None else rng
        colors = list(rng.choice(self._color_sets))
        rng.shuffle(colors)
        block_colors = dict(zip(BLOCK_NAMES, colors))
        if self._repeats == 1:
            bin_order = list(colors)
            rng.shuffle(bin_order)
            if self._same_color == 2:
                # colors is already in random order: colors[0] for the pair, colors[1] for the odd block, colors[2] unused
                odd = rng.randrange(len(BLOCK_NAMES))
                block_colors = {b: colors[1] if k == odd else colors[0] for k, b in enumerate(BLOCK_NAMES)}
            return block_colors, dict(zip(BIN_NAMES, bin_order))
        r = self._count[env_id] % self._repeats
        self._count[env_id] += 1
        if r == 0:
            rng.shuffle(self._base[env_id])
            rng.shuffle(self._shifts[env_id])
        shift = self._shifts[env_id][r]
        bin_order = [None] * len(BIN_NAMES)
        for b, block in enumerate(BLOCK_NAMES):
            bin_order[(self._base[env_id][b] + shift) % len(BIN_NAMES)] = block_colors[block]
        return block_colors, dict(zip(BIN_NAMES, bin_order))


def rotate_bins(bin_colors: dict[str, str], shift: int) -> dict[str, str]:
    """Move every bin color ``shift`` bins on (``BIN_NAMES`` order, cyclic): a block's answer goes from bin k to k + shift."""
    order = [bin_colors[b] for b in BIN_NAMES]
    n = len(BIN_NAMES)
    return {b: order[(k - shift) % n] for k, b in enumerate(BIN_NAMES)}


def assign_sorting_colors_event(
    color_sets: list[tuple[str, str, str]] | None = None, layout_repeats: int = 1, same_color_blocks: int = 1
) -> EventTerm:
    """Reset event term for ``assign_sorting_colors``; ``color_sets`` limits the draws (None: all 20 sets);
    ``layout_repeats`` > 1 assigns the bins of consecutive resets as a Latin square (paired demonstrations);
    ``same_color_blocks`` = 2 gives two of the blocks the same color (evaluation)."""
    return EventTerm(
        func=assign_sorting_colors,
        mode="reset",
        params={
            "color_sets": color_sets, "layout_repeats": layout_repeats, "same_color_blocks": same_color_blocks,
        },
    )


def _inside_bin(env, block: str, bin_index: torch.Tensor, x_range, y_range, z_range) -> torch.Tensor:
    """``(num_envs,)`` bool: ``block`` lies within the ranges of bin ``bin_index[e]`` (``BIN_NAMES`` index), bin frame.

    The bin root is the center of the bin's floor bottom, so the ranges are the bin's inside.
    """
    rows = torch.arange(env.num_envs, device=env.device)
    bin_pos = torch.stack([env.scene[n].data.root_pos_w for n in BIN_NAMES], dim=1)[rows, bin_index]
    bin_quat = torch.stack([env.scene[n].data.root_quat_w for n in BIN_NAMES], dim=1)[rows, bin_index]
    offset = quat_apply_inverse(bin_quat, env.scene[block].data.root_pos_w - bin_pos)
    ok = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for axis, (low, high) in enumerate((x_range, y_range, z_range)):
        ok &= (offset[:, axis] > low) & (offset[:, axis] < high)
    return ok


def blocks_in_bins(env, x_range, y_range, z_range) -> torch.Tensor:
    """``(num_envs, num_blocks)`` bool: each block lies inside the bin of its own color."""
    target = getattr(env, "sorting_target_bin", None)
    if target is None:
        target = torch.arange(len(BLOCK_NAMES), device=env.device).repeat(env.num_envs, 1)
    return torch.stack(
        [_inside_bin(env, block, target[:, b], x_range, y_range, z_range) for b, block in enumerate(BLOCK_NAMES)], dim=1
    )


def block_bins(env, x_range, y_range, z_range) -> torch.Tensor:
    """``(num_envs, num_blocks)`` long: the ``BIN_NAMES`` index of the bin each block lies in, -1 for none.

    Any bin counts, so a block in a bin of another color shows up here (``blocks_in_bins`` only checks its own).
    """
    placed = torch.full((env.num_envs, len(BLOCK_NAMES)), -1, dtype=torch.long, device=env.device)
    for k in range(len(BIN_NAMES)):
        index = torch.full((env.num_envs,), k, dtype=torch.long, device=env.device)
        for b, block in enumerate(BLOCK_NAMES):
            placed[:, b] = torch.where(_inside_bin(env, block, index, x_range, y_range, z_range), k, placed[:, b])
    return placed


def all_blocks_sorted(env, x_range, y_range, z_range) -> torch.Tensor:
    """Success: every block is inside the bin of its own color."""
    return blocks_in_bins(env, x_range, y_range, z_range).all(dim=1)


def sorting_task_text(env, env_id: int) -> str:
    colors = env.sorting_block_colors[env_id]
    parts = [f"the {colors[block]} {block} into the {colors[block]} bin" for block in BLOCK_NAMES]
    return f"put {parts[0]}, {parts[1]} and {parts[2]}."
