"""Color schedule of the Toy Blocks Color Matching task (the group proposal, docs/Group4_advanced_proposal.pdf).

Same roles as in ``toy_blocks_color_sorting.sorting`` (three blocks, three bins of three distinct colors, a block
belongs in the bin of its own color; env attributes ``sorting_*``), but the colors follow the proposal: 5 training
colors, 5 disjoint new colors, and balanced instead of random draws.

``color_case(mode, color_sets, seed, index)`` gives the colors of episode ``index``:

- ``distinct``: three blocks of three colors. The schedule runs through all (color set, color-to-shape assignment)
  cases before repeating one (5 colors: 10 sets x 6 assignments = 60 cases), and every block of ``len(color_sets)``
  consecutive episodes has each color set once, so any prefix is balanced over the sets.
- ``two_same``: two blocks share a color, the third has another; balanced over the ordered color pairs.
- ``one_same``: all three blocks have one color; balanced over the colors.

In every mode the bins have three distinct colors; colors no block has are distractors. The bins of a ``distinct``
case are random the first time, and shifted by one bin at every repetition of the case, so that over three
repetitions each block of the case goes to each bin once.

Recording numbers the episodes over all envs in reset order; rollout uses the counted episode id.
"""

from __future__ import annotations

import itertools
import random

from simulator.tasks.toy_blocks_color_sorting.sorting import (
    BIN_NAMES,
    BLOCK_NAMES,
    NOVEL_PALETTE,
    PALETTE,
    assign_sorting_colors,
)

TRAIN_COLORS = ("red", "blue", "green", "yellow", "purple")
NOVEL_COLORS = ("orange", "cyan", "pink", "brown", "white")
RGB = {**PALETTE, **NOVEL_PALETTE}
TRAIN_COLOR_SETS: tuple[tuple[str, str, str], ...] = tuple(itertools.combinations(TRAIN_COLORS, 3))
NOVEL_COLOR_SETS: tuple[tuple[str, str, str], ...] = tuple(itertools.combinations(NOVEL_COLORS, 3))
MODES = ("distinct", "two_same", "one_same")


def _groups(mode: str, color_sets) -> list[list[tuple[str, str, str]]]:
    """Block colors (BLOCK_NAMES order) of every case, grouped by what the schedule balances first."""
    if mode == "distinct":
        return [list(itertools.permutations(s)) for s in color_sets]
    colors = sorted({c for s in color_sets for c in s})
    n = len(BLOCK_NAMES)
    if mode == "two_same":
        return [[tuple(odd if b == k else pair for b in range(n)) for k in range(n)]
                for pair, odd in itertools.permutations(colors, 2)]
    if mode == "one_same":
        return [[(c,) * n] for c in colors]
    raise ValueError(f"mode must be one of {MODES}; got {mode!r}")


def color_case(mode: str, color_sets, seed: int, index: int) -> tuple[dict[str, str], dict[str, str]]:
    """``({block: color}, {bin: color})`` of episode ``index`` (see the module docstring)."""
    groups = _groups(mode, color_sets)
    variants = len(groups[0])
    cycle, pos = divmod(index, len(groups) * variants)
    rnd, slot = divmod(pos, len(groups))
    rng = random.Random(f"{seed}:matching:{mode}:{cycle}:{rnd}")
    order = rng.sample(range(len(groups)), len(groups))
    g = order[slot]
    # which variant each group shows in round rnd: a random order per group, the same for every cycle
    v = random.Random(f"{seed}:matching:{mode}:variants:{g}").sample(range(variants), variants)[rnd]
    blocks = groups[g][v]
    case_rng = random.Random(f"{seed}:matching:{mode}:bins:{g}:{v}:{cycle if mode != 'distinct' else 0}")
    used = list(dict.fromkeys(blocks))
    rest = sorted({c for s in color_sets for c in s} - set(used))
    bins = used + case_rng.sample(rest, len(BIN_NAMES) - len(used))
    case_rng.shuffle(bins)
    shift = cycle % len(BIN_NAMES) if mode == "distinct" else 0
    bins = [bins[(k - shift) % len(BIN_NAMES)] for k in range(len(BIN_NAMES))]
    return dict(zip(BLOCK_NAMES, blocks)), dict(zip(BIN_NAMES, bins))


class assign_matching_colors(assign_sorting_colors):
    """Reset event: recolor the blocks and bins with ``color_case``; everything else as ``assign_sorting_colors``."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._mode = cfg.params.get("mode") or "distinct"
        self._seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._next = 0
        _groups(self._mode, self._color_sets)  # check the mode

    def __call__(self, env, env_ids, color_sets=None, mode=None):
        super().__call__(env, env_ids)

    def draw(self, env_id, rng=None, episode_id=None):
        if episode_id is None:
            episode_id = self._next
            self._next += 1
        return color_case(self._mode, self._color_sets, self._seed, episode_id)


def assign_matching_colors_event(color_sets, mode: str = "distinct"):
    from isaaclab.managers import EventTermCfg as EventTerm

    return EventTerm(func=assign_matching_colors, mode="reset", params={"color_sets": list(color_sets), "mode": mode})
