"""State machine for the Franka Toy Blocks Color Matching task (the group proposal).

The motion of ``toy_blocks_color_sorting`` with this task's geometry: the fingers close along world y, and every shape
has its own place along the 20 cm side of the box (bridge at the far end, cylinder in the middle, triangle at the near
end). The place depends on the shape only, so a box can take all three blocks without stacking them, although no
demonstration puts two blocks into one box. Constants can be overridden with ``--sm_const NAME=VALUE``.
"""

from __future__ import annotations

import math

from simulator.tasks.toy_blocks_color_matching.toy_blocks_color_matching_env_cfg import (
    BIN_INSIDE_X,
    BIN_INSIDE_Y,
    BIN_INSIDE_Z,
)

from .toy_blocks_color_sorting import ToyBlocksColorSortingStateMachine

# The hand's yaw on top of the block's yaw. The blocks' narrow side is their local y axis, as in the sorting task; pi
# instead of 0 keeps panda_joint7 near -0.8 rad, 0 would take it close to its limit.
_GRASP_YAW_OFFSET = math.pi
_RELEASE_Z_OFFSET = 0.16
_DROP_Y_PER_OBJECT: dict[str, float] = {"bridge": 0.050, "cylinder": 0.003, "triangle": -0.048}
# hover, approach, grasp, lift, move_above_bin, lower, release
_PHASE_DURATIONS = (190, 60, 30, 100, 200, 100, 30)


class ToyBlocksColorMatchingStateMachine(ToyBlocksColorSortingStateMachine):
    """Scripted Franka policy that puts the bridge, the cylinder and the triangle into the boxes of their colors."""

    MAX_STEPS: int = 3 * (sum(_PHASE_DURATIONS) + 100) + 100
    BIN_INSIDE = (BIN_INSIDE_X, BIN_INSIDE_Y, BIN_INSIDE_Z)

    def phase_durations(self) -> tuple[int, ...]:
        return tuple(_PHASE_DURATIONS)

    def grasp_yaw_offset(self, name: str) -> float:
        return _GRASP_YAW_OFFSET

    def drop_xy_offset(self, name: str) -> tuple[float, float]:
        return (0.0, _DROP_Y_PER_OBJECT[name])

    def release_z_offset(self) -> float:
        return _RELEASE_Z_OFFSET
