"""Toy Blocks Color Matching (advanced level, the group proposal): put each block into the box of the same color.

Self-made scene and assets (``scripts/assets/make_color_matching_assets.py``): a plain table, a ground plane and one
rect light; a bridge, a cylinder and a triangle of the Toy Blocks sizes; three 20 x 14 x 8 cm boxes side by side in
front of the robot, 3 cm apart, with the blocks behind them. Colors: ``matching.py``. The task text is the same in
every episode and names no color.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg, RigidBodyPropertiesCfg
from isaaclab.utils import configclass

from leisaac.utils.domain_randomization import domain_randomization
from simulator import ASSETS_ROOT
from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)
from simulator.tasks.toy_blocks_color_sorting.sorting import BIN_NAMES, BLOCK_NAMES, all_blocks_sorted
from simulator.utils.domain_randomization import randomize_light_conditions, randomize_objects_apart

from .matching import TRAIN_COLOR_SETS, assign_matching_colors_event

ASSETS = ASSETS_ROOT / "objects" / "color_matching"
ROBOT_POS = (3.3, 0.35, 0.28)  # the robot faces +y
TABLE_TOP_Z = 0.364

# Block centers, a few mm above the table. The blocks' long sides lie along world x and their narrow sides along y
# (the fingers close along y). 13 cm apart, so that the +-5 cm ranges do not overlap. 61 cm in front of the robot
# base: nearer than y = 0.90 the hand comes down on the rim of the boxes (diagnose cm2, 3 of 16 episodes).
BLOCK_START_POS: dict[str, tuple[float, float, float]] = {
    "bridge": (3.43, 0.96, TABLE_TOP_Z + 0.024 + 0.003),
    "cylinder": (3.30, 0.96, TABLE_TOP_Z + 0.018 + 0.003),
    "triangle": (3.17, 0.96, TABLE_TOP_Z + 0.0217 + 0.003),
}
# Box floor centers: a row along x, 14 cm wide boxes with 3 cm gaps, 35 cm in front of the robot base.
BIN_POS: dict[str, tuple[float, float, float]] = {
    "bin_1": (3.47, 0.70, TABLE_TOP_Z + 0.001),
    "bin_2": (3.30, 0.70, TABLE_TOP_Z + 0.001),
    "bin_3": (3.13, 0.70, TABLE_TOP_Z + 0.001),
}
# Where a block's center counts as inside, in the box frame: the inside of the box (13 x 19 cm: 14 x 20 cm outside,
# 0.5 cm walls) shrunk by 1 cm on every side; z from the box bottom to the rim.
BIN_INSIDE_X = (-0.055, 0.055)
BIN_INSIDE_Y = (-0.085, 0.085)
BIN_INSIDE_Z = (0.0, 0.08)


def _block_cfg(name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/{name}",
        spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS / f"{name}.usda"), mass_props=MassPropertiesCfg(mass=0.1)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=BLOCK_START_POS[name], rot=(1.0, 0.0, 0.0, 0.0)),
    )


def _bin_cfg(name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/{name}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(ASSETS / "bin.usda"),
            mass_props=MassPropertiesCfg(mass=0.5),
            rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=BIN_POS[name], rot=(1.0, 0.0, 0.0, 0.0)),
    )


@configclass
class ToyBlocksColorMatchingSceneCfg(SingleArmFrankaTaskSceneCfg):
    """Table, ground, light, robot, three blocks and three boxes."""

    scene: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene", spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS / "tabletop_scene.usda"))
    )
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    bridge: RigidObjectCfg = _block_cfg("bridge")
    cylinder: RigidObjectCfg = _block_cfg("cylinder")
    triangle: RigidObjectCfg = _block_cfg("triangle")

    bin_1: RigidObjectCfg = _bin_cfg("bin_1")
    bin_2: RigidObjectCfg = _bin_cfg("bin_2")
    bin_3: RigidObjectCfg = _bin_cfg("bin_3")


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = DoneTerm(
        func=all_blocks_sorted, params={"x_range": BIN_INSIDE_X, "y_range": BIN_INSIDE_Y, "z_range": BIN_INSIDE_Z}
    )


@configclass
class ToyBlocksColorMatchingEnvCfg(SingleArmFrankaTaskEnvCfg):
    """Configuration for the toy blocks color matching task environment."""

    scene: ToyBlocksColorMatchingSceneCfg = ToyBlocksColorMatchingSceneCfg(env_spacing=15.0)
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "pick up each block and place it into the box of the same color."
    tracked_object_names: list[str] = list(BLOCK_NAMES)
    fixed_object_names: list[str] = list(BIN_NAMES)
    recorded_light_names: list[str] = ["rect_light"]
    # Listed so that the recorder writes each object's color of the episode as object_color.<name>.
    object_references: dict[str, dict[str, str]] = {name: {"name": name} for name in BLOCK_NAMES + BIN_NAMES}
    reference_weights: dict[str, float] = {"name": 1.0}
    color_sets: list[tuple[str, str, str]] = list(TRAIN_COLOR_SETS)
    color_mode: str = "distinct"  # matching.MODES; two_same and one_same are for evaluation only
    block_xy_range: float = 0.05

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 60

        self.viewer.eye = (0.8, 0.87, 0.67)
        self.viewer.lookat = (0.4, -1.3, -0.2)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = ROBOT_POS
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)

        self.scene.front.offset.pos = (3.3, 2.30, 1.25)
        self.scene.front.offset.rot = look_at_quat(self.scene.front.offset.pos, (3.3, 0.80, 0.47))
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 80

        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4.0,
            "panda_joint3": 0.0,
            "panda_joint4": -3.0 * math.pi / 4.0,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2.0,
            "panda_joint7": math.pi / 4.0,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }

        r = self.block_xy_range
        domain_randomization(
            self,
            random_options=[
                randomize_objects_apart(
                    pose_ranges={name: {"x": (-r, r), "y": (-r, r), "z": (0.0, 0.0)} for name in BLOCK_NAMES},
                    min_distance=0.085,
                    max_retries=20,
                ),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=(4500.0, 5500.0),
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=(5300.0, 5900.0),
                ),
                assign_matching_colors_event(self.color_sets, self.color_mode),
            ],
        )


def look_at_quat(eye, target) -> tuple[float, float, float, float]:
    """(w, x, y, z) of a camera at ``eye`` looking at ``target`` with world z up, OpenGL convention (looks along -z),
    for a view direction along world -y (the camera faces the robot)."""
    dy, dz = target[1] - eye[1], target[2] - eye[2]
    if dy >= 0 or abs(target[0] - eye[0]) > 1e-9:
        raise ValueError("look_at_quat only supports cameras that look along world -y")
    pitch = math.atan2(-dz, -dy)  # downward angle
    # yaw 180 deg about z, after tilting the OpenGL camera from looking down (-z) up to the horizon by 90 - pitch
    a = (math.pi / 2 - pitch) / 2
    return (0.0, 0.0, math.sin(a), math.cos(a))
