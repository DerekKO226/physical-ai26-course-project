"""Toy Blocks Color Sorting (advanced level): sort three blocks of random colors into the bins of the same colors.

The scene is the Toy Blocks Collection scene (living room, round table, Franka, front and wrist cameras) with
self-made assets (``scripts/assets/make_color_sorting_assets.py``): a bridge, a cylinder and a triangle at the
Toy Blocks start positions, and three bins in a row to the right of them (seen from the robot), at fixed
positions. At every reset the blocks and bins are recolored (``sorting.assign_sorting_colors``); the task is done
when every block lies inside the bin of its own color.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg, RigidBodyPropertiesCfg
from isaaclab.utils import configclass

from leisaac.utils.domain_randomization import domain_randomization
from leisaac.utils.general_assets import parse_usd_and_create_subassets
from simulator import ASSETS_ROOT
from simulator.assets.scenes.living_room import LIVING_ROOM_CFG, LIVING_ROOM_USD_PATH
from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)
from simulator.utils.domain_randomization import randomize_light_conditions, randomize_objects_apart

from .sorting import (
    BIN_NAMES,
    BLOCK_NAMES,
    TRAIN_COLOR_SETS,
    all_blocks_sorted,
    assign_sorting_colors_event,
    sorting_task_text,
)

SORTING_ASSETS = ASSETS_ROOT / "objects" / "color_sorting"
TABLE_USD = str(ASSETS_ROOT / "scenes" / "table_0000" / "table_0000.usd")
TABLE_WORLD_POS: tuple[float, float, float] = (3.3, 1.1, 0.183)
TABLE_TOP_Z = 0.364
# Yaw 90 degrees: every block's narrow side (the bridge's depth, the cylinder's diameter, the triangle's
# thickness) lies along world x.
YAW_90 = (0.70711, 0.0, 0.0, 0.70711)

# Block centers, at the Toy Blocks start positions, a few mm above the table so they settle on it.
BLOCK_START_POS: dict[str, tuple[float, float, float]] = {
    "bridge": (3.45, 0.82, TABLE_TOP_Z + 0.020 + 0.003),
    "cylinder": (3.33, 0.82, TABLE_TOP_Z + 0.018 + 0.003),
    "triangle": (3.39, 0.72, TABLE_TOP_Z + 0.0217 + 0.003),
}
# Bin floor centers: a row along y on the right of the blocks (lower x), 16 cm apart, bin_1 nearest the robot.
# The row stays inside the round table (center (3.3, 1.1), radius 0.616) and within reach of the arm.
BIN_POS: dict[str, tuple[float, float, float]] = {
    "bin_1": (3.02, 0.67, TABLE_TOP_Z + 0.001),
    "bin_2": (3.02, 0.83, TABLE_TOP_Z + 0.001),
    "bin_3": (3.02, 0.99, TABLE_TOP_Z + 0.001),
}
# Inside of a bin in its own frame (13 cm outside, 0.6 cm walls -> +-5.9 cm inside), shrunk by 0.5 cm; z from the
# floor bottom to the rim (6 cm).
BIN_INSIDE_X = (-0.054, 0.054)
BIN_INSIDE_Y = (-0.054, 0.054)
BIN_INSIDE_Z = (0.0, 0.06)


def _block_cfg(name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/{name}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(SORTING_ASSETS / f"{name}.usda"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=BLOCK_START_POS[name], rot=YAW_90),
    )


def _bin_cfg(name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/{name}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(SORTING_ASSETS / "bin.usda"),
            mass_props=MassPropertiesCfg(mass=0.5),
            rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=BIN_POS[name], rot=(1.0, 0.0, 0.0, 0.0)),
    )


@configclass
class ToyBlocksColorSortingSceneCfg(SingleArmFrankaTaskSceneCfg):
    """Scene configuration for the toy blocks color sorting task."""

    scene: AssetBaseCfg = LIVING_ROOM_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")
    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene/table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_WORLD_POS),
        spawn=sim_utils.UsdFileCfg(usd_path=TABLE_USD),
    )

    bridge: RigidObjectCfg = _block_cfg("bridge")
    cylinder: RigidObjectCfg = _block_cfg("cylinder")
    triangle: RigidObjectCfg = _block_cfg("triangle")

    bin_1: RigidObjectCfg = _bin_cfg("bin_1")
    bin_2: RigidObjectCfg = _bin_cfg("bin_2")
    bin_3: RigidObjectCfg = _bin_cfg("bin_3")


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    """Termination configuration for the toy blocks color sorting task."""

    success = DoneTerm(
        func=all_blocks_sorted,
        params={"x_range": BIN_INSIDE_X, "y_range": BIN_INSIDE_Y, "z_range": BIN_INSIDE_Z},
    )


@configclass
class ToyBlocksColorSortingEnvCfg(SingleArmFrankaTaskEnvCfg):
    """Configuration for the toy blocks color sorting task environment."""

    scene: ToyBlocksColorSortingSceneCfg = ToyBlocksColorSortingSceneCfg(env_spacing=15.0)
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "put each block into the bin of its own color."  # per-episode text: task_text()
    tracked_object_names: list[str] = list(BLOCK_NAMES)
    fixed_object_names: list[str] = list(BIN_NAMES)
    recorded_light_names: list[str] = ["rect_light"]
    # Listed so that the recorder writes each object's color of the episode as object_color.<name>. The task text
    # is not built from these phrases (task_text() names the colors of the episode).
    object_references: dict[str, dict[str, str]] = {
        "bridge": {"name": "bridge"},
        "cylinder": {"name": "cylinder"},
        "triangle": {"name": "triangle"},
        "bin_1": {"name": "first bin"},
        "bin_2": {"name": "second bin"},
        "bin_3": {"name": "third bin"},
    }
    reference_weights: dict[str, float] = {"name": 1.0}
    # Color sets the episodes draw from: the 16 training sets (sorting.HELDOUT_COLOR_SETS are kept for evaluation).
    color_sets: list[tuple[str, str, str]] = list(TRAIN_COLOR_SETS)
    # Start-position range of every block (m, offsets from BLOCK_START_POS).
    block_xy_range: float = 0.05
    # Episodes per layout (block positions, light) of each env; > 1 records paired demonstrations whose bins form a
    # Latin square (sorting.assign_sorting_colors), so that only the colors tell the bin.
    layout_repeats: int = 1
    # Rollout only: counted episodes per scene; 3 = counterfactual evaluation, the bin colors rotate over the three
    # episodes of a scene and nothing else changes (sorting.rotate_bins, domain_randomization._rollout_episode_id).
    rollout_scene_repeats: int = 1
    # Evaluation only: 2 = two of the three blocks share a color (sorting.assign_sorting_colors).
    same_color_blocks: int = 1

    def task_text(self, env, env_id: int = 0) -> str:
        if not hasattr(env, "sorting_block_colors"):
            return self.task_description
        return sorting_task_text(env, env_id)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 60

        self.viewer.eye = (0.8, 0.87, 0.67)
        self.viewer.lookat = (0.4, -1.3, -0.2)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = (3.3, 0.35, 0.28)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)

        self.scene.front.offset.pos = (3.3, 2.55, 1.1)
        self.scene.front.offset.rot = (0.0, 0.0, -0.58292, -0.81253)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 55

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

        parse_usd_and_create_subassets(LIVING_ROOM_USD_PATH, self)

        r = self.block_xy_range
        domain_randomization(
            self,
            random_options=[
                randomize_objects_apart(
                    pose_ranges={name: {"x": (-r, r), "y": (-r, r), "z": (0.0, 0.0)} for name in BLOCK_NAMES},
                    min_distance=0.08,
                    repeats=self.layout_repeats,
                ),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=(2500.0, 8000.0),
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=(3000.0, 6500.0),
                    repeats=self.layout_repeats,
                ),
                assign_sorting_colors_event(self.color_sets, self.layout_repeats, self.same_color_blocks),
            ],
        )


@configclass
class ToyBlocksColorSortingPairedEnvCfg(ToyBlocksColorSortingEnvCfg):
    """Paired demonstrations: each layout recorded three times, every block going once to every bin."""

    layout_repeats: int = 3
