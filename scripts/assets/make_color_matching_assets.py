"""Build the USD assets of the Toy Blocks Color Matching task (the group proposal) from scratch.

Reuses the geometry helpers of ``make_color_sorting_assets.py`` with the proposal's sizes:

- ``bridge.usda``: 6.4 cm span (x) x 4.8 cm deep (y) x 4.8 cm high, arch radius 1.6 cm, opening down;
- ``cylinder.usda``: 3.6 cm diameter, 7.2 cm long, lying along x;
- ``triangle.usda``: equilateral prism, 5.0 cm sides, 3.5 cm thick (along y), standing on a rectangular face;
- ``bin.usda``: open box, 14 cm (x) x 20 cm (y) outside, 8 cm high, 0.5 cm walls and floor;
- ``tabletop_scene.usda``: ground, table (top at z = 0.364 m), a pedestal under the robot, and one rect light whose
  intensity and color temperature the task randomizes. Origin = env origin.

Run from the repository root (needs only ``usd-core``, no simulator):

    uv run --no-project --with usd-core python scripts/assets/make_color_matching_assets.py
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, Vt

_spec = importlib.util.spec_from_file_location("sorting_assets", Path(__file__).with_name("make_color_sorting_assets.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

OUT_DIR = base.OUT_DIR.parent / "color_matching"
BIN_X, BIN_Y, BIN_HEIGHT, BIN_WALL = 0.14, 0.20, 0.08, 0.005
TABLE_TOP_Z = 0.364


def add_box(stage, path, center, size, material) -> None:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)]))
    xform = UsdGeom.Xformable(cube)
    xform.AddTranslateOp().Set(Gf.Vec3d(*center))
    xform.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    base.bind(cube.GetPrim(), material)


def make_bin() -> None:
    stage, root = base.new_stage(OUT_DIR / "bin.usda", "bin")
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root)
    material = base.add_material(stage, root)
    x, y, h, t = BIN_X, BIN_Y, BIN_HEIGHT, BIN_WALL
    parts = {
        "floor": ((0.0, 0.0, t / 2), (x, y, t)),
        "wall_px": ((x / 2 - t / 2, 0.0, h / 2), (t, y, h)),
        "wall_nx": ((-x / 2 + t / 2, 0.0, h / 2), (t, y, h)),
        "wall_py": ((0.0, y / 2 - t / 2, h / 2), (x - 2 * t, t, h)),
        "wall_ny": ((0.0, -y / 2 + t / 2, h / 2), (x - 2 * t, t, h)),
    }
    for name, (center, size) in parts.items():
        add_box(stage, root.GetPath().AppendChild(name), center, size, material)
    stage.GetRootLayer().Save()


def colored_material(stage, root, name: str, rgb):
    scope = UsdGeom.Scope.Define(stage, root.GetPath().AppendChild(name)).GetPrim()
    material = base.add_material(stage, scope)
    material.GetPrim().GetChild("Shader").GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(*rgb))
    material.GetPrim().GetChild("Shader").GetAttribute("inputs:roughness").Set(0.8)
    return material


def make_scene() -> None:
    stage, root = base.new_stage(OUT_DIR / "tabletop_scene.usda", "scene")
    # Grays: the table and the ground have no hue that a block or box color could be confused with.
    table = colored_material(stage, root, "TableLook", (0.32, 0.32, 0.32))
    ground = colored_material(stage, root, "GroundLook", (0.12, 0.12, 0.12))
    path = root.GetPath()
    add_box(stage, path.AppendChild("Ground"), (3.3, 1.0, -0.05), (12.0, 12.0, 0.1), ground)
    # Table: 1.2 m x 0.8 m top, 4 cm thick, starting 15 cm in front of the robot base.
    add_box(stage, path.AppendChild("TableTop"), (3.3, 0.90, TABLE_TOP_Z - 0.02), (1.2, 0.80, 0.04), table)
    for i, (dx, dy) in enumerate(((-0.55, -0.35), (0.55, -0.35), (-0.55, 0.35), (0.55, 0.35))):
        add_box(stage, path.AppendChild(f"TableLeg{i}"), (3.3 + dx, 0.90 + dy, (TABLE_TOP_Z - 0.04) / 2),
                (0.05, 0.05, TABLE_TOP_Z - 0.04), table)
    add_box(stage, path.AppendChild("RobotPedestal"), (3.3, 0.30, 0.1375), (0.30, 0.30, 0.275), ground)
    light = UsdLux.RectLight.Define(stage, path.AppendChild("RectLight"))
    light.CreateWidthAttr(3.0)
    light.CreateHeightAttr(2.5)
    light.CreateIntensityAttr(5000.0)
    light.CreateColorAttr(Gf.Vec3f(0.75, 0.75, 0.75))
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(5600.0)
    xform = UsdGeom.Xformable(light)  # translate, orient, scale: the ops Isaac Lab requires of a scene entity
    xform.AddTranslateOp().Set(Gf.Vec3d(3.3, 1.2, 2.8))  # a rect light shines along its -z
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1.0))
    xform.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0))
    stage.GetRootLayer().Save()


def main() -> None:
    base.OUT_DIR = OUT_DIR
    base.BRIDGE_SPAN, base.BRIDGE_DEPTH, base.BRIDGE_HEIGHT, base.BRIDGE_ARCH_RADIUS = 0.064, 0.048, 0.048, 0.016
    base.CYLINDER_RADIUS, base.CYLINDER_LENGTH = 0.018, 0.072
    base.TRIANGLE_SIDE, base.TRIANGLE_THICKNESS = 0.050, 0.035
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("*.usda"):
        old.unlink()
    base.make_block("bridge", base.bridge_faces())
    base.make_block("cylinder", base.cylinder_faces())
    base.make_block("triangle", base.triangle_faces())
    make_bin()
    make_scene()
    for path in sorted(OUT_DIR.glob("*.usda")):
        stage = Usd.Stage.Open(str(path))
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(stage.GetDefaultPrim())
        size = box.ComputeAlignedRange().GetSize()
        print(f"{path.name}: bbox {size[0] * 100:.1f} x {size[1] * 100:.1f} x {size[2] * 100:.1f} cm")


if __name__ == "__main__":
    main()
