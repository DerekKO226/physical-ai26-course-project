"""Build the USD assets of the Toy Blocks Color Sorting task (advanced level) from scratch.

The course rules forbid reusing the Entry Level USD files, so the three blocks and the bins are generated
here from plain geometry, with sizes similar to the Toy Blocks Collection blocks:

- ``bridge.usda``: an arch block, 5.0 cm span x 3.0 cm deep x 4.0 cm high, arch radius 1.3 cm, opening down.
- ``cylinder.usda``: a cylinder lying on its side, 3.6 cm diameter, 7.0 cm long (axis along local x).
- ``triangle.usda``: an equilateral triangular prism standing on a rectangular face, 5.0 cm sides,
  3.5 cm thick (the two triangular faces are vertical and parallel, along local y).
- ``bin.usda``: an open box, 13 cm x 13 cm outside, 6 cm high, 0.6 cm walls and floor.

Every block is a rigid body whose origin is the center of its bounding box; its collider is the convex hull of
its mesh. The bin origin is the center of its floor's bottom face; its collider is five boxes. Every asset has
one ``UsdPreviewSurface`` material whose ``inputs:diffuseColor`` the task recolors at every reset.

Run from the repository root (needs only ``usd-core``, no simulator):

    uv run --no-project --with usd-core python scripts/assets/make_color_sorting_assets.py
"""

from __future__ import annotations

import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

OUT_DIR = Path(__file__).resolve().parents[2] / "packages" / "simulator" / "assets" / "objects" / "color_sorting"
DEFAULT_COLOR = (0.6, 0.6, 0.6)

# Block sizes (m).
BRIDGE_SPAN, BRIDGE_DEPTH, BRIDGE_HEIGHT, BRIDGE_ARCH_RADIUS = 0.050, 0.030, 0.040, 0.013
CYLINDER_RADIUS, CYLINDER_LENGTH, CYLINDER_SEGMENTS = 0.018, 0.070, 32
TRIANGLE_SIDE, TRIANGLE_THICKNESS = 0.050, 0.035
ARCH_SEGMENTS = 16
# Bin sizes (m).
BIN_OUTER, BIN_HEIGHT, BIN_WALL = 0.13, 0.06, 0.006


def new_stage(path: Path, root_name: str) -> tuple[Usd.Stage, Usd.Prim]:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{root_name}").GetPrim()
    stage.SetDefaultPrim(root)
    return stage, root


def add_material(stage: Usd.Stage, root: Usd.Prim) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, root.GetPath().AppendPath("Looks/Material"))
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Shader"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*DEFAULT_COLOR))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def bind(prim: Usd.Prim, material: UsdShade.Material) -> None:
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def add_mesh(stage: Usd.Stage, path: Sdf.Path, faces: list[list[tuple[float, float, float]]]) -> Usd.Prim:
    """A mesh from a list of planar faces, each a list of vertices in counter-clockwise order seen from outside.

    Vertices are not shared between faces, so every face is shaded flat.
    """
    points, counts, indices = [], [], []
    for face in faces:
        counts.append(len(face))
        for vertex in face:
            indices.append(len(points))
            points.append(Gf.Vec3f(*vertex))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(indices))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo), Gf.Vec3f(*hi)]))
    return mesh.GetPrim()


def extrude(profile_faces: list[list[tuple[float, float]]], outline: list[tuple[float, float]], depth: float):
    """Extrude a profile in the x-z plane along y, centred on y = 0.

    ``profile_faces`` tile the profile with convex polygons (counter-clockwise in x-z), used for the two caps;
    ``outline`` is the profile boundary, counter-clockwise in x-z, used for the side faces.
    """
    y0, y1 = -depth / 2, depth / 2
    faces = []
    for poly in profile_faces:
        # Seen from -y (outside the front cap), x right and z up is counter-clockwise as given.
        faces.append([(x, y0, z) for x, z in poly])
        faces.append([(x, y1, z) for x, z in reversed(poly)])
    for (xa, za), (xb, zb) in zip(outline, outline[1:] + outline[:1]):
        faces.append([(xa, y0, za), (xa, y1, za), (xb, y1, zb), (xb, y0, zb)])
    return faces


def bridge_faces() -> list[list[tuple[float, float, float]]]:
    half, h, r = BRIDGE_SPAN / 2, BRIDGE_HEIGHT, BRIDGE_ARCH_RADIUS
    arc = [(r * math.cos(math.pi * i / ARCH_SEGMENTS), r * math.sin(math.pi * i / ARCH_SEGMENTS))
           for i in range(ARCH_SEGMENTS + 1)]  # from (r, 0) over the top to (-r, 0)
    # Caps: two pillars plus one quad per arc segment up to the top edge.
    caps = [[(-half, 0.0), (-r, 0.0), (-r, h), (-half, h)], [(r, 0.0), (half, 0.0), (half, h), (r, h)]]
    for (xa, za), (xb, zb) in zip(arc, arc[1:]):  # xa > xb
        caps.append([(xb, zb), (xa, za), (xa, h), (xb, h)])
    # Outline counter-clockwise in x-z: along the bottom left to right, the arch is a dent going up.
    outline = [(-half, 0.0)] + list(reversed(arc)) + [(half, 0.0), (half, h), (-half, h)]
    # reversed(arc) runs from (-r, 0) over the top to (r, 0): seen from -y that is clockwise around the
    # arch hole, i.e. counter-clockwise around the solid.
    faces = extrude(caps, outline, BRIDGE_DEPTH)
    return [[(x, y, z - h / 2) for x, y, z in f] for f in faces]


def cylinder_faces() -> list[list[tuple[float, float, float]]]:
    """Axis along x, centred on the origin."""
    n, r, half = CYLINDER_SEGMENTS, CYLINDER_RADIUS, CYLINDER_LENGTH / 2
    ring = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]  # (y, z)
    faces = [[(half, y, z) for y, z in ring], [(-half, y, z) for y, z in reversed(ring)]]
    for (ya, za), (yb, zb) in zip(ring, ring[1:] + ring[:1]):
        faces.append([(-half, ya, za), (-half, yb, zb), (half, yb, zb), (half, ya, za)])
    return faces


def triangle_faces() -> list[list[tuple[float, float, float]]]:
    s = TRIANGLE_SIDE
    h = s * math.sqrt(3) / 2
    tri = [(-s / 2, 0.0), (s / 2, 0.0), (0.0, h)]
    faces = extrude([tri], tri, TRIANGLE_THICKNESS)
    return [[(x, y, z - h / 2) for x, y, z in f] for f in faces]


def make_block(name: str, faces) -> None:
    stage, root = new_stage(OUT_DIR / f"{name}.usda", name)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root)  # the mass is set by the task configuration
    material = add_material(stage, root)
    mesh = add_mesh(stage, root.GetPath().AppendChild("mesh"), faces)
    UsdPhysics.CollisionAPI.Apply(mesh)
    UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    bind(mesh, material)
    stage.GetRootLayer().Save()


def make_bin() -> None:
    stage, root = new_stage(OUT_DIR / "bin.usda", "bin")
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root)
    material = add_material(stage, root)
    o, h, t = BIN_OUTER, BIN_HEIGHT, BIN_WALL
    inner = o - 2 * t
    # name: (center, size)
    parts = {
        "floor": ((0.0, 0.0, t / 2), (o, o, t)),
        "wall_px": ((o / 2 - t / 2, 0.0, h / 2), (t, o, h)),
        "wall_nx": ((-o / 2 + t / 2, 0.0, h / 2), (t, o, h)),
        "wall_py": ((0.0, o / 2 - t / 2, h / 2), (inner, t, h)),
        "wall_ny": ((0.0, -o / 2 + t / 2, h / 2), (inner, t, h)),
    }
    for part, (center, size) in parts.items():
        cube = UsdGeom.Cube.Define(stage, root.GetPath().AppendChild(part))
        cube.CreateSizeAttr(1.0)
        cube.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)]))
        xform = UsdGeom.Xformable(cube)
        xform.AddTranslateOp().Set(Gf.Vec3d(*center))
        xform.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        bind(cube.GetPrim(), material)
    stage.GetRootLayer().Save()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_block("bridge", bridge_faces())
    make_block("cylinder", cylinder_faces())
    make_block("triangle", triangle_faces())
    make_bin()
    for path in sorted(OUT_DIR.glob("*.usda")):
        stage = Usd.Stage.Open(str(path))
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(stage.GetDefaultPrim())
        size = box.ComputeAlignedRange().GetSize()
        print(f"{path.name}: bbox {size[0] * 100:.1f} x {size[1] * 100:.1f} x {size[2] * 100:.1f} cm")


if __name__ == "__main__":
    main()
