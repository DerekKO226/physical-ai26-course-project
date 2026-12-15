"""Project Franka joint-target sequences into the simulator's RGB cameras."""

import colorsys

import numpy as np
from scipy.spatial.transform import Rotation

# Origin transforms from Isaac Sim's lula_franka_gen.urdf, joint1 through joint7.
_JOINT_ORIGINS = (
    ((0, 0, 0.333), 0),
    ((0, 0, 0), -np.pi / 2),
    ((0, -0.316, 0), np.pi / 2),
    ((0.0825, 0, 0), np.pi / 2),
    ((-0.0825, 0.384, 0), -np.pi / 2),
    ((0, 0, 0), np.pi / 2),
    ((0.088, 0, 0), np.pi / 2),
)
_FINGER_CENTER_OFFSET = np.array([0, 0, 0.10])


def _rotation(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1))


def franka_hand_pose(joints, base_pose):
    position = np.array(base_pose[:3], dtype=float)
    rotation = _rotation(base_pose[3:])
    for angle, (translation, roll) in zip(joints, _JOINT_ORIGINS, strict=True):
        position += rotation.apply(translation)
        rotation = rotation * Rotation.from_euler("x", roll) * Rotation.from_euler("z", angle)
    position += rotation.apply([0, 0, 0.107])
    return position, rotation * Rotation.from_euler("z", -np.pi / 4)


def project_camera(points, position, quaternion, intrinsics):
    camera_points = _rotation(quaternion).inv().apply(points - position)
    result = np.full((len(points), 2), np.nan)
    visible = camera_points[:, 2] > 1e-6
    pixels = camera_points[visible] @ intrinsics.T
    result[visible] = pixels[:, :2] / pixels[:, 2:3]
    return result


def overlay_trajectory(image, env, camera_name, points, commands):
    from PIL import ImageDraw, ImageFont

    camera = env.scene.sensors[camera_name].data
    pixels = project_camera(
        points,
        camera.pos_w[0].cpu().numpy(),
        camera.quat_w_ros[0].cpu().numpy(),
        camera.intrinsic_matrices[0].cpu().numpy(),
    )
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    previous = None
    visible = 0
    for index, (pixel, command) in enumerate(zip(pixels, commands, strict=True)):
        x, y = pixel
        if not (0 <= x < image.width and 0 <= y < image.height):
            previous = None
            continue
        visible += 1
        fraction = index / max(1, len(pixels) - 1)
        color = tuple(round(255 * channel) for channel in colorsys.hsv_to_rgb((1 - fraction) * 0.63, 0.85, 1))
        if previous is not None:
            draw.line((previous, (x, y)), fill=color, width=3)
        previous = (x, y)
        bounds = (x - 5, y - 5, x + 5, y + 5)
        marker = draw.ellipse if command >= 0 else draw.rectangle
        marker(bounds, fill=color, outline="white", width=1)
        draw.text((x + 7, y - 12), str(index + 1), font=font, fill="white", stroke_width=2, stroke_fill="black")
    return visible


def predicted_points(env, measured, sequence):
    robot = env.scene["robot"]
    poses = robot.data.body_link_pose_w[0].cpu().numpy()
    base = poses[robot.body_names.index("panda_link0")]
    hand = poses[robot.body_names.index("panda_hand")]
    modeled_position, modeled_rotation = franka_hand_pose(measured[:7], base)
    # Anchor the URDF trajectory to the measured simulator hand frame.
    correction = _rotation(hand[3:]) * modeled_rotation.inv()
    points = []
    for action in sequence:
        position, rotation = franka_hand_pose(action[:7], base)
        finger_center = position + rotation.apply(_FINGER_CENTER_OFFSET)
        points.append(hand[:3] + correction.apply(finger_center - modeled_position))
    return np.asarray(points)
