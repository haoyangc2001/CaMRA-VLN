"""Read registered, planar kinematic box geometry from the current PhysX state."""

from dataclasses import replace
import math

from camra_navigation.envs.clean_v3 import rigid_body_transform
from camra_navigation.frames import yaw_from_quat


def move_box(low, name, center_xy):
    body = low.u.scene[name]
    pose = body.data.default_root_state[:, :7].clone()
    for axis, coordinate in enumerate(center_xy):
        pose[0, axis] = low.origins[0, axis] + coordinate - low.center[axis]
    body.write_root_pose_to_sim(pose)
    actual = rigid_body_transform(body)
    if any(not math.isclose(float(actual[i]), float(pose[0, i]), abs_tol=1e-5) for i in range(3)):
        raise RuntimeError("PhysX collider pose differs from requested position")
    return actual.tolist()


def read_scene_map(low, base_map, box_names):
    """Add the known movable boxes to the frozen map in map coordinates."""
    if low.num_envs != 1:
        raise ValueError("movable map obstacles require one Isaac environment")
    x0, x1, y0, y1 = base_map.extent
    islands = list(base_map.islands)
    for name in box_names:
        body = low.u.scene[name]
        cfg = body.cfg.spawn
        if not cfg.rigid_props.kinematic_enabled or not cfg.collision_props.collision_enabled:
            raise ValueError(f"expected a registered kinematic collider: {name}")
        width, depth, height = cfg.size
        x, y, z, qx, qy, qz, qw = map(float, rigid_body_transform(body))
        if abs(z - height / 2) > 1e-4 or abs(qx) > 1e-5 or abs(qy) > 1e-5:
            raise ValueError(f"collider must stay upright on the map plane: {name}")
        x += float(low.center[0] - low.origins[0, 0])
        y += float(low.center[1] - low.origins[0, 1])
        yaw = yaw_from_quat((qw, qx, qy, qz))
        half_x = (width * abs(math.cos(yaw)) + depth * abs(math.sin(yaw))) / 2
        half_y = (width * abs(math.sin(yaw)) + depth * abs(math.cos(yaw))) / 2
        if x + half_x >= x0 and x - half_x <= x1 and y + half_y >= y0 and y - half_y <= y1:
            islands.append((x, y, width, depth, yaw))
    return replace(base_map, islands=tuple(islands))
