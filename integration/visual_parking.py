"""Estimate the parking point along the positive map x-axis of the corridor."""

import math

import numpy as np

from camra_navigation.frames import quat_rotate

from .position_navigation import TaskEndpoint


def _color_points(mask, depth, intrinsics, camera_xyz, orientation, *, minimum=200):
    mask &= np.isfinite(depth) & (depth > 0.05) & (depth < 50)
    rows, cols = np.nonzero(mask)
    if len(rows) < minimum:
        return np.empty((0, 3))
    # Isaac's world camera convention has +X forward and +Z up.
    samples = depth[rows, cols]
    body = np.column_stack((
        samples,
        (intrinsics[0][2] - cols) / intrinsics[0][0] * samples,
        (intrinsics[1][2] - rows) / intrinsics[1][1] * samples,
    ))
    rotation = np.asarray([quat_rotate(orientation, axis) for axis in np.eye(3)])
    return body @ rotation + camera_xyz


def _red_mask(rgb):
    r, g, b = np.moveaxis(rgb, -1, 0)
    return (r > 80) & (r > 1.7 * g) & (r > 1.7 * b)


def _sparse_red_cloud(rgb, depth, intrinsics, camera_xyz, orientation):
    cloud = _color_points(_red_mask(rgb), depth, intrinsics, camera_xyz, orientation, minimum=24)
    cloud = cloud[(0.34 < cloud[:, 2]) & (cloud[:, 2] < 0.76)]
    if len(cloud) < 24:
        return None
    low, high = np.quantile(cloud[:, :2], [0.05, 0.95], axis=0)
    if np.any(high - low > 0.50):
        return None
    return cloud


def red_marker_bearing(rgb, depth, intrinsics, camera_xyz, orientation, state):
    """Read the visible landmark heading from the request frame, in map radians."""
    cloud = _sparse_red_cloud(rgb, depth, intrinsics, camera_xyz, orientation)
    if cloud is None:
        return None
    x, y = np.median(cloud[:, :2], axis=0)
    return math.atan2(y - state.y, x - state.x)


def red_marker_endpoint(rgb, depth, intrinsics, camera_xyz, orientation):
    """Estimate the near face of the registered upright red cuboid from RGB-D."""
    cloud = _color_points(_red_mask(rgb), depth, intrinsics, camera_xyz, orientation)
    # Use the registered marker height band to exclude warm-colored ground pixels.
    cloud = cloud[(0.34 < cloud[:, 2]) & (cloud[:, 2] < 0.76)]
    if len(cloud) < 200:
        return None
    face_x = float(np.quantile(cloud[:, 0], 0.1))
    face = cloud[np.abs(cloud[:, 0] - face_x) <= 0.015]
    if len(face) < 100:
        return None
    left, right = np.quantile(face[:, 1], [0.02, 0.98])
    if not 0.21 <= right - left <= 0.27:
        return None
    y = float((left + right) / 2)
    return TaskEndpoint(face_x - 0.50, y, 0.0)


def distant_red_marker_endpoint(rgb, depth, intrinsics, camera_xyz, orientation):
    """Estimate the near face of a sparse, upright red marker in the shared scene."""
    cloud = _sparse_red_cloud(rgb, depth, intrinsics, camera_xyz, orientation)
    if cloud is None:
        return None
    face_x = float(np.quantile(cloud[:, 0], 0.10))
    face = cloud[np.abs(cloud[:, 0] - face_x) < 0.03]
    if len(face) < 24:
        return None
    return TaskEndpoint(face_x - 0.50, float(np.median(face[:, 1])), 0.0)


def blue_barrier_endpoint(rgb, depth, intrinsics, camera_xyz, orientation, *, setback_m, center_y_m):
    """Locate the near face of the blue barrier spanning this straight corridor."""
    r, g, b = np.moveaxis(rgb, -1, 0)
    mask = (b > 80) & (b > 1.5 * r) & (b > 1.25 * g)
    cloud = _color_points(mask, depth, intrinsics, camera_xyz, orientation)
    cloud = cloud[(0.08 < cloud[:, 2]) & (cloud[:, 2] < 0.49)]
    if len(cloud) < 200:
        return None
    face_x = float(np.quantile(cloud[:, 0], 0.1))
    face = cloud[np.abs(cloud[:, 0] - face_x) <= 0.02]
    if len(face) < 200:
        return None
    left, right = np.quantile(face[:, 1], [0.05, 0.95])
    if right - left < 1.5 or not left < center_y_m < right:
        return None
    return TaskEndpoint(face_x - setback_m, center_y_m, 0.0)


class VisualParking:
    """Confirm two consecutive estimates before handing off a fixed target."""

    def __init__(self, *, range_m=1.0):
        self.previous = None
        self.range_m = range_m

    def update(self, endpoint, state):
        previous, self.previous = self.previous, endpoint
        if previous is None or endpoint is None:
            return None
        if math.dist((previous.x_m, previous.y_m), (endpoint.x_m, endpoint.y_m)) > 0.04:
            return None
        if math.dist((state.x, state.y), (endpoint.x_m, endpoint.y_m)) > self.range_m:
            return None
        return endpoint
