"""Pinhole camera model and projection utilities.

Conventions (OpenCV-style)
--------------------------
* World points ``X`` are ``(..., 3)`` arrays of ``float``.
* A camera pose is a rotation ``R`` (3x3, world->camera) and translation
  ``t`` (3,) such that a world point maps to camera coordinates via
  ``X_cam = R @ X_world + t``.
* The camera looks down its local ``+z`` axis; ``+x`` points right and
  ``+y`` points down in the image plane (image origin at the top-left).
* Pixel coordinates are ``(u, v)`` with ``u`` horizontal, ``v`` vertical.

Everything here is pure ``numpy`` so it runs without any heavy vision
libraries installed.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "intrinsic_matrix",
    "look_at",
    "projection_matrix",
    "project",
    "pixel_to_normalized",
]


def intrinsic_matrix(width: int, height: int, fov_deg: float = 60.0) -> np.ndarray:
    """Build a simple intrinsic matrix ``K`` from image size and field of view.

    A single focal length is used for both axes (square pixels) and the
    principal point is placed at the image centre.
    """
    fov = np.radians(float(fov_deg))
    focal = 0.5 * width / np.tan(0.5 * fov)
    cx = width / 2.0
    cy = height / 2.0
    return np.array(
        [[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64
    )


def look_at(eye, target, up=(0.0, -1.0, 0.0)):
    """Return ``(R, t)`` (world->camera) for a camera at ``eye`` facing ``target``.

    ``up`` defaults to ``(0, -1, 0)`` so that the world's ``+y`` axis renders
    towards the top of the image (image ``+y`` points down).
    """
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    z_axis = target - eye
    norm = np.linalg.norm(z_axis)
    if norm < 1e-12:
        raise ValueError("look_at: eye and target coincide")
    z_axis = z_axis / norm

    x_axis = np.cross(up, z_axis)
    if np.linalg.norm(x_axis) < 1e-9:
        # up is parallel to viewing direction; pick an arbitrary orthogonal axis
        up = np.array([1.0, 0.0, 0.0])
        x_axis = np.cross(up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)

    R = np.stack([x_axis, y_axis, z_axis], axis=0)  # rows = camera axes in world
    t = -R @ eye
    return R, t


def projection_matrix(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Return the 3x4 projection matrix ``P = K [R | t]``."""
    Rt = np.hstack([R, t.reshape(3, 1)])
    return K @ Rt


def project(K, R, t, points):
    """Project world ``points`` ``(N, 3)`` to pixels.

    Returns ``(uv, depth)`` where ``uv`` is ``(N, 2)`` pixel coordinates and
    ``depth`` is ``(N,)`` camera-space ``z`` (positive means in front).
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cam = points @ R.T + t  # (N, 3) camera coords
    depth = cam[:, 2]
    homog = cam @ K.T  # (N, 3)
    # Avoid division by zero for points exactly on the image plane.
    safe_z = np.where(np.abs(homog[:, 2]) < 1e-12, 1e-12, homog[:, 2])
    uv = homog[:, :2] / safe_z[:, None]
    return uv, depth


def pixel_to_normalized(K: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Convert pixel coordinates ``(N, 2)`` to normalized camera coordinates.

    Returns homogeneous normalized coordinates ``(N, 3)`` with last column 1.
    """
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    ones = np.ones((uv.shape[0], 1))
    homog = np.hstack([uv, ones])
    Kinv = np.linalg.inv(K)
    norm = homog @ Kinv.T
    return norm
