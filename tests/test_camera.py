"""Tests for the pinhole camera model."""

import numpy as np

from reconstruction.camera import (
    intrinsic_matrix,
    look_at,
    pixel_to_normalized,
    project,
    projection_matrix,
)


def test_intrinsics_principal_point_and_focal():
    K = intrinsic_matrix(640, 480, fov_deg=60.0)
    assert K[0, 2] == 320
    assert K[1, 2] == 240
    assert K[0, 0] > 0 and np.isclose(K[0, 0], K[1, 1])


def test_look_at_is_orthonormal_and_faces_target():
    R, t = look_at(eye=[0, 0, -5], target=[0, 0, 0])
    # Rotation should be orthonormal with det +1.
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0)
    # A point at the origin must land in front of the camera (positive depth).
    _, depth = project(intrinsic_matrix(64, 64), R, t, np.zeros((1, 3)))
    assert depth[0] > 0


def test_projection_of_center_hits_principal_point():
    K = intrinsic_matrix(200, 100, fov_deg=50.0)
    R, t = look_at(eye=[0, 0, -3], target=[0, 0, 0])
    uv, depth = project(K, R, t, np.zeros((1, 3)))
    assert np.allclose(uv[0], [K[0, 2], K[1, 2]], atol=1e-6)
    assert depth[0] > 0


def test_pixel_to_normalized_roundtrip():
    K = intrinsic_matrix(320, 240)
    uv = np.array([[100.0, 50.0], [200.0, 120.0]])
    norm = pixel_to_normalized(K, uv)
    back = norm @ K.T
    back = back[:, :2] / back[:, 2:3]
    assert np.allclose(back, uv, atol=1e-9)


def test_projection_matrix_shape():
    K = intrinsic_matrix(64, 64)
    R, t = look_at([1, 1, -4], [0, 0, 0])
    P = projection_matrix(K, R, t)
    assert P.shape == (3, 4)
