"""Tests for the multi-view geometry primitives (pose + triangulation)."""

import numpy as np

from reconstruction.camera import look_at, project, projection_matrix
from reconstruction.geometry import (
    essential_matrix,
    recover_pose,
    triangulate_multiview,
    triangulate_two_view,
    umeyama,
)


def _two_view_setup(scene, fa=0, fb=3):
    """Return (K, R_rel, t_rel, pts_a, pts_b, X_visible) for two scene frames."""
    K = scene.K
    mask = scene.visible_mask(fa) & scene.visible_mask(fb)
    X = scene.points[mask]
    uva, _ = project(K, scene.Rs[fa], scene.ts[fa], X)
    uvb, _ = project(K, scene.Rs[fb], scene.ts[fb], X)
    # Relative pose of camera b w.r.t. camera a.
    R_rel = scene.Rs[fb] @ scene.Rs[fa].T
    t_rel = scene.ts[fb] - R_rel @ scene.ts[fa]
    return K, R_rel, t_rel, uva, uvb, X


def test_essential_and_pose_recovery(scene):
    K, R_rel, t_rel, uva, uvb, _ = _two_view_setup(scene)
    E = essential_matrix(uva, uvb, K)
    R_est, t_est, mask = recover_pose(E, uva, uvb, K)

    # Rotation should match ground truth closely.
    ang = np.degrees(np.arccos(np.clip((np.trace(R_est @ R_rel.T) - 1) / 2, -1, 1)))
    assert ang < 1.0
    # Translation direction should be (anti-)parallel to ground truth.
    t_gt = t_rel / np.linalg.norm(t_rel)
    cos = abs(float(t_est @ t_gt))
    assert cos > 0.99
    # Most points pass the cheirality test.
    assert mask.mean() > 0.9


def test_triangulation_two_view_recovers_structure(scene):
    K, R_rel, t_rel, uva, uvb, X = _two_view_setup(scene)
    # Use ground-truth relative pose (a=identity frame) and metric baseline.
    P1 = projection_matrix(K, np.eye(3), np.zeros(3))
    P2 = projection_matrix(K, R_rel, t_rel)
    # Express X in camera-a coordinates (that is the P1 frame).
    Xa = X @ scene.Rs[0].T + scene.ts[0]
    tri = triangulate_two_view(P1, P2, uva, uvb)
    assert np.allclose(tri, Xa, atol=1e-6)


def test_triangulate_multiview_matches_two_view(scene):
    K, R_rel, t_rel, uva, uvb, X = _two_view_setup(scene)
    P1 = projection_matrix(K, np.eye(3), np.zeros(3))
    P2 = projection_matrix(K, R_rel, t_rel)
    tri = triangulate_multiview([P1, P2], [uva[0], uvb[0]])
    Xa = (X[0] @ scene.Rs[0].T) + scene.ts[0]
    assert np.allclose(tri, Xa, atol=1e-6)


def test_umeyama_recovers_known_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 3))
    angle = 0.7
    R_true = np.array(
        [[np.cos(angle), -np.sin(angle), 0],
         [np.sin(angle), np.cos(angle), 0],
         [0, 0, 1]]
    )
    s_true, t_true = 2.5, np.array([1.0, -2.0, 0.5])
    dst = s_true * (src @ R_true.T) + t_true
    s, R, t = umeyama(src, dst)
    assert np.isclose(s, s_true, atol=1e-6)
    assert np.allclose(R, R_true, atol=1e-6)
    assert np.allclose(t, t_true, atol=1e-6)


def test_essential_matrix_requires_eight_points():
    K = np.eye(3)
    import pytest

    with pytest.raises(ValueError):
        essential_matrix(np.zeros((5, 2)), np.zeros((5, 2)), K)
