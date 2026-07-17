"""Tests for stage 2b + 3: PnP, pose refinement, and full reconstruction."""

import numpy as np

from reconstruction.camera import project
from reconstruction.reconstruct import pnp_dlt, reconstruct, refine_pose_gn
from reconstruction.geometry import umeyama


def _rot_error_deg(R_est, R_gt):
    return np.degrees(np.arccos(np.clip((np.trace(R_est @ R_gt.T) - 1) / 2, -1, 1)))


def test_pnp_dlt_recovers_pose_exactly(scene):
    f = 4
    mask = scene.visible_mask(f)
    X = scene.points[mask]
    uv, _ = project(scene.K, scene.Rs[f], scene.ts[f], X)
    R_est, t_est = pnp_dlt(scene.K, X, uv)
    assert _rot_error_deg(R_est, scene.Rs[f]) < 1e-3
    assert np.allclose(t_est, scene.ts[f], atol=1e-4)


def test_refine_pose_gn_reduces_reprojection(scene):
    f = 4
    mask = scene.visible_mask(f)
    X = scene.points[mask]
    uv, _ = project(scene.K, scene.Rs[f], scene.ts[f], X)
    # Start from a perturbed pose and check refinement improves it.
    from reconstruction.reconstruct import _so3_exp

    R0 = _so3_exp(np.array([0.03, -0.02, 0.01])) @ scene.Rs[f]
    t0 = scene.ts[f] + np.array([0.05, -0.03, 0.04])
    R1, t1 = refine_pose_gn(scene.K, X, uv, R0, t0)
    assert _rot_error_deg(R1, scene.Rs[f]) < _rot_error_deg(R0, scene.Rs[f])
    assert np.linalg.norm(t1 - scene.ts[f]) < np.linalg.norm(t0 - scene.ts[f])


def _rmse_to_gt(rec, tracks, scene):
    src = np.array([X for ti, X in rec.track_points.items()])
    dst = np.array([scene.points[tracks[ti]["point_id"]] for ti in rec.track_points])
    s, R, t = umeyama(src, dst)
    return float(np.sqrt(((s * (src @ R.T) + t - dst) ** 2).sum(axis=1).mean()))


def test_reconstruct_clean_is_near_perfect(scene, clean_tracks):
    rec = reconstruct(clean_tracks, scene.K, geometry_backend="numpy")
    assert len(rec.cameras) == scene.num_frames          # all cameras registered
    assert len(rec.cloud) > 100                          # dense enough
    assert rec.mean_reprojection_error < 1e-3
    assert _rmse_to_gt(rec, clean_tracks, scene) < 1e-4


def test_reconstruct_noisy_is_coherent(scene, noisy_tracks):
    rec = reconstruct(noisy_tracks, scene.K, geometry_backend="numpy")
    # Coherent: sub-pixel-ish reprojection and small structural error.
    assert len(rec.cameras) >= scene.num_frames - 1
    assert rec.mean_reprojection_error < 2.0
    rmse = _rmse_to_gt(rec, noisy_tracks, scene)
    assert rmse < 0.05                                    # << cube extent (~2.0)


def test_reconstruct_produces_colored_cloud(scene, clean_tracks):
    rec = reconstruct(clean_tracks, scene.K)
    assert rec.cloud.colors is not None
    assert rec.cloud.colors.shape == (len(rec.cloud), 3)
    # The reconstructed cube should be roughly equal-sized on all axes.
    lo, hi = rec.cloud.bounds
    extent = hi - lo
    assert extent.min() > 0
    assert extent.max() / extent.min() < 2.0
