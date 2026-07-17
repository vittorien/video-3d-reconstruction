"""Stage 2b + 3 of the pipeline: incremental SfM and point-cloud aggregation.

Given multi-frame feature *tracks* and the camera intrinsics, this recovers
camera poses and a colored 3D point cloud:

1. **Base pair** -- pick two frames sharing many tracks, estimate their
   relative pose from the essential matrix (this fixes the global scale to a
   unit baseline) and triangulate the shared tracks.
2. **Incremental registration** -- for every remaining frame, estimate its
   world pose from already-triangulated points via PnP (resolving monocular
   scale drift), then triangulate the newly-covered tracks.
3. **Global multi-view triangulation** -- re-triangulate every track from all
   the cameras that observe it, producing the final coherent point cloud.

The geometry back-end is pure ``numpy`` (default); OpenCV's solvers can be used
instead via ``geometry_backend="opencv"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .camera import pixel_to_normalized, projection_matrix
from .geometry import (
    essential_matrix,
    recover_pose,
    triangulate_multiview,
    triangulate_two_view,
)
from .pointcloud import PointCloud

try:
    import cv2  # type: ignore

    _HAVE_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None
    _HAVE_CV2 = False


# ---------------------------------------------------------------------------
# Perspective-n-Point (pose from 3D-2D correspondences)
# ---------------------------------------------------------------------------
def pnp_dlt(K: np.ndarray, points3d: np.ndarray, pts2d: np.ndarray):
    """Estimate camera pose ``(R, t)`` from 3D-2D correspondences (DLT).

    Pure numpy.  Needs at least 6 correspondences.  Returns world->camera
    rotation ``R`` and translation ``t``.
    """
    X = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    x = pixel_to_normalized(K, pts2d)[:, :2]
    n = X.shape[0]
    if n < 6:
        raise ValueError("pnp_dlt needs at least 6 correspondences")

    Xh = np.hstack([X, np.ones((n, 1))])
    rows = []
    for i in range(n):
        a, b = x[i]
        Xi = Xh[i]
        rows.append(np.hstack([np.zeros(4), -Xi, b * Xi]))
        rows.append(np.hstack([Xi, np.zeros(4), -a * Xi]))
    A = np.vstack(rows)
    _, _, Vt = np.linalg.svd(A)
    P = Vt[-1].reshape(3, 4)

    M = P[:, :3]
    detM = np.linalg.det(M)
    _, D, _ = np.linalg.svd(M)
    lam_mag = D.mean()
    lam = lam_mag if detM > 0 else -lam_mag
    R = M / lam
    # Project to the nearest proper rotation.
    Ur, _, Vtr = np.linalg.svd(R)
    R = Ur @ Vtr
    if np.linalg.det(R) < 0:
        R = -R
        lam = -lam
    t = P[:, 3] / lam

    # Cheirality safeguard: the majority of points must be in front.
    depths = (X @ R.T + t)[:, 2]
    if np.median(depths) < 0:
        R, t = -R, -t  # rare degenerate flip
    return R, t


def _skew_batch(v: np.ndarray) -> np.ndarray:
    """Batched skew-symmetric matrices for ``v`` of shape ``(N, 3)`` -> ``(N, 3, 3)``."""
    n = v.shape[0]
    K = np.zeros((n, 3, 3))
    K[:, 0, 1] = -v[:, 2]; K[:, 0, 2] = v[:, 1]
    K[:, 1, 0] = v[:, 2];  K[:, 1, 2] = -v[:, 0]
    K[:, 2, 0] = -v[:, 1]; K[:, 2, 1] = v[:, 0]
    return K


def _so3_exp(w: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) (Rodrigues)."""
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3)
    k = w / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def refine_pose_gn(K, points3d, pts2d, R, t, iters: int = 15):
    """Gauss-Newton refinement of a camera pose minimizing reprojection error.

    Deterministic, pure numpy.  Uses a left-multiplied so(3) twist update and
    returns the improved ``(R, t)``.
    """
    X = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    uv = np.asarray(pts2d, dtype=np.float64).reshape(-1, 2)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    R = R.astype(np.float64).copy()
    t = t.astype(np.float64).copy()
    for _ in range(iters):
        p = X @ R.T + t
        Z = p[:, 2]
        valid = Z > 1e-6
        if valid.sum() < 6:
            break
        pv = p[valid]
        Zv = pv[:, 2]
        proj = np.stack([fx * pv[:, 0] / Zv + cx, fy * pv[:, 1] / Zv + cy], axis=1)
        r = proj - uv[valid]  # (N, 2)

        # d(proj)/d(camera point)  -> (N, 2, 3)
        dproj_dp = np.zeros((pv.shape[0], 2, 3))
        dproj_dp[:, 0, 0] = fx / Zv
        dproj_dp[:, 0, 2] = -fx * pv[:, 0] / Zv ** 2
        dproj_dp[:, 1, 1] = fy / Zv
        dproj_dp[:, 1, 2] = -fy * pv[:, 1] / Zv ** 2
        # d(camera point)/d(twist)  -> (N, 3, 6): [-[p]x | I]
        dp = np.zeros((pv.shape[0], 3, 6))
        dp[:, :, :3] = -_skew_batch(pv)
        dp[:, :, 3:] = np.eye(3)
        J = dproj_dp @ dp  # (N, 2, 6)

        H = np.einsum("nij,nik->jk", J, J)
        g = np.einsum("nij,ni->j", J, r)
        try:
            dx = -np.linalg.solve(H + 1e-9 * np.eye(6), g)
        except np.linalg.LinAlgError:  # pragma: no cover - defensive
            break
        R = _so3_exp(dx[:3]) @ R
        t = t + dx[3:]
        if np.linalg.norm(dx) < 1e-9:
            break
    return R, t


def solve_pnp(K, points3d, pts2d, backend="numpy"):
    """Dispatch PnP to the numpy DLT solver or OpenCV's iterative solver."""
    if backend == "opencv" and _HAVE_CV2:
        obj = np.asarray(points3d, dtype=np.float64).reshape(-1, 1, 3)
        img = np.asarray(pts2d, dtype=np.float64).reshape(-1, 1, 2)
        ok, rvec, tvec = cv2.solvePnP(
            obj, img, K.astype(np.float64), None, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            raise RuntimeError("cv2.solvePnP failed")
        R, _ = cv2.Rodrigues(rvec)
        return R, tvec.reshape(3)
    return pnp_dlt(K, points3d, pts2d)


# ---------------------------------------------------------------------------
# Reconstruction result container
# ---------------------------------------------------------------------------
@dataclass
class Reconstruction:
    cloud: PointCloud
    cameras: Dict[int, Tuple[np.ndarray, np.ndarray]]  # frame -> (R, t)
    track_points: Dict[int, np.ndarray]                # track idx -> 3D point
    mean_reprojection_error: float = 0.0
    log: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers over the track structure
# ---------------------------------------------------------------------------
def _frame_set(track) -> set:
    return set(track["obs"].keys())


def _shared_tracks(tracks, fa, fb) -> List[int]:
    return [i for i, tr in enumerate(tracks) if fa in tr["obs"] and fb in tr["obs"]]


def _obs(tracks, idxs, frame) -> np.ndarray:
    return np.array([tracks[i]["obs"][frame] for i in idxs], dtype=np.float64)


def _choose_base_pair(tracks, frames: List[int]) -> Tuple[int, int]:
    """Pick the frame pair (preferring a wider baseline) with the most shared tracks."""
    best = None
    for gap in range(1, len(frames)):
        for a in range(len(frames) - gap):
            fa, fb = frames[a], frames[a + gap]
            k = len(_shared_tracks(tracks, fa, fb))
            score = k + gap  # nudge towards a slightly wider baseline
            if k >= 8 and (best is None or score > best[0]):
                best = (score, fa, fb)
        if best is not None and gap >= 3:
            break
    if best is None:
        raise ValueError("no frame pair shares enough tracks for reconstruction")
    return best[1], best[2]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def reconstruct(tracks: List[Dict], K: np.ndarray,
                geometry_backend: str = "numpy",
                min_views: int = 2,
                refine_iters: int = 5) -> Reconstruction:
    """Reconstruct a colored point cloud and camera poses from tracks."""
    if len(tracks) < 8:
        raise ValueError("need at least 8 tracks to reconstruct")

    all_frames = sorted({f for tr in tracks for f in tr["obs"]})
    if len(all_frames) < 2:
        raise ValueError("need at least 2 frames to reconstruct")

    log: List[str] = []
    fa, fb = _choose_base_pair(tracks, all_frames)
    log.append(f"base pair: frames {fa} & {fb}")

    base_idx = _shared_tracks(tracks, fa, fb)
    pts_a = _obs(tracks, base_idx, fa)
    pts_b = _obs(tracks, base_idx, fb)

    E = essential_matrix(pts_a, pts_b, K)
    R_rel, t_rel, _ = recover_pose(E, pts_a, pts_b, K)

    cameras: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
        fa: (np.eye(3), np.zeros(3)),
        fb: (R_rel, t_rel),
    }
    P_a = projection_matrix(K, *cameras[fa])
    P_b = projection_matrix(K, *cameras[fb])
    base_pts3d = triangulate_two_view(P_a, P_b, pts_a, pts_b)

    track_points: Dict[int, np.ndarray] = {}
    for ti, X in zip(base_idx, base_pts3d):
        if (X @ cameras[fa][0].T + cameras[fa][1])[2] > 0:  # positive depth
            track_points[ti] = X
    log.append(f"triangulated {len(track_points)} base points")

    # Incremental registration of the remaining frames.
    registered = {fa, fb}
    remaining = [f for f in all_frames if f not in registered]
    progress = True
    while remaining and progress:
        progress = False
        for f in list(remaining):
            vis = [ti for ti in track_points if f in tracks[ti]["obs"]]
            if len(vis) < 6:
                continue
            X = np.array([track_points[ti] for ti in vis])
            uv = np.array([tracks[ti]["obs"][f] for ti in vis])
            try:
                R_f, t_f = solve_pnp(K, X, uv, backend=geometry_backend)
            except Exception as exc:  # pragma: no cover - defensive
                log.append(f"frame {f}: PnP failed ({exc})")
                continue
            cameras[f] = (R_f, t_f)
            registered.add(f)
            remaining.remove(f)
            progress = True

            # Triangulate newly covered tracks against a registered neighbor.
            for g in registered:
                if g == f:
                    continue
                new_idx = [
                    i for i in _shared_tracks(tracks, f, g)
                    if i not in track_points
                ]
                if not new_idx:
                    continue
                P_f = projection_matrix(K, R_f, t_f)
                P_g = projection_matrix(K, *cameras[g])
                new_pts = triangulate_two_view(
                    P_g, P_f, _obs(tracks, new_idx, g), _obs(tracks, new_idx, f)
                )
                for ti, Xp in zip(new_idx, new_pts):
                    d_f = (Xp @ R_f.T + t_f)[2]
                    d_g = (Xp @ cameras[g][0].T + cameras[g][1])[2]
                    if d_f > 0 and d_g > 0:
                        track_points[ti] = Xp

    log.append(f"registered {len(cameras)}/{len(all_frames)} cameras")

    # ---- Resection-intersection refinement (lightweight bundle adjustment) ----
    # Alternate between re-estimating every camera from the current 3D points
    # (resection / PnP) and re-triangulating every track from all its views
    # (intersection).  This washes out the small rotation bias that the noisy
    # two-view initialization leaves in the base pair.
    def _triangulate_all(cams):
        proj = {f: projection_matrix(K, *cams[f]) for f in cams}
        pts3d: Dict[int, np.ndarray] = {}
        for ti in track_points:
            obs = tracks[ti]["obs"]
            views = [(f, obs[f]) for f in obs if f in cams]
            if len(views) < max(2, min_views):
                pts3d[ti] = track_points[ti]
                continue
            pts3d[ti] = triangulate_multiview(
                [proj[f] for f, _ in views], [uv for _, uv in views]
            )
        return pts3d

    points = _triangulate_all(cameras)
    best_err = _mean_reprojection_error(tracks, points, cameras, K)
    best_cameras = dict(cameras)
    best_points = dict(points)
    for it in range(refine_iters):
        for f in list(cameras):
            vis = [ti for ti in points if f in tracks[ti]["obs"]]
            if len(vis) < 6:
                continue
            X = np.array([points[ti] for ti in vis])
            uv = np.array([tracks[ti]["obs"][f] for ti in vis])
            cameras[f] = refine_pose_gn(K, X, uv, *cameras[f])
        points = _triangulate_all(cameras)
        err = _mean_reprojection_error(tracks, points, cameras, K)
        log.append(f"refine iter {it + 1}: reproj {err:.3f}px")
        # Best-guard: never let refinement worsen the result.
        if err < best_err - 1e-4:
            best_err, best_cameras, best_points = err, dict(cameras), dict(points)
        else:
            break

    cameras = best_cameras
    final_points: Dict[int, np.ndarray] = dict(best_points)

    # Assemble the colored point cloud.
    idxs = sorted(final_points.keys())
    pts = np.array([final_points[i] for i in idxs]) if idxs else np.zeros((0, 3))
    cols = np.array([tracks[i]["color"] for i in idxs], dtype=np.uint8) if idxs \
        else np.zeros((0, 3), np.uint8)
    cloud = PointCloud(pts, cols)

    # Mean reprojection error across all observations (a coherence metric).
    err = _mean_reprojection_error(tracks, final_points, cameras, K)
    log.append(f"mean reprojection error: {err:.3f}px")

    return Reconstruction(
        cloud=cloud,
        cameras=cameras,
        track_points=final_points,
        mean_reprojection_error=err,
        log=log,
    )


def _mean_reprojection_error(tracks, points3d, cameras, K) -> float:
    from .geometry import reprojection_error

    errs = []
    for ti, X in points3d.items():
        obs = tracks[ti]["obs"]
        for f, uv in obs.items():
            if f not in cameras:
                continue
            P = projection_matrix(K, *cameras[f])
            errs.append(reprojection_error(P, X.reshape(1, 3), np.asarray(uv).reshape(1, 2))[0])
    return float(np.mean(errs)) if errs else 0.0
