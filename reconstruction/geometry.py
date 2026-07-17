"""Core multi-view geometry, implemented from scratch in ``numpy``.

This module is the deterministic heart of the reconstruction pipeline.  It
contains the classic Structure-from-Motion primitives:

* normalized 8-point estimation of the essential matrix,
* decomposition / cheirality-checked recovery of relative pose,
* linear (DLT) triangulation for two views and for N views,
* Umeyama similarity alignment (used to resolve monocular scale and to score
  a reconstruction against ground truth).

Nothing here depends on OpenCV; the whole SfM back-end runs on ``numpy``
alone so the pipeline has a fully local, deterministic fallback.
"""

from __future__ import annotations

import numpy as np

from .camera import pixel_to_normalized, projection_matrix

__all__ = [
    "normalize_points",
    "essential_matrix",
    "decompose_essential",
    "recover_pose",
    "triangulate_two_view",
    "triangulate_multiview",
    "umeyama",
    "reprojection_error",
]


def normalize_points(pts: np.ndarray):
    """Hartley normalization of 2D points ``(N, 2)``.

    Translates the centroid to the origin and scales so the mean distance to
    the origin is ``sqrt(2)``.  Returns ``(pts_norm, T)`` where ``T`` is the
    3x3 similarity such that ``pts_norm_h = (T @ pts_h.T).T``.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    mean_dist = np.sqrt((shifted ** 2).sum(axis=1)).mean()
    if mean_dist < 1e-12:
        scale = 1.0
    else:
        scale = np.sqrt(2.0) / mean_dist
    T = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ]
    )
    homog = np.hstack([pts, np.ones((pts.shape[0], 1))])
    normed = homog @ T.T
    return normed[:, :2], T


def essential_matrix(pts1: np.ndarray, pts2: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Estimate the essential matrix from pixel correspondences.

    Uses the normalized 8-point algorithm on *normalized camera coordinates*
    (obtained by applying ``K^-1``), then enforces the essential-matrix
    constraint that the two non-zero singular values are equal.
    Requires at least 8 correspondences.
    """
    pts1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    pts2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    if pts1.shape[0] < 8:
        raise ValueError("essential_matrix needs at least 8 correspondences")

    # Convert to normalized camera coordinates (drop the homogeneous 1).
    n1 = pixel_to_normalized(K, pts1)[:, :2]
    n2 = pixel_to_normalized(K, pts2)[:, :2]

    # Hartley normalization for numerical conditioning.
    x1, T1 = normalize_points(n1)
    x2, T2 = normalize_points(n2)

    u1, v1 = x1[:, 0], x1[:, 1]
    u2, v2 = x2[:, 0], x2[:, 1]
    ones = np.ones_like(u1)
    A = np.stack(
        [u2 * u1, u2 * v1, u2, v2 * u1, v2 * v1, v2, u1, v1, ones], axis=1
    )

    _, _, Vt = np.linalg.svd(A)
    E_hat = Vt[-1].reshape(3, 3)

    # De-normalize: E ~ T2^T E_hat T1
    E = T2.T @ E_hat @ T1

    # Enforce the essential-matrix singular-value structure (s, s, 0).
    U, S, Vt2 = np.linalg.svd(E)
    s = (S[0] + S[1]) / 2.0
    E = U @ np.diag([s, s, 0.0]) @ Vt2
    return E


def decompose_essential(E: np.ndarray):
    """Return the four candidate ``(R, t)`` decompositions of ``E``.

    ``t`` is returned as a unit vector (translation direction only; monocular
    reconstruction cannot recover its magnitude).
    """
    U, _, Vt = np.linalg.svd(E)
    # Ensure proper rotations (det = +1).
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    t = U[:, 2]
    t = t / (np.linalg.norm(t) + 1e-12)
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]


def _count_in_front(R, t, K, pts1, pts2):
    """Triangulate and count points with positive depth in both cameras."""
    P1 = projection_matrix(K, np.eye(3), np.zeros(3))
    P2 = projection_matrix(K, R, t)
    X = triangulate_two_view(P1, P2, pts1, pts2)
    # Depth in camera 1 (identity pose) is simply Z.
    d1 = X[:, 2]
    Xc2 = X @ R.T + t
    d2 = Xc2[:, 2]
    mask = (d1 > 0) & (d2 > 0)
    return int(mask.sum()), X, mask


def recover_pose(E: np.ndarray, pts1: np.ndarray, pts2: np.ndarray, K: np.ndarray):
    """Recover the relative pose ``(R, t)`` of camera 2 w.r.t. camera 1.

    Camera 1 is assumed to be at the origin with identity rotation.  The
    correct decomposition is chosen by the cheirality constraint (the largest
    number of triangulated points in front of both cameras).  ``t`` is a unit
    vector.  Returns ``(R, t, mask)`` where ``mask`` marks the inlier points
    that lie in front of both cameras for the chosen solution.
    """
    best = None
    for R, t in decompose_essential(E):
        count, _, mask = _count_in_front(R, t, K, pts1, pts2)
        if best is None or count > best[0]:
            best = (count, R, t, mask)
    _, R, t, mask = best
    return R, t, mask


def triangulate_two_view(P1: np.ndarray, P2: np.ndarray, pts1, pts2) -> np.ndarray:
    """Linear (DLT) triangulation of point correspondences from two views.

    ``P1``/``P2`` are 3x4 projection matrices; ``pts1``/``pts2`` are ``(N, 2)``
    pixel coordinates.  Returns ``(N, 3)`` world points.
    """
    pts1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    pts2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    n = pts1.shape[0]
    out = np.zeros((n, 3))
    for i in range(n):
        u1, v1 = pts1[i]
        u2, v2 = pts2[i]
        A = np.stack(
            [
                u1 * P1[2] - P1[0],
                v1 * P1[2] - P1[1],
                u2 * P2[2] - P2[0],
                v2 * P2[2] - P2[1],
            ]
        )
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        out[i] = X[:3] / X[3]
    return out


def triangulate_multiview(proj_mats, observations) -> np.ndarray:
    """Triangulate a single 3D point from >= 2 views.

    ``proj_mats`` is a list of 3x4 matrices and ``observations`` a matching
    list of ``(u, v)`` pixel coordinates.  Returns the ``(3,)`` world point.
    """
    rows = []
    for P, (u, v) in zip(proj_mats, observations):
        rows.append(u * P[2] - P[0])
        rows.append(v * P[2] - P[1])
    A = np.stack(rows)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    return X[:3] / X[3]


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity transform mapping ``src`` onto ``dst``.

    Implements Umeyama (1991).  Returns ``(scale, R, t)`` such that
    ``dst ~= scale * R @ src + t``.  ``src``/``dst`` are ``(N, 3)``.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 3)
    n = src.shape[0]

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt

    if with_scale:
        var_src = (src_c ** 2).sum() / n
        scale = (D * np.diag(S)).sum() / (var_src + 1e-12)
    else:
        scale = 1.0

    t = mu_dst - scale * R @ mu_src
    return scale, R, t


def reprojection_error(P: np.ndarray, points3d: np.ndarray, pts2d: np.ndarray) -> np.ndarray:
    """Per-point reprojection error (pixels) for a projection matrix ``P``."""
    points3d = np.asarray(points3d, dtype=np.float64).reshape(-1, 3)
    pts2d = np.asarray(pts2d, dtype=np.float64).reshape(-1, 2)
    homog = np.hstack([points3d, np.ones((points3d.shape[0], 1))])
    proj = homog @ P.T
    proj = proj[:, :2] / proj[:, 2:3]
    return np.sqrt(((proj - pts2d) ** 2).sum(axis=1))
