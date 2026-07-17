"""Lightweight geometry <-> semantics alignment.

This is the pipeline's *attempt* at aligning semantic structure with recovered
geometry.  The idea, demonstrated on the reconstructed cube, is general:

1. Group 3D points by appearance (color) into semantic segments -- an
   unsupervised stand-in for object/material labels.
2. For each segment, fit a plane and measure how planar it is and what its
   surface normal is.
3. A *good* geometry<->semantics alignment means each appearance segment maps
   to a coherent geometric primitive (here: a near-planar face with a stable
   normal, and faces meet at ~90 degrees).

On the synthetic cube this recovers the six colored faces as six mutually
orthogonal planes -- concrete evidence that the recovered geometry and the
semantic grouping agree.  The same routine runs on any reconstructed cloud;
richer semantics (e.g. learned table/chair labels) would slot in at step 1.

Pure numpy, deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

__all__ = ["Segment", "kmeans", "fit_plane", "analyze_faces"]


@dataclass
class Segment:
    label: int
    count: int
    mean_color: np.ndarray      # (3,) uint8
    centroid: np.ndarray        # (3,)
    normal: np.ndarray          # (3,) unit plane normal
    planarity_rms: float        # RMS point-to-plane distance
    extent: float               # segment bounding-box diagonal

    @property
    def flatness(self) -> float:
        """RMS plane residual relative to segment size (0 == perfectly flat)."""
        return self.planarity_rms / (self.extent + 1e-12)


def _kmeans_pp_init(data: np.ndarray, k: int, rng) -> np.ndarray:
    n = data.shape[0]
    centers = [data[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(
            [((data - c) ** 2).sum(axis=1) for c in centers], axis=0
        )
        probs = d2 / (d2.sum() + 1e-12)
        centers.append(data[rng.choice(n, p=probs)])
    return np.array(centers, dtype=np.float64)


def kmeans(data: np.ndarray, k: int, iters: int = 50, seed: int = 0):
    """Deterministic Lloyd's k-means (k-means++ init). Returns (labels, centers)."""
    data = np.asarray(data, dtype=np.float64)
    rng = np.random.default_rng(seed)
    centers = _kmeans_pp_init(data, k, rng)
    labels = np.zeros(data.shape[0], dtype=int)
    for _ in range(iters):
        dists = ((data[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = dists.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        for c in range(k):
            pts = data[labels == c]
            if len(pts):
                centers[c] = pts.mean(axis=0)
    return labels, centers


def fit_plane(points: np.ndarray):
    """Total-least-squares plane fit. Returns (centroid, unit_normal, rms_dist)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    normal = Vt[-1]
    normal = normal / (np.linalg.norm(normal) + 1e-12)
    dist = centered @ normal
    rms = float(np.sqrt((dist ** 2).mean()))
    return centroid, normal, rms


def analyze_faces(cloud, k: int = 6, seed: int = 0) -> List[Segment]:
    """Segment a colored point cloud by color and fit a plane per segment.

    Returns one :class:`Segment` per color cluster, describing how planar it is
    and its surface normal -- the raw material of a geometry<->semantics report.
    """
    if cloud.colors is None:
        raise ValueError("analyze_faces needs a colored point cloud")
    labels, _ = kmeans(cloud.colors.astype(np.float64), k, seed=seed)
    segments: List[Segment] = []
    for c in range(k):
        mask = labels == c
        n = int(mask.sum())
        if n < 3:
            continue
        pts = cloud.points[mask]
        centroid, normal, rms = fit_plane(pts)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        extent = float(np.linalg.norm(hi - lo))
        segments.append(
            Segment(
                label=c,
                count=n,
                mean_color=cloud.colors[mask].mean(axis=0).astype(np.uint8),
                centroid=centroid,
                normal=normal,
                planarity_rms=rms,
                extent=extent,
            )
        )
    return segments
