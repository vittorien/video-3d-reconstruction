"""Stage 2a of the pipeline: feature detection and multi-frame tracking.

Two backends produce the same output format -- a list of *tracks*, where each
track follows one physical point across several frames::

    {"obs": {frame_index: (u, v), ...}, "color": np.uint8[3]}

* :class:`ORBTracker` -- real feature detection/matching with OpenCV ORB and a
  brute-force Hamming matcher, chaining pairwise matches into longer tracks.
  This is what runs on real video.
* :func:`tracks_from_scene` -- turns the synthetic scene's ground-truth
  projections into the identical track structure (the deterministic fallback).

Keeping one track format means the SfM back-end is agnostic to how the
correspondences were obtained.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .frames import sample_color

try:
    import cv2  # type: ignore

    _HAVE_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None
    _HAVE_CV2 = False


def detect_and_describe(image: np.ndarray, max_features: int = 1500):
    """Detect ORB keypoints/descriptors in an RGB image.

    Returns ``(keypoints, descriptors)``.  Requires OpenCV.
    """
    if not _HAVE_CV2:
        raise RuntimeError("OpenCV is required for ORB feature detection")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=max_features)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    return keypoints, descriptors


def match_descriptors(desc1, desc2, ratio: float = 0.75):
    """Match two descriptor sets with a brute-force Hamming + Lowe ratio test.

    Returns a list of ``(query_idx, train_idx)`` index pairs.
    """
    if not _HAVE_CV2:
        raise RuntimeError("OpenCV is required for descriptor matching")
    if desc1 is None or desc2 is None or len(desc1) == 0 or len(desc2) == 0:
        return []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = bf.knnMatch(desc1, desc2, k=2)
    pairs = []
    for m in knn:
        if len(m) < 2:
            continue
        a, b = m
        if a.distance < ratio * b.distance:
            pairs.append((a.queryIdx, a.trainIdx))
    return pairs


class ORBTracker:
    """Build multi-frame feature tracks from RGB frames using ORB + matching."""

    def __init__(self, max_features: int = 1500, ratio: float = 0.75,
                 min_track_len: int = 2):
        self.max_features = max_features
        self.ratio = ratio
        self.min_track_len = min_track_len

    def track(self, frames: List[np.ndarray]) -> List[Dict]:
        if not _HAVE_CV2:
            raise RuntimeError("OpenCV is required for ORBTracker")
        n = len(frames)
        kps = []
        descs = []
        for frame in frames:
            k, d = detect_and_describe(frame, self.max_features)
            kps.append(k)
            descs.append(d)

        # Union-find over (frame, keypoint) nodes to chain pairwise matches.
        parent: Dict[tuple, tuple] = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for f in range(n - 1):
            for qi, ti in match_descriptors(descs[f], descs[f + 1], self.ratio):
                union((f, qi), (f + 1, ti))

        # Gather connected components -> tracks.
        groups: Dict[tuple, Dict[int, int]] = {}
        for node in list(parent.keys()):
            root = find(node)
            frame_idx, kp_idx = node
            grp = groups.setdefault(root, {})
            # Keep the first keypoint seen per frame (avoid double assignment).
            grp.setdefault(frame_idx, kp_idx)

        tracks = []
        for grp in groups.values():
            if len(grp) < self.min_track_len:
                continue
            obs = {}
            colors = []
            for frame_idx, kp_idx in grp.items():
                pt = kps[frame_idx][kp_idx].pt
                uv = np.array([pt[0], pt[1]], dtype=np.float64)
                obs[frame_idx] = uv
                colors.append(sample_color(frames[frame_idx], uv))
            color = np.mean(colors, axis=0).astype(np.uint8)
            tracks.append({"obs": obs, "color": color})
        return tracks


def tracks_from_scene(scene, frames: Optional[List[np.ndarray]] = None,
                      noise_px: float = 0.0, seed: int = 0) -> List[Dict]:
    """Build ground-truth tracks from a :class:`~reconstruction.synthetic.SyntheticScene`.

    If ``frames`` are supplied, per-track colors are sampled from the rendered
    images (proving the color path end-to-end); otherwise the scene's own
    point colors are used.
    """
    rng = np.random.default_rng(seed)
    raw = scene.ground_truth_tracks(noise_px=noise_px, rng=rng)
    tracks = []
    for tr in raw:
        obs = tr["obs"]
        if frames is not None:
            colors = [sample_color(frames[f], uv) for f, uv in obs.items()]
            color = np.mean(colors, axis=0).astype(np.uint8)
        else:
            color = np.asarray(tr["color"], dtype=np.uint8)
        tracks.append({"obs": obs, "color": color, "point_id": tr["point_id"]})
    return tracks
