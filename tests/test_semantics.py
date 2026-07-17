"""Tests for the geometry <-> semantics alignment module."""

import numpy as np

from reconstruction.reconstruct import reconstruct
from reconstruction.semantics import analyze_faces, fit_plane, kmeans


def test_kmeans_separates_clusters():
    rng = np.random.default_rng(0)
    a = rng.normal(loc=[0, 0, 0], scale=0.05, size=(40, 3))
    b = rng.normal(loc=[5, 5, 5], scale=0.05, size=(40, 3))
    labels, centers = kmeans(np.vstack([a, b]), k=2, seed=0)
    # All points in each true group share a label.
    assert len(set(labels[:40])) == 1
    assert len(set(labels[40:])) == 1
    assert labels[0] != labels[-1]


def test_fit_plane_on_known_plane():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1, 1, size=(100, 2))
    pts = np.column_stack([xy, np.full(100, 3.0)])  # plane z = 3
    centroid, normal, rms = fit_plane(pts)
    assert rms < 1e-9
    assert np.isclose(abs(normal[2]), 1.0, atol=1e-6)   # normal ~ +/- z
    assert np.allclose(centroid[2], 3.0)


def test_analyze_faces_recovers_planar_segments(scene, clean_tracks):
    rec = reconstruct(clean_tracks, scene.K)
    segments = analyze_faces(rec.cloud, k=6, seed=0)
    assert len(segments) >= 4
    # The clean reconstruction's color segments should be highly planar:
    flatness = sorted(s.flatness for s in segments)
    # At least four faces are near-perfectly flat (geometry aligns with color).
    assert flatness[3] < 0.02
    for s in segments:
        assert np.isclose(np.linalg.norm(s.normal), 1.0, atol=1e-6)
