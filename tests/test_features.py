"""Tests for stage 2a: feature detection and multi-frame tracking."""

import numpy as np
import pytest

from reconstruction.features import (
    ORBTracker,
    detect_and_describe,
    match_descriptors,
    tracks_from_scene,
)


def test_synthetic_tracks_are_multiframe_and_colored(scene, clean_tracks):
    assert len(clean_tracks) > 50
    for tr in clean_tracks[:20]:
        assert len(tr["obs"]) >= 2                # seen in >= 2 frames
        assert tr["color"].shape == (3,)
        assert tr["color"].dtype == np.uint8
        for f, uv in tr["obs"].items():
            assert 0 <= uv[0] < scene.width
            assert 0 <= uv[1] < scene.height


def test_synthetic_track_observations_match_projection(scene):
    """A track's stored pixel should equal the true projection of its 3D point."""
    from reconstruction.camera import project

    tracks = tracks_from_scene(scene, noise_px=0.0, seed=0)
    tr = tracks[0]
    pid = tr["point_id"]
    for f, uv in tr["obs"].items():
        proj, _ = project(scene.K, scene.Rs[f], scene.ts[f], scene.points[pid:pid + 1])
        assert np.allclose(uv, proj[0], atol=1e-6)


def test_noise_perturbs_observations(scene):
    clean = tracks_from_scene(scene, noise_px=0.0, seed=0)
    noisy = tracks_from_scene(scene, noise_px=1.0, seed=0)
    # Same set of points/frames, but pixel coordinates differ under noise.
    c = clean[0]["obs"][next(iter(clean[0]["obs"]))]
    n = noisy[0]["obs"][next(iter(noisy[0]["obs"]))]
    assert not np.allclose(c, n)


def test_orb_detects_keypoints(scene):
    pytest.importorskip("cv2")
    frame = scene.render_frame(0)
    kps, desc = detect_and_describe(frame)
    assert len(kps) > 0
    assert desc is not None and desc.shape[0] == len(kps)


def test_orb_matches_identical_frame(scene):
    pytest.importorskip("cv2")
    frame = scene.render_frame(0)
    _, desc = detect_and_describe(frame)
    matches = match_descriptors(desc, desc, ratio=0.9)
    assert len(matches) > 0


def test_orb_tracker_builds_tracks_on_real_frames(scene):
    pytest.importorskip("cv2")
    frames = scene.render_all()
    tracks = ORBTracker(min_track_len=2).track(frames)
    assert isinstance(tracks, list)
    assert len(tracks) > 0
    for tr in tracks[:5]:
        assert len(tr["obs"]) >= 2
        assert tr["color"].shape == (3,)


def test_match_empty_descriptors_is_safe():
    assert match_descriptors(None, None) == []
