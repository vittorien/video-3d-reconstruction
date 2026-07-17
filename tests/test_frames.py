"""Tests for stage 1: video / image / array frame extraction."""

import os

import numpy as np
import pytest

from reconstruction.frames import FrameExtractor, sample_color


def _fake_frames(n=6, h=32, w=48):
    return [
        np.full((h, w, 3), fill_value=(i * 10) % 255, dtype=np.uint8) for i in range(n)
    ]


def test_extract_from_array_list():
    frames = _fake_frames(5)
    out = FrameExtractor().extract(frames)
    assert len(out) == 5
    assert out[0].shape == (32, 48, 3)


def test_extract_from_ndarray_stack():
    stack = np.stack(_fake_frames(4))
    out = FrameExtractor().extract(stack)
    assert len(out) == 4


def test_step_subsampling_and_max_frames():
    frames = _fake_frames(10)
    out = FrameExtractor(step=2).extract(frames)
    assert len(out) == 5
    out2 = FrameExtractor(step=1, max_frames=3).extract(frames)
    assert len(out2) == 3


def test_step_must_be_positive():
    with pytest.raises(ValueError):
        FrameExtractor(step=0)


def test_missing_source_raises():
    with pytest.raises(FileNotFoundError):
        FrameExtractor().extract("/no/such/path/really.mp4")


def test_sample_color_clamps_out_of_bounds():
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    frame[5, 5] = [10, 20, 30]
    assert np.array_equal(sample_color(frame, (5, 5)), [10, 20, 30])
    # Out-of-bounds coordinate is clamped, not an error.
    c = sample_color(frame, (999, -50))
    assert c.shape == (3,)


def test_video_roundtrip(tmp_path):
    """Write an mp4 with the synthetic scene and decode it back."""
    cv2 = pytest.importorskip("cv2")
    from reconstruction.synthetic import make_scene

    scene = make_scene(num_frames=8, width=160, height=120, samples_per_face=6, seed=0)
    path = str(tmp_path / "clip.mp4")
    source = scene.write_video(path, fps=8)
    frames = FrameExtractor().extract(source)
    assert len(frames) >= 6  # codecs may drop a frame or two
    assert frames[0].shape == (120, 160, 3)
    assert frames[0].dtype == np.uint8


def test_image_directory_roundtrip(tmp_path):
    cv2 = pytest.importorskip("cv2")
    frames = _fake_frames(4, h=20, w=20)
    for i, f in enumerate(frames):
        cv2.imwrite(str(tmp_path / f"frame_{i:03d}.png"), f[:, :, ::-1])
    out = FrameExtractor().extract(str(tmp_path))
    assert len(out) == 4
    assert out[0].shape == (20, 20, 3)
