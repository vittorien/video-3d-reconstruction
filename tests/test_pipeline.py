"""End-to-end pipeline tests."""

import os

import numpy as np

from reconstruction.pipeline import PipelineConfig, run_synthetic_demo
from reconstruction.pointcloud import load_ply


def test_synthetic_demo_end_to_end(tmp_path):
    out = str(tmp_path / "out")
    result = run_synthetic_demo(
        config=PipelineConfig(output_dir=out),
        num_frames=14,
        noise_px=0.3,
        write_video_path=None,      # keep the test fast (no mp4 codec dependency)
        verbose=False,
    )
    # Files exist and are non-trivial.
    assert os.path.exists(result.ply_path)
    assert os.path.exists(result.obj_path)
    assert len(result.cloud) > 100

    # Output is a valid, coherent, colored cloud.
    loaded = load_ply(result.ply_path)
    assert len(loaded) == len(result.cloud)
    assert loaded.colors is not None
    assert result.alignment_rmse is not None
    assert result.alignment_rmse < 0.05
    assert result.reconstruction.mean_reprojection_error < 2.0


def test_demo_writes_and_decodes_video(tmp_path):
    import pytest

    pytest.importorskip("cv2")
    out = str(tmp_path / "out")
    video = str(tmp_path / "clip.mp4")
    result = run_synthetic_demo(
        config=PipelineConfig(output_dir=out),
        num_frames=10,
        noise_px=0.3,
        write_video_path=video,
        verbose=False,
    )
    assert os.path.exists(video) or os.path.isdir(os.path.splitext(video)[0] + "_frames")
    assert len(result.cloud) > 100


def test_demo_is_deterministic(tmp_path):
    kwargs = dict(num_frames=10, noise_px=0.3, write_video_path=None, verbose=False)
    r1 = run_synthetic_demo(config=PipelineConfig(output_dir=str(tmp_path / "a")), **kwargs)
    r2 = run_synthetic_demo(config=PipelineConfig(output_dir=str(tmp_path / "b")), **kwargs)
    assert len(r1.cloud) == len(r2.cloud)
    assert np.allclose(r1.cloud.points, r2.cloud.points)
