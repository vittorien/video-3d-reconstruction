"""Tests for the colored point cloud container and PLY/OBJ writers."""

import numpy as np
import pytest

from reconstruction.pointcloud import PointCloud, load_ply


def _sample_cloud(n=20):
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(n, 3))
    cols = rng.integers(0, 256, size=(n, 3)).astype(np.uint8)
    return PointCloud(pts, cols)


def test_float_colors_are_converted_to_uint8():
    pts = np.zeros((3, 3))
    pc = PointCloud(pts, np.array([[1.0, 0.0, 0.5]] * 3))  # [0,1] floats
    assert pc.colors.dtype == np.uint8
    assert pc.colors[0, 0] == 255
    assert 120 <= pc.colors[0, 2] <= 135


def test_mismatched_colors_raise():
    with pytest.raises(ValueError):
        PointCloud(np.zeros((3, 3)), np.zeros((2, 3)))


def test_ply_ascii_roundtrip(tmp_path):
    pc = _sample_cloud()
    path = str(tmp_path / "cloud.ply")
    pc.write_ply(path, binary=False)
    loaded = load_ply(path)
    assert len(loaded) == len(pc)
    assert np.allclose(loaded.points, pc.points, atol=1e-5)
    assert np.array_equal(loaded.colors, pc.colors)


def test_ply_binary_header_and_size(tmp_path):
    pc = _sample_cloud(10)
    path = str(tmp_path / "cloud_bin.ply")
    pc.write_ply(path, binary=True)
    with open(path, "rb") as f:
        head = f.read(64)
    assert head.startswith(b"ply")
    assert b"binary_little_endian" in head


def test_obj_written_with_colors(tmp_path):
    pc = _sample_cloud(5)
    path = str(tmp_path / "cloud.obj")
    pc.write_obj(path)
    with open(path) as f:
        lines = [l for l in f if l.startswith("v ")]
    assert len(lines) == 5
    # "v x y z r g b" -> 7 tokens
    assert len(lines[0].split()) == 7


def test_bounds_and_transform():
    pc = PointCloud(np.array([[0, 0, 0], [2, 2, 2]], dtype=float))
    lo, hi = pc.bounds
    assert np.allclose(lo, [0, 0, 0])
    assert np.allclose(hi, [2, 2, 2])
    moved = pc.transform(2.0, np.eye(3), np.array([1.0, 0, 0]))
    assert np.allclose(moved.points[1], [5, 4, 4])


def test_empty_cloud_writes(tmp_path):
    pc = PointCloud(np.zeros((0, 3)))
    path = str(tmp_path / "empty.ply")
    pc.write_ply(path)
    loaded = load_ply(path)
    assert len(loaded) == 0
