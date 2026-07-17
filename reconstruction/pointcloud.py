"""A minimal, dependency-free colored point cloud with PLY/OBJ writers.

The writers emit standard ASCII PLY and OBJ files that open directly in
MeshLab, CloudCompare, Blender and common web viewers.  Colors are stored as
per-vertex RGB, so the reconstructed geometry keeps its appearance.

Open3D is used *only if it happens to be importable* (it has no wheel for some
Python versions); everything works without it.
"""

from __future__ import annotations

import os

import numpy as np

__all__ = ["PointCloud", "load_ply"]


class PointCloud:
    """A colored point cloud: ``points`` ``(N, 3)`` and ``colors`` ``(N, 3)``.

    Colors are stored as ``uint8`` in ``[0, 255]``.  Colors are optional; if
    omitted, a neutral grey is used when writing.
    """

    def __init__(self, points, colors=None):
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if colors is None:
            self.colors = None
        else:
            colors = np.asarray(colors)
            if colors.dtype != np.uint8:
                # Accept floats in [0, 1] or [0, 255].
                if colors.max() <= 1.0 + 1e-6:
                    colors = colors * 255.0
                colors = np.clip(colors, 0, 255).astype(np.uint8)
            self.colors = colors.reshape(-1, 3)
            if self.colors.shape[0] != self.points.shape[0]:
                raise ValueError("points and colors must have the same length")

    def __len__(self) -> int:
        return self.points.shape[0]

    @property
    def bounds(self):
        """Return ``(min_xyz, max_xyz)`` bounding box, or zeros if empty."""
        if len(self) == 0:
            return np.zeros(3), np.zeros(3)
        return self.points.min(axis=0), self.points.max(axis=0)

    def transform(self, scale, R, t):
        """Apply a similarity transform ``scale * R @ x + t`` in place-safe way."""
        pts = (scale * (self.points @ R.T)) + t
        return PointCloud(pts, self.colors)

    # ------------------------------------------------------------------ I/O
    def write_ply(self, path: str, binary: bool = False) -> str:
        """Write an ASCII (default) or little-endian binary PLY file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        pts = self.points
        n = pts.shape[0]
        if self.colors is not None:
            colors = self.colors
        else:
            colors = np.full((n, 3), 200, dtype=np.uint8)

        if binary:
            self._write_ply_binary(path, pts, colors)
        else:
            self._write_ply_ascii(path, pts, colors)
        return path

    @staticmethod
    def _ply_header(n: int, fmt: str) -> str:
        return (
            "ply\n"
            f"format {fmt} 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )

    def _write_ply_ascii(self, path, pts, colors):
        with open(path, "w") as f:
            f.write(self._ply_header(pts.shape[0], "ascii"))
            for (x, y, z), (r, g, b) in zip(pts, colors):
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")

    def _write_ply_binary(self, path, pts, colors):
        vertex = np.empty(
            pts.shape[0],
            dtype=[
                ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                ("red", "u1"), ("green", "u1"), ("blue", "u1"),
            ],
        )
        vertex["x"], vertex["y"], vertex["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        vertex["red"], vertex["green"], vertex["blue"] = (
            colors[:, 0], colors[:, 1], colors[:, 2],
        )
        with open(path, "wb") as f:
            f.write(self._ply_header(pts.shape[0], "binary_little_endian").encode())
            f.write(vertex.tobytes())

    def write_obj(self, path: str) -> str:
        """Write an OBJ file with per-vertex colors (``v x y z r g b``)."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        pts = self.points
        colors = self.colors if self.colors is not None else np.full(
            (pts.shape[0], 3), 200, dtype=np.uint8
        )
        with open(path, "w") as f:
            f.write("# OBJ point cloud written by reconstruction pipeline\n")
            for (x, y, z), (r, g, b) in zip(pts, colors):
                f.write(
                    f"v {x:.6f} {y:.6f} {z:.6f} "
                    f"{r / 255.0:.4f} {g / 255.0:.4f} {b / 255.0:.4f}\n"
                )
        return path

    def to_open3d(self):
        """Return an ``open3d.geometry.PointCloud`` if Open3D is available."""
        try:
            import open3d as o3d
        except Exception as exc:  # pragma: no cover - depends on environment
            raise RuntimeError("Open3D is not installed in this environment") from exc
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points)
        if self.colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(self.colors / 255.0)
        return pcd


def load_ply(path: str) -> PointCloud:
    """Load an ASCII PLY written by :meth:`PointCloud.write_ply`.

    Intended for round-trip testing and inspection, not as a general PLY
    parser (it understands the header this module produces).
    """
    with open(path, "r") as f:
        line = f.readline().strip()
        if line != "ply":
            raise ValueError("not a PLY file")
        n = 0
        has_color = False
        while True:
            line = f.readline()
            if not line:
                raise ValueError("unexpected end of header")
            line = line.strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property uchar"):
                has_color = True
            elif line == "end_header":
                break
        pts = np.zeros((n, 3))
        cols = np.zeros((n, 3), dtype=np.uint8) if has_color else None
        for i in range(n):
            parts = f.readline().split()
            pts[i] = [float(parts[0]), float(parts[1]), float(parts[2])]
            if has_color:
                cols[i] = [int(parts[3]), int(parts[4]), int(parts[5])]
    return PointCloud(pts, cols)
