"""Synthetic scene generator: a colored 3D box viewed by an orbiting camera.

This is the built-in fallback that lets the *entire* pipeline run and be
validated end-to-end without any real video, camera hardware, or network
access.  It produces:

* a dense set of colored 3D points sampled on the six faces of a cube
  (with per-face colors, outward normals and semantic face labels),
* a smooth orbiting camera trajectory with known intrinsics/extrinsics
  (ground-truth poses),
* rendered RGB frames (drawn with OpenCV if available, else with a small
  numpy splat rasterizer),
* ground-truth feature *tracks* (each 3D point projected into every frame in
  which it is visible), used to exercise and validate the SfM math.

Determinism: all randomness flows through a seeded ``numpy`` Generator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .camera import intrinsic_matrix, look_at, project

try:  # OpenCV is optional; used for nicer rasterization and video writing.
    import cv2  # type: ignore

    _HAVE_CV2 = True
except Exception:  # pragma: no cover - depends on environment
    cv2 = None
    _HAVE_CV2 = False


# Distinct, well-separated colors for the six cube faces (RGB, 0-255).
FACE_COLORS = np.array(
    [
        [220, 60, 60],    # +x  red
        [60, 160, 220],   # -x  blue
        [70, 200, 90],    # +y  green
        [235, 200, 50],   # -y  yellow
        [200, 80, 200],   # +z  magenta
        [60, 200, 200],   # -z  cyan
    ],
    dtype=np.float64,
)

FACE_LABELS = ["+x", "-x", "+y", "-y", "+z", "-z"]

# Outward unit normals matching FACE_COLORS / FACE_LABELS order.
FACE_NORMALS = np.array(
    [
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1], [0, 0, -1],
    ],
    dtype=np.float64,
)


@dataclass
class SyntheticScene:
    """Ground-truth colored box plus an orbiting-camera trajectory."""

    points: np.ndarray            # (M, 3) world points on the cube faces
    colors: np.ndarray            # (M, 3) uint8 per-point RGB
    normals: np.ndarray           # (M, 3) outward face normals
    face_ids: np.ndarray          # (M,) index 0..5 into FACE_* tables
    K: np.ndarray                 # (3, 3) shared intrinsics
    width: int
    height: int
    Rs: List[np.ndarray] = field(default_factory=list)   # per-frame R (world->cam)
    ts: List[np.ndarray] = field(default_factory=list)   # per-frame t
    eyes: List[np.ndarray] = field(default_factory=list)  # per-frame camera centers

    @property
    def num_frames(self) -> int:
        return len(self.Rs)

    # ------------------------------------------------------------- geometry
    def visible_mask(self, frame_idx: int) -> np.ndarray:
        """Boolean mask of points visible (front-facing & in frame) at a frame."""
        R, t = self.Rs[frame_idx], self.ts[frame_idx]
        eye = self.eyes[frame_idx]
        # Front-facing: outward normal points towards the camera.
        view_dir = eye - self.points
        facing = np.einsum("ij,ij->i", self.normals, view_dir) > 0.0
        uv, depth = project(self.K, R, t, self.points)
        in_front = depth > 0
        in_bounds = (
            (uv[:, 0] >= 0) & (uv[:, 0] < self.width)
            & (uv[:, 1] >= 0) & (uv[:, 1] < self.height)
        )
        return facing & in_front & in_bounds

    def project_frame(self, frame_idx: int):
        """Return ``(uv, mask)`` projected pixel coords and visibility mask."""
        R, t = self.Rs[frame_idx], self.ts[frame_idx]
        uv, _ = project(self.K, R, t, self.points)
        return uv, self.visible_mask(frame_idx)

    # -------------------------------------------------------------- tracks
    def ground_truth_tracks(self, noise_px: float = 0.0, rng=None) -> List[Dict]:
        """Build feature tracks from the ground-truth projections.

        Each track is ``{"point_id": int, "color": (3,), "obs": {frame: (u, v)}}``.
        Only points visible in at least two frames become tracks.  Optional
        Gaussian pixel noise simulates a realistic (imperfect) feature tracker.
        """
        if rng is None:
            rng = np.random.default_rng(0)
        obs_by_point: Dict[int, Dict[int, np.ndarray]] = {}
        for f in range(self.num_frames):
            uv, mask = self.project_frame(f)
            idxs = np.nonzero(mask)[0]
            for pid in idxs:
                coord = uv[pid].copy()
                if noise_px > 0:
                    coord = coord + rng.normal(0.0, noise_px, size=2)
                obs_by_point.setdefault(int(pid), {})[f] = coord
        tracks = []
        for pid, obs in obs_by_point.items():
            if len(obs) >= 2:
                tracks.append(
                    {"point_id": pid, "color": self.colors[pid], "obs": obs}
                )
        return tracks

    # ------------------------------------------------------------ rendering
    def render_frame(self, frame_idx: int, point_radius: int = 3,
                     background=(20, 20, 25)) -> np.ndarray:
        """Render an RGB ``uint8`` frame ``(H, W, 3)`` of the box."""
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img[:] = np.array(background, dtype=np.uint8)

        uv, mask = self.project_frame(frame_idx)
        _, depth = project(self.K, self.Rs[frame_idx], self.ts[frame_idx], self.points)
        idxs = np.nonzero(mask)[0]
        # Painter's algorithm: draw far points first.
        idxs = idxs[np.argsort(-depth[idxs])]
        for pid in idxs:
            u, v = int(round(uv[pid, 0])), int(round(uv[pid, 1]))
            color = tuple(int(c) for c in self.colors[pid])
            if _HAVE_CV2:
                # OpenCV uses BGR ordering.
                cv2.circle(img, (u, v), point_radius, color[::-1], -1,
                           lineType=cv2.LINE_AA)
            else:
                self._splat(img, u, v, point_radius, color)
        return img

    @staticmethod
    def _splat(img, u, v, radius, color):
        h, w = img.shape[:2]
        y0, y1 = max(0, v - radius), min(h, v + radius + 1)
        x0, x1 = max(0, u - radius), min(w, u + radius + 1)
        if y0 >= y1 or x0 >= x1:
            return
        ys, xs = np.mgrid[y0:y1, x0:x1]
        disk = (xs - u) ** 2 + (ys - v) ** 2 <= radius ** 2
        img[y0:y1, x0:x1][disk] = color

    def render_all(self, **kwargs) -> List[np.ndarray]:
        return [self.render_frame(f, **kwargs) for f in range(self.num_frames)]

    # --------------------------------------------------------------- video
    def write_video(self, path: str, fps: int = 12, **render_kwargs) -> str:
        """Write frames to an MP4 (OpenCV) or, failing that, a PNG sequence.

        Returns the path that :class:`~reconstruction.frames.FrameExtractor`
        should read from (the mp4 file, or a directory of PNGs).
        """
        import os

        frames = self.render_all(**render_kwargs)
        if _HAVE_CV2:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(path, fourcc, fps, (self.width, self.height))
            if writer.isOpened():
                for frame in frames:
                    writer.write(frame[:, :, ::-1])  # RGB -> BGR
                writer.release()
                return path
        # Fallback: dump PNG frames into a directory next to the requested path.
        return self._write_png_sequence(path, frames)

    @staticmethod
    def _write_png_sequence(path: str, frames) -> str:
        import os

        base, _ = os.path.splitext(path)
        out_dir = base + "_frames"
        os.makedirs(out_dir, exist_ok=True)
        for i, frame in enumerate(frames):
            fp = os.path.join(out_dir, f"frame_{i:04d}.png")
            if _HAVE_CV2:
                cv2.imwrite(fp, frame[:, :, ::-1])
            else:  # pragma: no cover - only without OpenCV
                _write_png_numpy(fp, frame)
        return out_dir


def _make_cube_points(samples_per_face: int, half: float, rng) -> tuple:
    """Sample a grid of colored points on each face of a cube of side ``2*half``."""
    lin = np.linspace(-half, half, samples_per_face)
    grid_a, grid_b = np.meshgrid(lin, lin)
    a = grid_a.ravel()
    b = grid_b.ravel()
    const_pos = np.full_like(a, half)
    const_neg = np.full_like(a, -half)

    faces = [
        np.stack([const_pos, a, b], axis=1),   # +x
        np.stack([const_neg, a, b], axis=1),   # -x
        np.stack([a, const_pos, b], axis=1),   # +y
        np.stack([a, const_neg, b], axis=1),   # -y
        np.stack([a, b, const_pos], axis=1),   # +z
        np.stack([a, b, const_neg], axis=1),   # -z
    ]
    pts, cols, norms, ids = [], [], [], []
    for fid, face_pts in enumerate(faces):
        pts.append(face_pts)
        base = FACE_COLORS[fid]
        # Subtle brightness variation so surfaces are not perfectly flat.
        shade = 1.0 + 0.12 * rng.standard_normal(face_pts.shape[0])
        col = np.clip(base[None, :] * shade[:, None], 0, 255)
        cols.append(col)
        norms.append(np.tile(FACE_NORMALS[fid], (face_pts.shape[0], 1)))
        ids.append(np.full(face_pts.shape[0], fid))
    return (
        np.vstack(pts),
        np.vstack(cols).astype(np.uint8),
        np.vstack(norms),
        np.concatenate(ids),
    )


def make_scene(
    num_frames: int = 24,
    width: int = 640,
    height: int = 480,
    samples_per_face: int = 12,
    radius: float = 6.0,
    elevation: float = 1.6,
    half: float = 1.0,
    arc: float = 2.0 * np.pi,
    fov_deg: float = 55.0,
    seed: int = 0,
) -> SyntheticScene:
    """Create a :class:`SyntheticScene` of an orbiting camera around a cube.

    The camera moves along ``arc`` radians of a circle of the given ``radius``
    at a fixed ``elevation``, always looking at the origin.
    """
    rng = np.random.default_rng(seed)
    pts, cols, norms, ids = _make_cube_points(samples_per_face, half, rng)
    K = intrinsic_matrix(width, height, fov_deg)

    scene = SyntheticScene(
        points=pts, colors=cols, normals=norms, face_ids=ids,
        K=K, width=width, height=height,
    )
    target = np.zeros(3)
    for i in range(num_frames):
        theta = arc * (i / max(1, num_frames))
        eye = np.array([radius * np.cos(theta), elevation, radius * np.sin(theta)])
        R, t = look_at(eye, target)
        scene.Rs.append(R)
        scene.ts.append(t)
        scene.eyes.append(eye)
    return scene


def _write_png_numpy(path: str, rgb: np.ndarray) -> None:  # pragma: no cover
    """Very small zlib-based PNG writer used only when OpenCV is absent."""
    import struct
    import zlib

    h, w, _ = rgb.shape
    raw = bytearray()
    for y in range(h):
        raw.append(0)  # filter type 0
        raw.extend(rgb[y].tobytes())

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return c + struct.pack(">I", crc)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), 9)
    with open(path, "wb") as f:
        f.write(sig)
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", idat))
        f.write(chunk(b"IEND", b""))
