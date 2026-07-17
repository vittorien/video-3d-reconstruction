"""Stage 1 of the pipeline: frame extraction.

Reads frames from any of:

* a video file (``.mp4``/``.avi``/...), decoded with OpenCV,
* a directory of images (``frame_0000.png`` ...), sorted by name,
* an in-memory list/array of frames (used by the synthetic fallback).

All frames are returned as ``uint8`` RGB arrays ``(H, W, 3)``.  OpenCV decodes
to BGR, so we convert to RGB for a single consistent convention downstream.
"""

from __future__ import annotations

import glob
import os
from typing import List, Sequence, Union

import numpy as np

try:
    import cv2  # type: ignore

    _HAVE_CV2 = True
except Exception:  # pragma: no cover
    cv2 = None
    _HAVE_CV2 = False

FrameSource = Union[str, Sequence[np.ndarray], np.ndarray]

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class FrameExtractor:
    """Extract sampled RGB frames from a video, image directory, or array list."""

    def __init__(self, step: int = 1, max_frames: int = 0):
        if step < 1:
            raise ValueError("step must be >= 1")
        self.step = step
        self.max_frames = max_frames  # 0 == unlimited

    def extract(self, source: FrameSource) -> List[np.ndarray]:
        frames = self._read(source)
        frames = frames[:: self.step]
        if self.max_frames:
            frames = frames[: self.max_frames]
        return frames

    # ------------------------------------------------------------- readers
    def _read(self, source: FrameSource) -> List[np.ndarray]:
        if isinstance(source, np.ndarray) and source.ndim == 4:
            return [f for f in source]
        if isinstance(source, (list, tuple)):
            return [np.asarray(f) for f in source]
        if isinstance(source, str):
            if os.path.isdir(source):
                return self._read_dir(source)
            if os.path.isfile(source):
                return self._read_video(source)
            raise FileNotFoundError(f"frame source not found: {source}")
        raise TypeError(f"unsupported frame source type: {type(source)!r}")

    def _read_dir(self, path: str) -> List[np.ndarray]:
        files: List[str] = []
        for f in sorted(os.listdir(path)):
            if f.lower().endswith(_IMAGE_EXTS):
                files.append(os.path.join(path, f))
        if not files:
            raise ValueError(f"no image files found in directory: {path}")
        if not _HAVE_CV2:
            raise RuntimeError(
                "OpenCV is required to read image files; install opencv-python"
            )
        frames = []
        for fp in files:
            bgr = cv2.imread(fp, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"failed to read image: {fp}")
            frames.append(bgr[:, :, ::-1].copy())  # BGR -> RGB
        return frames

    def _read_video(self, path: str) -> List[np.ndarray]:
        if not _HAVE_CV2:
            raise RuntimeError(
                "OpenCV is required to decode video files; install opencv-python"
            )
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError(f"failed to open video: {path}")
        frames = []
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(bgr[:, :, ::-1].copy())  # BGR -> RGB
        finally:
            cap.release()
        if not frames:
            raise ValueError(f"no frames decoded from video: {path}")
        return frames


def sample_color(frame: np.ndarray, uv) -> np.ndarray:
    """Nearest-pixel RGB color at floating pixel coordinate ``uv`` in a frame."""
    h, w = frame.shape[:2]
    u = int(np.clip(round(float(uv[0])), 0, w - 1))
    v = int(np.clip(round(float(uv[1])), 0, h - 1))
    return frame[v, u].astype(np.uint8)
