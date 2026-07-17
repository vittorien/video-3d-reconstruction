"""End-to-end pipeline orchestration.

Wires the three stages together::

    Frame Extraction  ->  Feature/Depth Estimation  ->  Point-cloud Aggregation

and exposes two convenient entry points:

* :func:`run_synthetic_demo` -- generate a spinning-box video, reconstruct it,
  score the result against ground truth, and write a colored PLY/OBJ.  This is
  the fully self-contained path used by ``python main.py --demo``.
* :func:`run_from_video` -- reconstruct from a real video file or an image
  directory using OpenCV ORB tracking.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .features import ORBTracker, tracks_from_scene
from .frames import FrameExtractor
from .geometry import umeyama
from .pointcloud import PointCloud
from .reconstruct import Reconstruction, reconstruct
from .synthetic import make_scene


@dataclass
class PipelineConfig:
    step: int = 1                       # frame subsampling stride
    max_frames: int = 0                 # 0 == all
    geometry_backend: str = "numpy"     # "numpy" | "opencv"
    min_track_len: int = 2
    orb_features: int = 1500
    output_dir: str = "outputs"


@dataclass
class PipelineResult:
    cloud: PointCloud
    reconstruction: Reconstruction
    num_frames: int
    num_tracks: int
    alignment_rmse: Optional[float] = None   # vs ground truth (synthetic only)
    alignment_scale: Optional[float] = None
    ply_path: Optional[str] = None
    obj_path: Optional[str] = None
    extras: Dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Synthetic, fully self-contained demo
# ---------------------------------------------------------------------------
def run_synthetic_demo(
    config: Optional[PipelineConfig] = None,
    num_frames: int = 24,
    noise_px: float = 0.4,
    write_video_path: Optional[str] = None,
    seed: int = 0,
    verbose: bool = True,
) -> PipelineResult:
    """Generate a spinning-box video and reconstruct it end to end."""
    config = config or PipelineConfig()
    _log = print if verbose else (lambda *a, **k: None)

    _log("[1/5] Generating synthetic spinning-box scene...")
    scene = make_scene(num_frames=num_frames, seed=seed)
    rendered = scene.render_all()  # crisp frames, used for color sampling

    # Optionally persist an actual video artifact and prove the decode path.
    video_source = None
    frames = rendered
    if write_video_path:
        video_source = scene.write_video(write_video_path)
        _log(f"      wrote input video -> {video_source}")

    _log("[2/5] Extracting frames...")
    if video_source and os.path.exists(video_source):
        decoded = FrameExtractor(config.step, config.max_frames).extract(video_source)
        _log(f"      decoded {len(decoded)} frames from video (round-trip OK)")
    _log(f"      {len(frames)} frames at {scene.width}x{scene.height}")

    _log("[3/5] Building feature tracks (ground-truth correspondences)...")
    tracks = tracks_from_scene(scene, frames=frames, noise_px=noise_px, seed=seed)
    _log(f"      {len(tracks)} multi-frame tracks")

    _log("[4/5] Running Structure-from-Motion...")
    rec = reconstruct(tracks, scene.K, geometry_backend=config.geometry_backend,
                      min_views=config.min_track_len)
    for line in rec.log:
        _log(f"      - {line}")

    # Score coherence against ground truth via a similarity alignment.
    rmse, scale = _score_against_ground_truth(rec, tracks, scene)
    if rmse is not None:
        _log(f"      alignment RMSE vs ground truth: {rmse:.4f} (scale {scale:.3f})")

    _log("[5/5] Writing colored 3D outputs...")
    ply_path = os.path.join(config.output_dir, "reconstruction.ply")
    obj_path = os.path.join(config.output_dir, "scene.obj")
    rec.cloud.write_ply(ply_path)
    rec.cloud.write_obj(obj_path)
    _log(f"      {len(rec.cloud)} points -> {ply_path}")
    _log(f"                        -> {obj_path}")

    # Geometry <-> semantics alignment attempt (color faces -> planar segments).
    segments = None
    try:
        from .semantics import analyze_faces

        segments = analyze_faces(rec.cloud, k=6, seed=seed)
        planar = [s for s in segments if s.flatness < 0.01]
        _log(f"      geometry<->semantics: {len(segments)} color segments, "
             f"{len(planar)} recovered as planar faces")
    except Exception as exc:  # pragma: no cover - defensive
        _log(f"      semantics analysis skipped ({exc})")

    return PipelineResult(
        cloud=rec.cloud,
        reconstruction=rec,
        num_frames=len(frames),
        num_tracks=len(tracks),
        alignment_rmse=rmse,
        alignment_scale=scale,
        ply_path=ply_path,
        obj_path=obj_path,
        extras={"scene": scene, "video_source": video_source, "segments": segments},
    )


def _score_against_ground_truth(rec: Reconstruction, tracks, scene):
    """Umeyama-align reconstructed points to their ground-truth positions."""
    src, dst = [], []
    for ti, X in rec.track_points.items():
        pid = tracks[ti].get("point_id")
        if pid is None:
            continue
        src.append(X)
        dst.append(scene.points[pid])
    if len(src) < 3:
        return None, None
    src = np.array(src)
    dst = np.array(dst)
    scale, R, t = umeyama(src, dst, with_scale=True)
    aligned = (scale * (src @ R.T)) + t
    rmse = float(np.sqrt(((aligned - dst) ** 2).sum(axis=1).mean()))
    return rmse, float(scale)


# ---------------------------------------------------------------------------
# Real video / image-directory path
# ---------------------------------------------------------------------------
def run_from_video(
    source: str,
    K: Optional[np.ndarray] = None,
    config: Optional[PipelineConfig] = None,
    fov_deg: float = 55.0,
    verbose: bool = True,
) -> PipelineResult:
    """Reconstruct from a real video file or a directory of images."""
    from .camera import intrinsic_matrix

    config = config or PipelineConfig()
    _log = print if verbose else (lambda *a, **k: None)

    _log(f"[1/4] Extracting frames from {source} ...")
    frames = FrameExtractor(config.step, config.max_frames).extract(source)
    if len(frames) < 2:
        raise ValueError("need at least 2 frames to reconstruct")
    h, w = frames[0].shape[:2]
    _log(f"      {len(frames)} frames at {w}x{h}")

    if K is None:
        K = intrinsic_matrix(w, h, fov_deg)

    _log("[2/4] Tracking ORB features across frames...")
    tracks = ORBTracker(
        max_features=config.orb_features, min_track_len=config.min_track_len
    ).track(frames)
    _log(f"      {len(tracks)} multi-frame tracks")

    _log("[3/4] Running Structure-from-Motion...")
    rec = reconstruct(tracks, K, geometry_backend=config.geometry_backend,
                      min_views=config.min_track_len)
    for line in rec.log:
        _log(f"      - {line}")

    _log("[4/4] Writing colored 3D outputs...")
    ply_path = os.path.join(config.output_dir, "reconstruction.ply")
    obj_path = os.path.join(config.output_dir, "scene.obj")
    rec.cloud.write_ply(ply_path)
    rec.cloud.write_obj(obj_path)
    _log(f"      {len(rec.cloud)} points -> {ply_path}")

    return PipelineResult(
        cloud=rec.cloud,
        reconstruction=rec,
        num_frames=len(frames),
        num_tracks=len(tracks),
        ply_path=ply_path,
        obj_path=obj_path,
    )
