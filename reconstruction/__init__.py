"""A modular, dependency-light 3D scene reconstruction pipeline.

Pipeline stages
---------------
1. **Frame extraction** (:mod:`reconstruction.frames`) -- video / image dir /
   in-memory frames -> RGB frames.
2. **Feature & depth estimation** (:mod:`reconstruction.features`,
   :mod:`reconstruction.geometry`, :mod:`reconstruction.reconstruct`) --
   feature tracks -> camera poses + triangulated depth.
3. **Point-cloud aggregation** (:mod:`reconstruction.pointcloud`) -- colored
   point cloud with PLY/OBJ export.

The synthetic module (:mod:`reconstruction.synthetic`) provides a built-in
spinning-box generator so the whole thing runs with no external data.
"""

from __future__ import annotations

from .camera import intrinsic_matrix, look_at, project, projection_matrix
from .features import ORBTracker, tracks_from_scene
from .frames import FrameExtractor
from .geometry import (
    essential_matrix,
    recover_pose,
    triangulate_multiview,
    triangulate_two_view,
    umeyama,
)
from .pipeline import (
    PipelineConfig,
    PipelineResult,
    run_from_video,
    run_synthetic_demo,
)
from .pointcloud import PointCloud, load_ply
from .reconstruct import Reconstruction, pnp_dlt, reconstruct
from .semantics import Segment, analyze_faces, fit_plane, kmeans
from .synthetic import SyntheticScene, make_scene

__version__ = "0.1.0"

__all__ = [
    "intrinsic_matrix", "look_at", "project", "projection_matrix",
    "FrameExtractor",
    "ORBTracker", "tracks_from_scene",
    "essential_matrix", "recover_pose", "triangulate_two_view",
    "triangulate_multiview", "umeyama",
    "PointCloud", "load_ply",
    "Reconstruction", "reconstruct", "pnp_dlt",
    "Segment", "analyze_faces", "fit_plane", "kmeans",
    "SyntheticScene", "make_scene",
    "PipelineConfig", "PipelineResult", "run_synthetic_demo", "run_from_video",
    "__version__",
]
