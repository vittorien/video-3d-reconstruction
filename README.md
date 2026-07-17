# Perception-Spatial-AI — Video → 3D Scene Reconstruction

A clean, modular, **dependency-light** Structure-from-Motion (SfM) pipeline that
turns a video into a **colored 3D point cloud** (`.ply` / `.obj`).

It ships with a built-in **synthetic "spinning colored box" generator**, so the
entire pipeline can be generated, run, and validated end-to-end with *no camera,
no dataset, and no network* — a fully local, deterministic fallback.

```
 Frame Extraction  ──►  Feature / Depth Estimation  ──►  Point-cloud Aggregation
  (video / images        (feature tracks → essential        (multi-view triangulation
   / synthetic)           matrix → pose → PnP → depth)        → colored PLY / OBJ)
```

<p align="center"><em>24 orbiting frames of a colored cube → 720-point colored reconstruction,
0.54&nbsp;px mean reprojection error, 0.007 RMSE vs. ground truth.</em></p>

---

## Why it's built this way

3D vision stacks (COLMAP, Open3D, PyTorch/NeRF) are heavy and frequently have
no wheels for bleeding-edge Python. This project deliberately keeps a **pure
`numpy` geometry core** so it always runs:

| Dependency | Role | Required? |
|---|---|---|
| **numpy** | entire SfM back-end, PLY/OBJ writers, synthetic renderer | **Yes** |
| **opencv-python-headless** | real video decode, image I/O, ORB feature tracking | Recommended |
| **open3d** | optional meshing / GUI viewing (used only if importable) | No |

Every geometry step — essential matrix, relative-pose recovery, triangulation,
PnP, Gauss–Newton pose refinement, and Umeyama alignment — is implemented from
scratch in `numpy` and unit-tested against ground truth.

---

## Setup

```bash
# 1. (recommended) create a virtual environment
python -m venv .venv && source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt
#    minimal core only:      pip install numpy
#    with real video + ORB:  pip install numpy opencv-python-headless
```

Python ≥ 3.9 (developed and tested on 3.14).

---

## Run

### Self-contained demo (no input needed)

```bash
python main.py --demo
```

This generates a spinning-box video, reconstructs it, scores the result against
ground truth, and writes:

```
outputs/reconstruction.ply   # colored point cloud (open in MeshLab / CloudCompare / web viewer)
outputs/scene.obj            # same cloud as OBJ with per-vertex colors
outputs/spinning_box.mp4     # the synthetic input video (the pipeline's own input)
```

Sample output:

```
frames used            : 24
feature tracks         : 720
cameras registered     : 24
3D points              : 720
mean reprojection error: 0.543 px
RMSE vs ground truth   : 0.0066 (similarity scale 4.589)
```

Useful flags:

```bash
python main.py --demo --num-frames 36 --noise 0.6   # denser / noisier
python main.py --demo --no-video                    # skip the mp4 artifact
python main.py --demo --backend opencv              # use OpenCV's PnP solver
```

### Reconstruct a real video or image folder

```bash
python main.py --video path/to/clip.mp4
python main.py --video path/to/frames_dir/          # a directory of images
```

The real-video path uses OpenCV **ORB** features matched across frames.
It works best on **textured real-world footage**; the synthetic dot-cloud is
intentionally reconstructed from ground-truth correspondences instead (see
[`design_notes.md`](design_notes.md)).

---

## Visualizing the result

The `.ply` is a standard colored point cloud. Open it in:

- **MeshLab** or **CloudCompare** (desktop),
- any online PLY/OBJ viewer (e.g. drag-and-drop web viewers),
- Blender (`File → Import → Stanford (.ply)`),
- or, if you have Open3D: `python -c "import open3d as o3d; o3d.visualization.draw_geometries([o3d.io.read_point_cloud('outputs/reconstruction.ply')])"`.

---

## Tests

```bash
pytest            # 40 tests: frame extraction, camera/pose geometry,
                  # feature tracking, triangulation, PnP, PLY/OBJ I/O, e2e demo
```

Video/ORB tests self-skip if OpenCV is not installed; everything else runs on
`numpy` alone.

---

## Project layout

```
main.py                     CLI (--demo / --video) + operator-trigger reporting
reconstruction/
├── camera.py               pinhole model: intrinsics, look-at, projection
├── synthetic.py            spinning-box scene: geometry, trajectory, rendering, tracks
├── frames.py               stage 1: video / image-dir / array frame extraction
├── features.py             stage 2a: ORB tracking + synthetic ground-truth tracks
├── geometry.py             essential matrix, pose recovery, triangulation, Umeyama
├── reconstruct.py          stage 2b/3: incremental SfM + Gauss–Newton refinement
├── pointcloud.py           colored point cloud + PLY/OBJ writers (no Open3D needed)
└── pipeline.py             orchestration: run_synthetic_demo / run_from_video
tests/                      pytest suite (one file per module + end-to-end)
outputs/                    generated .ply / .obj / .mp4 (git-ignored)
```

See [`design_notes.md`](design_notes.md) for the algorithmic choices, the
geometry↔semantics discussion, and structural tradeoffs.
