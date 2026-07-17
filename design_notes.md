# Design Notes

This document explains **why** the reconstruction pipeline is built the way it
is: the chosen approach, the geometry↔semantics alignment attempt, and the
structural tradeoffs.

---

## 1. Reconstruction approach

The pipeline is a classic incremental **Structure-from-Motion (SfM)** system,
implemented from first principles in `numpy`:

```
Frames ─► Feature tracks ─► Two-view init ─► Incremental PnP ─► BA-lite ─► Colored cloud
```

### Stage 1 — Frame extraction (`frames.py`)
A single `FrameExtractor` reads from three sources behind one interface: a video
file (OpenCV `VideoCapture`), a directory of images, or an in-memory array list
(used by the synthetic generator). Everything downstream sees `uint8` **RGB**
frames — OpenCV's native BGR is converted once, here, so there is exactly one
color convention in the codebase.

### Stage 2 — Feature/depth estimation (`features.py`, `geometry.py`, `reconstruct.py`)
The heart of the system. "Depth" in a monocular SfM setting is not measured
directly; it is *triangulated* from correspondences and recovered camera poses.

1. **Correspondences → tracks.** Both backends emit the same structure — a track
   is one physical point followed across frames: `{"obs": {frame: (u, v)}, "color": rgb}`.
   * *Real video:* OpenCV **ORB** features are matched pairwise (brute-force
     Hamming + Lowe ratio test) and chained into multi-frame tracks with a
     union-find over `(frame, keypoint)` nodes.
   * *Synthetic:* the ground-truth projections of the cube's points become
     tracks directly, with optional Gaussian pixel noise to emulate an
     imperfect tracker. This is the deterministic path used for validation.

2. **Two-view initialization.** A base frame pair (chosen for many shared tracks
   and a reasonable baseline) gives the **essential matrix** via the normalized
   8-point algorithm on `K⁻¹`-normalized coordinates, with the singular-value
   structure `(s, s, 0)` enforced. The relative pose is recovered by testing all
   four `(R, t)` decompositions and keeping the one with the most points passing
   the **cheirality** check. This fixes the global scale to a unit baseline.

3. **Incremental registration.** Every remaining camera is localized against the
   already-triangulated 3D points with **PnP** (a from-scratch DLT solver, or
   OpenCV's iterative solver via `--backend opencv`). Registering against
   existing structure is what keeps monocular scale consistent instead of
   drifting pair-to-pair. Newly co-visible tracks are then triangulated.

4. **Refinement (bundle-adjustment-lite).** Two-view initialization leaves a
   small (~1°) rotation bias that shows up as ~10 px reprojection error. A
   **Gauss–Newton** pose refiner (analytic Jacobian, left-multiplied `so(3)`
   twist) alternates with re-triangulation (resection–intersection). This drives
   mean reprojection error from ~10 px to **~0.5 px** — essentially the input
   noise floor — in a handful of iterations. A best-guard guarantees refinement
   can never make the result worse.

### Stage 3 — Point-cloud aggregation (`pointcloud.py`)
Every track is re-triangulated from **all** its views (multi-view DLT) for a
clean, globally-consistent cloud, colored by its track color. Output is written
as ASCII/binary **PLY** and **OBJ** with per-vertex color — both open directly in
MeshLab, CloudCompare, Blender and web viewers. The writers are hand-rolled so
that **no Open3D dependency** is needed.

### Validation metric
Because the synthetic scene has ground truth, the reconstruction is scored by an
**Umeyama** similarity alignment (monocular SfM recovers geometry only up to a
similarity, so we factor out the global scale/rotation/translation before
measuring). Typical demo result:

| metric | value |
|---|---|
| cameras registered | 24 / 24 |
| mean reprojection error | ~0.54 px |
| RMSE vs. ground truth | ~0.007 (cube extent ≈ 2.0, so ~0.3%) |

---

## 2. Geometry ↔ semantics alignment (`semantics.py`)

**Goal:** show that the *semantic* structure of the scene and its *recovered
geometry* agree. The attempt, run automatically at the end of the demo:

1. **Semantic segmentation by appearance.** Cluster the reconstructed points by
   color with deterministic k-means (k-means++ init). Color here is an
   unsupervised proxy for a semantic label — on the cube, each face has its own
   color.
2. **Geometric primitive per segment.** Fit a plane to each segment
   (total-least-squares via SVD) and record its normal and RMS point-to-plane
   residual (`flatness`, normalized by segment size).
3. **Alignment test.** If geometry and semantics agree, each appearance segment
   should be a coherent geometric primitive — here a near-planar face — and the
   faces should be mutually orthogonal.

**Result:** the color segments recover the cube faces as planes with
`flatness ≈ 0.0005` (sub-0.1 % of segment size) and normals ~90° apart —
concrete evidence the recovered geometry aligns with the semantic grouping.

**Honest limitation:** two of the cube's faces use *similar blue/cyan* colors, so
pure color k-means occasionally merges them, inflating that segment's flatness.
A production system would cluster in a joint **geometry + appearance** space
(position, normal, and color together) rather than color alone — which is exactly
the hook where a learned semantic labeler (e.g. tables/chairs) would attach: step
1 is swapped for model predictions, steps 2–3 stay identical.

This is a deliberately lightweight, deterministic demonstration of the
*mechanism*; it is not object-level scene understanding.

---

## 3. Structural tradeoffs

**Pure-numpy geometry core, OpenCV/Open3D optional.**
The dominant design decision. Heavy 3D/vision stacks (COLMAP, Open3D, Torch)
often lack wheels for new Python versions and fail to compile from source. By
keeping the *entire* geometry back-end and file I/O in `numpy`, the pipeline
always runs; OpenCV only accelerates the real-video front-end and Open3D is used
only if importable. *Cost:* re-implementing SfM primitives and a PLY/OBJ writer.
*Benefit:* zero-friction, deterministic, fully testable, portable.

**Synthetic ground truth as a first-class citizen.**
The spinning-box generator is not just a toy input — it provides ground-truth
poses, correspondences, and structure, which makes the SfM math *unit-testable*
against known answers and gives the demo an objective coherence score. *Cost:*
extra rendering/tracking code. *Benefit:* the whole harness is validatable with
no external data or hardware.

**Classic SfM instead of a learned/NeRF/Gaussian-Splat approach.**
Deep methods can give denser, more photorealistic results but need GPUs, model
weights, minutes-to-hours of optimization, and are non-deterministic. Classic
SfM is fast (~1 s), deterministic, CPU-only, and interpretable — the right fit
for a "must always run and be verified" brief. *Cost:* sparse (feature-based)
output, sensitive to texture-poor or repetitive scenes.

**Resection–intersection ("BA-lite") instead of full bundle adjustment.**
Alternating Gauss–Newton pose refinement with re-triangulation removes almost
all of the two-view initialization bias with a tiny, dependency-free
implementation. *Cost:* it is not a joint optimization over all
poses + points simultaneously, so it can be marginally less optimal than true
sparse BA. *Benefit:* dozens of lines of numpy, no solver dependency, and it
already reaches the noise floor on these scenes.

**ORB + chained pairwise matching for real video.**
Simple, license-friendly, and CPU-only. *Cost:* ORB struggles on repetitive or
textureless content (including, ironically, the synthetic dot-cloud — which is
why the synthetic path uses ground-truth tracks). Robustness on real footage
would benefit from RANSAC-filtered matching and guided matching along epipolar
lines — a natural next step.

### Known limitations / next steps
- No RANSAC in the essential-matrix step yet → the ORB real-video path is
  sensitive to mismatches. Adding MSAC/RANSAC is the highest-value improvement.
- Sparse output only (one point per feature track); a dense MVS or meshing stage
  (Poisson via Open3D when available) would produce surfaces.
- Semantics are appearance-only; joint geometric+appearance clustering or a
  learned labeler is the path to real object semantics.
