#!/usr/bin/env python3
"""Command-line entry point for the 3D scene reconstruction pipeline.

Usage
-----
    python main.py --demo                 # self-contained spinning-box demo
    python main.py --demo --no-video      # skip writing/decoding the mp4
    python main.py --video path/to.mp4    # reconstruct from a real video
    python main.py --video frames_dir/    # ...or a directory of images

The ``--demo`` path generates a synthetic video of a spinning colored box,
runs it through Frame Extraction -> Feature/Depth Estimation -> Point-cloud
Aggregation, and writes a colored ``outputs/reconstruction.ply`` (plus
``outputs/scene.obj``) that opens directly in MeshLab / CloudCompare / web
viewers.

Operator triggers
-----------------
Per the project brief, execution pauses and prints an exact state block if a
heavy-dependency import fails (trigger 1) or a single reconstruction step
exceeds a 2-minute budget (trigger 3).
"""

from __future__ import annotations

import argparse
import sys
import time

# Any single pipeline step exceeding this wall-clock budget is a trigger-3 stop.
STEP_TIMEOUT_SECONDS = 120.0


def _pause_and_report(trigger: str, details: str, state_block: str) -> "NoReturn":
    """Print an exact state/error block to stdout and stop (operator assist)."""
    bar = "=" * 72
    print(f"\n{bar}")
    print(f"!! PAUSED - OPERATOR ASSISTANCE REQUIRED ({trigger})")
    print(bar)
    print(details.rstrip())
    print("\n--- STATE ---")
    print(state_block.rstrip())
    print(bar)
    sys.exit(2)


def _import_pipeline():
    """Import heavy dependencies, converting failures into a trigger-1 stop."""
    try:
        import numpy  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        _pause_and_report(
            "TRIGGER 1: DEPENDENCY/COMPILATION FAILURE",
            "Failed to import numpy, the one hard dependency of this pipeline.",
            f"ImportError: {exc}\nSuggested fix: pip install numpy",
        )
    try:
        from reconstruction import pipeline
        return pipeline
    except Exception as exc:  # pragma: no cover - environment dependent
        _pause_and_report(
            "TRIGGER 1: DEPENDENCY/COMPILATION FAILURE",
            "Failed to import the reconstruction package.",
            f"ImportError: {exc}",
        )


def _guard_timeout(step_name: str, started: float) -> None:
    elapsed = time.time() - started
    if elapsed > STEP_TIMEOUT_SECONDS:  # pragma: no cover - timing dependent
        _pause_and_report(
            "TRIGGER 3: OPTIMIZATION TIMEOUT",
            f"Step '{step_name}' exceeded the {STEP_TIMEOUT_SECONDS:.0f}s budget.",
            f"elapsed={elapsed:.1f}s",
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Video -> 3D point cloud reconstruction pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true",
                      help="run the self-contained synthetic spinning-box demo")
    mode.add_argument("--video", metavar="PATH",
                      help="reconstruct from a video file or image directory")
    p.add_argument("--num-frames", type=int, default=24,
                   help="number of synthetic frames (demo only)")
    p.add_argument("--noise", type=float, default=0.4,
                   help="synthetic feature noise in pixels (demo only)")
    p.add_argument("--no-video", action="store_true",
                   help="do not write/decode an mp4 artifact in the demo")
    p.add_argument("--backend", choices=["numpy", "opencv"], default="numpy",
                   help="geometry back-end for pose/PnP solving")
    p.add_argument("--output-dir", default="outputs",
                   help="directory for the .ply / .obj outputs")
    p.add_argument("--step", type=int, default=1,
                   help="frame subsampling stride")
    p.add_argument("--max-frames", type=int, default=0,
                   help="cap on the number of frames (0 = all)")
    p.add_argument("--seed", type=int, default=0, help="random seed")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    pipeline = _import_pipeline()

    config = pipeline.PipelineConfig(
        step=args.step,
        max_frames=args.max_frames,
        geometry_backend=args.backend,
        output_dir=args.output_dir,
    )

    started = time.time()
    if args.demo:
        video_path = None if args.no_video else f"{args.output_dir}/spinning_box.mp4"
        result = pipeline.run_synthetic_demo(
            config=config,
            num_frames=args.num_frames,
            noise_px=args.noise,
            write_video_path=video_path,
            seed=args.seed,
        )
    else:
        result = pipeline.run_from_video(args.video, config=config)
    _guard_timeout("reconstruction", started)

    _print_summary(result)
    return 0


def _print_summary(result) -> None:
    bar = "-" * 72
    print(f"\n{bar}")
    print("RECONSTRUCTION SUMMARY")
    print(bar)
    print(f"frames used            : {result.num_frames}")
    print(f"feature tracks         : {result.num_tracks}")
    print(f"cameras registered     : {len(result.reconstruction.cameras)}")
    print(f"3D points              : {len(result.cloud)}")
    print(f"mean reprojection error: {result.reconstruction.mean_reprojection_error:.3f} px")
    if result.alignment_rmse is not None:
        print(f"RMSE vs ground truth   : {result.alignment_rmse:.4f} "
              f"(similarity scale {result.alignment_scale:.3f})")
    lo, hi = result.cloud.bounds
    print(f"bounding box (min)     : [{lo[0]:.2f} {lo[1]:.2f} {lo[2]:.2f}]")
    print(f"bounding box (max)     : [{hi[0]:.2f} {hi[1]:.2f} {hi[2]:.2f}]")
    print(f"PLY output             : {result.ply_path}")
    print(f"OBJ output             : {result.obj_path}")
    segments = result.extras.get("segments") if result.extras else None
    if segments:
        planar = sum(1 for s in segments if s.flatness < 0.01)
        print(f"geometry<->semantics   : {len(segments)} color segments, "
              f"{planar} map to planar faces")
    print(bar)
    print("Open the .ply in MeshLab / CloudCompare or an online PLY viewer.")


if __name__ == "__main__":
    raise SystemExit(main())
