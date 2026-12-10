"""Command-Line Interface for AI-Assisted Depth-Aware Refocusing (Topic 07 — TKT-06).

Examples:
    Single-image refocus:
        python Source_Code/cli.py refocus --input img.jpg --output out.png \\
            --focus-depth 0.8 --aperture 1.2 --method occlusion_layered --save-maps

    Multi-method comparison:
        python Source_Code/cli.py compare --input img.jpg --output-dir out_dir \\
            --focus-depth 0.85 --methods uniform naive_depth occlusion_layered gather_bokeh

    Offline smoke test (no model download):
        python Source_Code/cli.py refocus --input img.jpg --output out.png --mock-depth
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

# Ensure Source_Code/ is importable regardless of current working directory
_SOURCE_DIR = str(Path(__file__).resolve().parent)
if _SOURCE_DIR not in sys.path:
    sys.path.insert(0, _SOURCE_DIR)

from refocus.config import DEFAULT_DEVICE, SUPPORTED_DEPTH_MODELS  # noqa: E402
from refocus.depth import MockDepthEstimator  # noqa: E402
from refocus.io_utils import (  # noqa: E402
    coc_to_colormap,
    depth_to_colormap,
    load_image_rgb,
    save_image_rgb,
)
from refocus.pipeline import RefocusPipeline  # noqa: E402
from refocus.renderers.registry import list_renderers  # noqa: E402
from refocus.types import FocusParams  # noqa: E402


def _add_shared_optics_args(parser: argparse.ArgumentParser) -> None:
    """Attach common optical, depth-model, and refinement arguments to a subparser."""
    parser.add_argument(
        "--focus-depth",
        type=float,
        default=0.5,
        help="Normalized focus disparity in [0.0, 1.0] where 1.0 = nearest (default: 0.5).",
    )
    parser.add_argument(
        "--focus-point",
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="Optional (x, y) pixel coordinates to sample focus depth from (overrides --focus-depth).",
    )
    parser.add_argument(
        "--aperture",
        type=float,
        default=1.0,
        help="Aperture scale factor >= 0 (default: 1.0).",
    )
    parser.add_argument(
        "--max-blur",
        type=float,
        default=24.0,
        help="Maximum Circle of Confusion radius in pixels (default: 24.0).",
    )
    parser.add_argument(
        "--focal-range",
        type=float,
        default=0.025,
        help="In-focus dead-zone half-width in [0.0, 1.0] (default: 0.025).",
    )
    parser.add_argument(
        "--shape",
        choices=("gaussian", "disk", "hexagon"),
        default="disk",
        help="Bokeh aperture PSF shape (default: disk).",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=12,
        help="Number of depth strata for layered renderers (default: 12).",
    )
    parser.add_argument(
        "--highlight-boost",
        type=float,
        default=0.0,
        help="Specular highlight boost factor >= 0 (default: 0.0).",
    )
    parser.add_argument(
        "--no-guided-refinement",
        action="store_true",
        help="Disable RGB-guided depth refinement (use raw estimated depth).",
    )
    parser.add_argument(
        "--guided-radius",
        type=int,
        default=5,
        help="Guided filter window radius in pixels (default: 5).",
    )
    parser.add_argument(
        "--guided-eps",
        type=float,
        default=2e-3,
        help="Guided filter regularization epsilon > 0 (default: 2e-3).",
    )
    parser.add_argument(
        "--subject-lock",
        action="store_true",
        help="Enable AI Subject-Aware Focus Lock (Hybrid Mask R-CNN + SlimSAM) at --focus-point.",
    )
    parser.add_argument(
        "--save-maps",
        action="store_true",
        help="Also save Inferno depth map, diverging CoC map, and optional subject mask PNGs.",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=None,
        help="Optional maximum image side length for downscaling on load.",
    )
    parser.add_argument(
        "--model-key",
        choices=tuple(sorted(SUPPORTED_DEPTH_MODELS.keys())),
        default="v2-base",
        help="Depth Anything V2 checkpoint key (default: v2-base).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        help=f"Inference device (default: {DEFAULT_DEVICE}).",
    )
    parser.add_argument(
        "--mock-depth",
        action="store_true",
        help="Use deterministic offline MockDepthEstimator instead of Depth Anything V2.",
    )
    parser.add_argument(
        "--mock-mode",
        choices=("gradient", "radial", "edge"),
        default="radial",
        help="Synthetic depth pattern for --mock-depth (default: radial).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    methods = tuple(list_renderers())
    parser = argparse.ArgumentParser(
        prog="refocus-cli",
        description="AI-Assisted Depth-Aware Post-Capture Refocusing CLI (Topic 07).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: refocus
    p_refocus = subparsers.add_parser(
        "refocus",
        help="Refocus a single RGB image using a chosen rendering method.",
    )
    p_refocus.add_argument("--input", required=True, type=Path, help="Input RGB image path.")
    p_refocus.add_argument("--output", required=True, type=Path, help="Output PNG/image path.")
    p_refocus.add_argument(
        "--method",
        choices=methods,
        default="occlusion_layered",
        help="Refocusing renderer method (default: occlusion_layered).",
    )
    _add_shared_optics_args(p_refocus)

    # Subcommand: compare
    p_compare = subparsers.add_parser(
        "compare",
        help="Estimate depth once and compare multiple refocusing methods on the same image.",
    )
    p_compare.add_argument("--input", required=True, type=Path, help="Input RGB image path.")
    p_compare.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory where per-method outputs will be written.",
    )
    p_compare.add_argument(
        "--methods",
        nargs="+",
        choices=methods,
        default=list(methods),
        help="Renderer methods to compare (default: all registered methods).",
    )
    _add_shared_optics_args(p_compare)

    return parser


def _build_pipeline(args: argparse.Namespace) -> RefocusPipeline:
    if args.mock_depth:
        estimator = MockDepthEstimator(mode=args.mock_mode)
        return RefocusPipeline(depth_estimator=estimator, device=args.device)
    return RefocusPipeline(model_key=args.model_key, device=args.device)


def _build_params(args: argparse.Namespace, method: str) -> FocusParams:
    focus_point = (int(args.focus_point[0]), int(args.focus_point[1])) if args.focus_point else None
    return FocusParams(
        focus_depth=float(args.focus_depth),
        focus_point=focus_point,
        aperture=float(args.aperture),
        max_blur_radius=float(args.max_blur),
        focal_range=float(args.focal_range),
        bokeh_shape=args.shape,
        num_layers=int(args.num_layers),
        highlight_boost=float(args.highlight_boost),
        use_guided_refinement=not bool(args.no_guided_refinement),
        guided_radius=int(args.guided_radius),
        guided_eps=float(args.guided_eps),
        subject_lock=bool(args.subject_lock),
        method=method,  # type: ignore[arg-type]
    )


def _run_refocus(args: argparse.Namespace) -> int:
    image_rgb = load_image_rgb(args.input, max_side=args.max_side)
    pipeline = _build_pipeline(args)
    params = _build_params(args, method=args.method)

    result = pipeline.refocus(image_rgb, params)
    out_path = save_image_rgb(result.image_rgb, args.output)

    locked = result.metadata.get("locked_subject_label")
    lock_info = f" subject={locked}" if locked else ""
    print(
        f"[refocus] method={result.method} focus_depth={result.params.focus_depth:.3f} "
        f"guided={result.params.use_guided_refinement}{lock_info} render_ms={result.render_ms:.1f} -> {out_path}"
    )

    if args.save_maps:
        depth_path = out_path.with_name(f"{out_path.stem}_depth.png")
        coc_path = out_path.with_name(f"{out_path.stem}_coc.png")
        save_image_rgb(depth_to_colormap(result.depth_used), depth_path)
        save_image_rgb(coc_to_colormap(result.coc_map, result.params.max_blur_radius), coc_path)
        subj_mask = result.metadata.get("subject_mask")
        if subj_mask is not None:
            import numpy as np

            mask_path = out_path.with_name(f"{out_path.stem}_subject_mask.png")
            mask_rgb = np.repeat(np.clip(subj_mask, 0.0, 1.0)[..., None], 3, axis=-1).astype(np.float32)
            save_image_rgb(mask_rgb, mask_path)
            print(f"[refocus] saved maps -> {depth_path}, {coc_path}, {mask_path}")
        else:
            print(f"[refocus] saved maps -> {depth_path}, {coc_path}")

    return 0


def _run_compare(args: argparse.Namespace) -> int:
    image_rgb = load_image_rgb(args.input, max_side=args.max_side)
    pipeline = _build_pipeline(args)
    base_params = _build_params(args, method=args.methods[0])

    results = pipeline.compare_methods(image_rgb, base_params, methods=args.methods)

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    first_result = None
    for method, result in results.items():
        if first_result is None:
            first_result = result
        out_path = save_image_rgb(result.image_rgb, output_dir / f"{method}.png")
        print(
            f"[compare] method={method:<18s} focus_depth={result.params.focus_depth:.3f} "
            f"render_ms={result.render_ms:6.1f} -> {out_path}"
        )

    if args.save_maps and first_result is not None:
        depth_path = output_dir / "depth.png"
        coc_path = output_dir / "coc.png"
        save_image_rgb(depth_to_colormap(first_result.depth_used), depth_path)
        save_image_rgb(
            coc_to_colormap(first_result.coc_map, first_result.params.max_blur_radius),
            coc_path,
        )
        print(f"[compare] saved maps -> {depth_path}, {coc_path}")

    return 0


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject invalid inputs up front with a clean argparse error (exit code 2)."""
    if not args.input.is_file():
        parser.error(f"--input file not found: {args.input}")
    if args.max_side is not None and args.max_side < 1:
        parser.error(f"--max-side must be >= 1, got {args.max_side}")
    if args.focus_point is not None and min(args.focus_point) < 0:
        parser.error(f"--focus-point coordinates must be >= 0, got {tuple(args.focus_point)}")
    method = args.method if args.command == "refocus" else args.methods[0]
    try:
        _build_params(args, method=method)
    except ValueError as exc:
        parser.error(str(exc))
    if args.subject_lock and args.focus_point is None:
        print(
            "[warning] --subject-lock needs --focus-point X Y to know which subject to lock; "
            "falling back to plain depth-plane focus.",
            file=sys.stderr,
        )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning an integer exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    _validate_args(parser, args)
    if args.command == "refocus":
        return _run_refocus(args)
    if args.command == "compare":
        return _run_compare(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
