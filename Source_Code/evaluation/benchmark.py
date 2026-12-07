"""Benchmark harness, guided-filter ablation, runtime profiler, and table exporters (TKT-07).

Programs strictly against ``RefocusPipelineProtocol`` via dependency injection so it has
zero coupling to concrete pipeline implementations during parallel Wave-2 development.
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from evaluation.metrics import evaluate_refocus
from refocus.config import REPO_ROOT
from refocus.interfaces import RefocusPipelineProtocol
from refocus.io_utils import load_image_rgb, validate_depth_map
from refocus.types import (
    BokehShape,
    DepthResult,
    FloatImage,
    FocusParams,
    MetricReport,
    RendererMethod,
)

DEFAULT_METHODS: tuple[RendererMethod, ...] = (
    "uniform",
    "naive_depth",
    "occlusion_layered",
    "gather_bokeh",
)

METHOD_DISPLAY_NAMES: dict[str, str] = {
    "uniform": "Uniform Blur",
    "naive_depth": "Naive Depth Blur",
    "occlusion_layered": "Occlusion-Aware Layered (Ours)",
    "gather_bokeh": "Gather Bokeh (Fast)",
}


def load_dataset_index(dataset_index_path: str | Path) -> dict[str, Any]:
    """Load and parse a Topic 07 ``dataset_index.json`` manifest."""
    path = Path(dataset_index_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset index not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_asset_path(raw_path: str | Path, base_dir: Path) -> Path:
    """Resolve a dataset relative path against ``base_dir`` (or ``REPO_ROOT`` fallback)."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    candidate = base_dir / p
    if candidate.exists():
        return candidate
    return REPO_ROOT / p


def _build_focus_params(
    scene_entry: dict[str, Any],
    focus_depth: float,
    method: RendererMethod,
    *,
    use_guided_refinement: bool = True,
    guided_radius: int = 8,
    guided_eps: float = 1e-3,
) -> FocusParams:
    """Construct ``FocusParams`` from a scene manifest's ``reference_optics`` if present."""
    ref_opt = scene_entry.get("reference_optics") or {}
    bokeh_raw = str(ref_opt.get("bokeh_shape", "disk"))
    bokeh_shape: BokehShape = bokeh_raw if bokeh_raw in ("gaussian", "disk", "hexagon") else "disk"  # type: ignore[assignment]
    return FocusParams(
        focus_depth=float(np.clip(focus_depth, 0.0, 1.0)),
        aperture=float(ref_opt.get("aperture", 1.0)),
        max_blur_radius=float(ref_opt.get("max_blur_radius", 20.0)),
        focal_range=float(ref_opt.get("focal_range", 0.05)),
        bokeh_shape=bokeh_shape,
        use_guided_refinement=bool(use_guided_refinement),
        guided_radius=int(guided_radius),
        guided_eps=float(guided_eps),
        method=method,
    )


def _load_gt_depth_result(
    gt_depth_path: Path,
    target_hw: tuple[int, int],
) -> DepthResult:
    """Load a ground-truth ``.npy`` disparity map into a ``DepthResult``."""
    raw = np.load(str(gt_depth_path)).astype(np.float32)
    if raw.shape != target_hw:
        raw = cv2.resize(raw, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
    depth = validate_depth_map(raw, expected_hw=target_hw)
    return DepthResult(
        raw_depth=depth,
        refined_depth=depth.copy(),
        model_name="ground_truth",
        device="cpu",
        inference_ms=0.0,
        from_cache=True,
    )


def run_benchmark_suite(
    pipeline: RefocusPipelineProtocol,
    dataset_index_path: str | Path,
    methods: Sequence[RendererMethod] = DEFAULT_METHODS,
    *,
    focus_presets: Sequence[str] = ("near", "far"),
    use_guided_refinement: bool = True,
    guided_radius: int = 8,
    guided_eps: float = 1e-3,
    scene_ids: Sequence[str] | None = None,
    use_gt_depth_for_synthetic: bool = False,
    max_side: int | None = None,
) -> list[MetricReport]:
    """Run quantitative evaluation across dataset scenes, focus presets, and renderers.

    Args:
        pipeline: Any object implementing ``RefocusPipelineProtocol``.
        dataset_index_path: Path to ``Assets/dataset_index.json``.
        methods: Sequence of renderer methods to compare.
        focus_presets: Focus preset keys (e.g., ``("near", "far")``) to evaluate per scene.
        use_guided_refinement: Whether to enable RGB-guided depth refinement.
        guided_radius: Guided filter window radius.
        guided_eps: Guided filter regularization constant.
        scene_ids: Optional subset of ``scene_id`` values to evaluate.
        use_gt_depth_for_synthetic: If True, use ground-truth ``gt_depth.npy`` on synthetic
            scenes instead of running neural depth estimation.
        max_side: Optional maximum image dimension for resizing on load.

    Returns:
        List of ``MetricReport`` entries, one per ``(scene, focus_preset, method)``.
    """
    index_path = Path(dataset_index_path)
    manifest = load_dataset_index(index_path)
    base_dir = index_path.resolve().parent.parent
    scenes: list[dict[str, Any]] = manifest.get("scenes", [])

    if scene_ids is not None:
        wanted = set(scene_ids)
        scenes = [s for s in scenes if s.get("scene_id") in wanted]

    reports: list[MetricReport] = []
    for scene in scenes:
        scene_id = str(scene["scene_id"])
        img_path = _resolve_asset_path(scene["image_path"], base_dir)
        image_rgb = load_image_rgb(img_path, max_side=max_side)
        h, w = image_rgb.shape[:2]

        gt_depth_raw = scene.get("gt_depth_path")
        if use_gt_depth_for_synthetic and gt_depth_raw:
            gt_depth_path = _resolve_asset_path(gt_depth_raw, base_dir)
            depth_res = _load_gt_depth_result(gt_depth_path, target_hw=(h, w))
        else:
            cache_key = f"{scene_id}_{w}x{h}"
            depth_res = pipeline.estimate_depth(
                image_rgb,
                cache_key=cache_key,
                refine=use_guided_refinement,
                guided_radius=guided_radius,
                guided_eps=guided_eps,
            )

        presets_map: dict[str, float] = scene.get("focus_presets") or {"near": 0.85, "far": 0.15}
        for preset_name in focus_presets:
            if preset_name not in presets_map:
                continue
            focus_depth = float(presets_map[preset_name])

            # Load ground-truth DoF image if available for this preset (e.g. gt_dof_near_path)
            gt_dof_rgb: FloatImage | None = None
            gt_dof_key = f"gt_dof_{preset_name}_path"
            if scene.get(gt_dof_key):
                gt_dof_path = _resolve_asset_path(scene[gt_dof_key], base_dir)
                if gt_dof_path.is_file():
                    gt_dof_rgb = load_image_rgb(gt_dof_path, max_side=max_side)
                    if gt_dof_rgb.shape[:2] != (h, w):
                        gt_dof_rgb = cv2.resize(gt_dof_rgb, (w, h), interpolation=cv2.INTER_AREA)
                        gt_dof_rgb = np.ascontiguousarray(np.clip(gt_dof_rgb, 0.0, 1.0), dtype=np.float32)

            base_params = _build_focus_params(
                scene,
                focus_depth=focus_depth,
                method=methods[0],
                use_guided_refinement=use_guided_refinement,
                guided_radius=guided_radius,
                guided_eps=guided_eps,
            )
            results = pipeline.compare_methods(
                image_rgb,
                base_params,
                methods,
                depth_result=depth_res,
            )

            for method in methods:
                res = results[method]
                report = evaluate_refocus(
                    image_rgb,
                    res.image_rgb,
                    res.depth_used,
                    res.coc_map,
                    scene_id=scene_id,
                    method=method,
                    focus_setting=preset_name,
                    use_guided_refinement=use_guided_refinement,
                    gt_dof_rgb=gt_dof_rgb,
                    render_ms=res.render_ms,
                    depth_ms=depth_res.inference_ms,
                )
                reports.append(report)

    return reports


def run_guided_filter_ablation(
    pipeline: RefocusPipelineProtocol,
    dataset_index_path: str | Path,
    methods: Sequence[RendererMethod] = ("occlusion_layered",),
    *,
    focus_presets: Sequence[str] = ("near",),
    scene_ids: Sequence[str] | None = None,
    guided_radius: int = 8,
    guided_eps: float = 1e-3,
    max_side: int | None = None,
) -> list[MetricReport]:
    """Compare ``use_guided_refinement=False`` vs ``True`` across scenes and methods."""
    reports_raw = run_benchmark_suite(
        pipeline,
        dataset_index_path,
        methods=methods,
        focus_presets=focus_presets,
        use_guided_refinement=False,
        guided_radius=guided_radius,
        guided_eps=guided_eps,
        scene_ids=scene_ids,
        use_gt_depth_for_synthetic=False,
        max_side=max_side,
    )
    reports_refined = run_benchmark_suite(
        pipeline,
        dataset_index_path,
        methods=methods,
        focus_presets=focus_presets,
        use_guided_refinement=True,
        guided_radius=guided_radius,
        guided_eps=guided_eps,
        scene_ids=scene_ids,
        use_gt_depth_for_synthetic=False,
        max_side=max_side,
    )
    return reports_raw + reports_refined


def _make_benchmark_image(width: int, height: int, base_image: FloatImage | None) -> FloatImage:
    """Create or resize a deterministic RGB test image for runtime benchmarking."""
    if base_image is not None:
        resized = cv2.resize(base_image, (width, height), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(np.clip(resized, 0.0, 1.0), dtype=np.float32)

    yy, xx = np.mgrid[0:height, 0:width]
    r = 0.5 + 0.4 * np.sin(xx * 0.08) * np.cos(yy * 0.08)
    g = 0.4 + 0.35 * np.cos(xx * 0.05 + yy * 0.03)
    b = 0.3 + 0.45 * np.sin((xx + yy) * 0.04)
    img = np.stack([r, g, b], axis=-1).astype(np.float32)
    return np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)


def run_runtime_benchmark(
    pipeline: RefocusPipelineProtocol,
    resolutions: Sequence[tuple[int, int]] = ((320, 240), (640, 480), (960, 720)),
    *,
    methods: Sequence[RendererMethod] = DEFAULT_METHODS,
    repeats: int = 2,
    base_image: FloatImage | None = None,
) -> list[dict[str, Any]]:
    """Profile depth estimation vs. refocus rendering latency across image resolutions.

    Args:
        pipeline: Any object implementing ``RefocusPipelineProtocol``.
        resolutions: Sequence of ``(width, height)`` tuples.
        methods: Renderer methods to time at each resolution.
        repeats: Number of timing repetitions averaged per measurement (>= 1).
        base_image: Optional source RGB image to resize instead of a synthetic pattern.

    Returns:
        List of dictionaries with ``width``, ``height``, ``resolution``, ``megapixels``,
        ``method``, ``depth_ms``, ``render_ms``, and ``total_ms``.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    rows: list[dict[str, Any]] = []
    for width, height in resolutions:
        img = _make_benchmark_image(int(width), int(height), base_image)

        depth_times: list[float] = []
        depth_res: DepthResult | None = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            depth_res = pipeline.estimate_depth(img, cache_key=None, refine=True)
            elapsed = (time.perf_counter() - t0) * 1000.0
            depth_times.append(depth_res.inference_ms if depth_res.inference_ms > 0.0 else elapsed)

        assert depth_res is not None
        mean_depth_ms = float(np.mean(depth_times))

        for method in methods:
            params = FocusParams(
                focus_depth=0.75,
                aperture=1.0,
                max_blur_radius=20.0,
                focal_range=0.05,
                method=method,
            )
            render_times: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                res = pipeline.refocus(img, params, depth_result=depth_res)
                elapsed = (time.perf_counter() - t0) * 1000.0
                render_times.append(res.render_ms if res.render_ms > 0.0 else elapsed)

            mean_render_ms = float(np.mean(render_times))
            rows.append(
                {
                    "width": int(width),
                    "height": int(height),
                    "resolution": f"{int(width)}x{int(height)}",
                    "megapixels": float(width * height) / 1e6,
                    "method": str(method),
                    "depth_ms": mean_depth_ms,
                    "render_ms": mean_render_ms,
                    "total_ms": mean_depth_ms + mean_render_ms,
                }
            )

    return rows


def aggregate_reports_by_method(reports: Sequence[MetricReport]) -> list[dict[str, Any]]:
    """Group ``MetricReport`` entries by ``(method, use_guided_refinement)`` and average."""
    groups: dict[tuple[str, bool], list[MetricReport]] = defaultdict(list)
    for r in reports:
        groups[(r.method, r.use_guided_refinement)].append(r)

    summary: list[dict[str, Any]] = []
    for (method, guided), items in groups.items():
        full_psnrs = [x.full_ref_psnr_db for x in items if x.full_ref_psnr_db is not None]
        full_ssims = [x.full_ref_ssim for x in items if x.full_ref_ssim is not None]
        summary.append(
            {
                "method": method,
                "use_guided_refinement": guided,
                "count": len(items),
                "boundary_bleeding_index": float(np.mean([x.boundary_bleeding_index for x in items])),
                "boundary_bleeding_std": float(np.std([x.boundary_bleeding_index for x in items])),
                "halo_gradient_error": float(np.mean([x.halo_gradient_error for x in items])),
                "halo_gradient_std": float(np.std([x.halo_gradient_error for x in items])),
                "in_focus_sharpness_ratio": float(np.mean([x.in_focus_sharpness_ratio for x in items])),
                "in_focus_psnr_db": float(np.mean([x.in_focus_psnr_db for x in items])),
                "in_focus_ssim": float(np.mean([x.in_focus_ssim for x in items])),
                "blur_depth_correlation": float(np.mean([x.blur_depth_correlation for x in items])),
                "full_ref_psnr_db": float(np.mean(full_psnrs)) if full_psnrs else None,
                "full_ref_ssim": float(np.mean(full_ssims)) if full_ssims else None,
                "render_ms": float(np.mean([x.render_ms for x in items])),
                "depth_ms": float(np.mean([x.depth_ms for x in items])),
            }
        )
    return summary


def save_metrics_csv(reports: Sequence[MetricReport], path: str | Path) -> Path:
    """Serialize a sequence of ``MetricReport`` objects to a CSV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "scene_id",
        "method",
        "focus_setting",
        "use_guided_refinement",
        "boundary_bleeding_index",
        "halo_gradient_error",
        "in_focus_sharpness_ratio",
        "in_focus_psnr_db",
        "in_focus_ssim",
        "blur_depth_correlation",
        "full_ref_psnr_db",
        "full_ref_ssim",
        "render_ms",
        "depth_ms",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in reports:
            writer.writerow(
                {
                    "scene_id": r.scene_id,
                    "method": r.method,
                    "focus_setting": r.focus_setting,
                    "use_guided_refinement": r.use_guided_refinement,
                    "boundary_bleeding_index": f"{r.boundary_bleeding_index:.6f}",
                    "halo_gradient_error": f"{r.halo_gradient_error:.6f}",
                    "in_focus_sharpness_ratio": f"{r.in_focus_sharpness_ratio:.6f}",
                    "in_focus_psnr_db": f"{r.in_focus_psnr_db:.4f}",
                    "in_focus_ssim": f"{r.in_focus_ssim:.6f}",
                    "blur_depth_correlation": f"{r.blur_depth_correlation:.6f}",
                    "full_ref_psnr_db": "" if r.full_ref_psnr_db is None else f"{r.full_ref_psnr_db:.4f}",
                    "full_ref_ssim": "" if r.full_ref_ssim is None else f"{r.full_ref_ssim:.6f}",
                    "render_ms": f"{r.render_ms:.3f}",
                    "depth_ms": f"{r.depth_ms:.3f}",
                }
            )
    return out_path


def format_markdown_table(
    reports: Sequence[MetricReport],
    *,
    aggregate: bool = False,
) -> str:
    """Format evaluation metrics as a clean GitHub-flavored Markdown table."""
    if not reports:
        return "| Method | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"

    if aggregate:
        rows = aggregate_reports_by_method(reports)
        header = (
            "| Method | Guided | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | "
            "Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |"
        )
        sep = "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        lines = [header, sep]
        for row in rows:
            name = METHOD_DISPLAY_NAMES.get(row["method"], row["method"])
            guided = "Yes" if row["use_guided_refinement"] else "No"
            lines.append(
                f"| {name} | {guided} | {row['boundary_bleeding_index']:.4f} | "
                f"{row['halo_gradient_error']:.4f} | {row['in_focus_sharpness_ratio']:.3f} | "
                f"{row['in_focus_psnr_db']:.2f} | {row['in_focus_ssim']:.4f} | "
                f"{row['blur_depth_correlation']:.3f} | {row['render_ms']:.1f} |"
            )
        return "\n".join(lines)

    header = (
        "| Scene | Focus | Method | Guided | Bleeding (↓) | Halo Grad (↓) | Sharp Ratio | "
        "Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur-Depth ρ (↑) | Render (ms) |"
    )
    sep = "| --- | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for r in reports:
        name = METHOD_DISPLAY_NAMES.get(r.method, r.method)
        guided = "Yes" if r.use_guided_refinement else "No"
        lines.append(
            f"| {r.scene_id} | {r.focus_setting} | {name} | {guided} | "
            f"{r.boundary_bleeding_index:.4f} | {r.halo_gradient_error:.4f} | "
            f"{r.in_focus_sharpness_ratio:.3f} | {r.in_focus_psnr_db:.2f} | "
            f"{r.in_focus_ssim:.4f} | {r.blur_depth_correlation:.3f} | {r.render_ms:.1f} |"
        )
    return "\n".join(lines)


def _escape_latex(text: str) -> str:
    """Escape LaTeX special characters in table labels."""
    return text.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def format_latex_table(
    reports: Sequence[MetricReport],
    *,
    caption: str = "Quantitative comparison of refocusing methods across benchmark scenes.",
    label: str = "tab:quantitative_eval",
    aggregate: bool = True,
) -> str:
    """Generate a publication-ready IEEE two-column LaTeX table (``booktabs`` style)."""
    rows = aggregate_reports_by_method(reports) if aggregate else [
        {
            "method": f"{r.scene_id} ({r.method})",
            "use_guided_refinement": r.use_guided_refinement,
            "boundary_bleeding_index": r.boundary_bleeding_index,
            "halo_gradient_error": r.halo_gradient_error,
            "in_focus_sharpness_ratio": r.in_focus_sharpness_ratio,
            "in_focus_psnr_db": r.in_focus_psnr_db,
            "in_focus_ssim": r.in_focus_ssim,
            "blur_depth_correlation": r.blur_depth_correlation,
            "render_ms": r.render_ms,
        }
        for r in reports
    ]

    best_bleed = min((r["boundary_bleeding_index"] for r in rows), default=None)
    best_halo = min((r["halo_gradient_error"] for r in rows), default=None)
    best_psnr = max((r["in_focus_psnr_db"] for r in rows), default=None)
    best_ssim = max((r["in_focus_ssim"] for r in rows), default=None)
    best_corr = max((r["blur_depth_correlation"] for r in rows), default=None)
    best_sharp = min((abs(r["in_focus_sharpness_ratio"] - 1.0) for r in rows), default=None)

    def _fmt(val: float, best: float | None, fmt_str: str, tol: float = 1e-6) -> str:
        s = format(val, fmt_str)
        if best is not None and abs(val - best) <= tol:
            return f"\\textbf{{{s}}}"
        return s

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & Bleeding $\downarrow$ & Halo Grad. $\downarrow$ & Sharpness ($\approx 1$) & Focus PSNR (dB) $\uparrow$ & Focus SSIM $\uparrow$ & Blur--Depth $\rho$ $\uparrow$ & Time (ms) \\",
        r"\midrule",
    ]

    for row in rows:
        raw_name = METHOD_DISPLAY_NAMES.get(row["method"], row["method"])
        if not row["use_guided_refinement"]:
            raw_name = f"{raw_name} (No Guided)"
        name = _escape_latex(raw_name)
        sharp_val = row["in_focus_sharpness_ratio"]
        sharp_str = format(sharp_val, ".3f")
        if best_sharp is not None and abs(abs(sharp_val - 1.0) - best_sharp) <= 1e-6:
            sharp_str = f"\\textbf{{{sharp_str}}}"

        lines.append(
            f"{name} & "
            f"{_fmt(row['boundary_bleeding_index'], best_bleed, '.4f')} & "
            f"{_fmt(row['halo_gradient_error'], best_halo, '.4f')} & "
            f"{sharp_str} & "
            f"{_fmt(row['in_focus_psnr_db'], best_psnr, '.2f')} & "
            f"{_fmt(row['in_focus_ssim'], best_ssim, '.4f')} & "
            f"{_fmt(row['blur_depth_correlation'], best_corr, '.3f')} & "
            f"{row['render_ms']:.1f} \\\\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines)


__all__ = [
    "DEFAULT_METHODS",
    "METHOD_DISPLAY_NAMES",
    "load_dataset_index",
    "run_benchmark_suite",
    "run_guided_filter_ablation",
    "run_runtime_benchmark",
    "aggregate_reports_by_method",
    "save_metrics_csv",
    "format_markdown_table",
    "format_latex_table",
]
