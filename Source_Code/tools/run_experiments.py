"""Reproducible experimental campaign runner for Topic 07 (TKT-09 / v2.0).

Executes all five benchmark suites deterministically on CPU using the real
``DepthAnythingV2Estimator`` (``Depth-Anything-V2-Base-hf`` default plus
``Depth-Anything-V2-Small-hf`` runtime comparison) and Hybrid ``Mask R-CNN + SlimSAM``
Subject Focus Lock, writing all authentic, measured CSV/Markdown/LaTeX tables,
300-DPI IEEE figures, and reproducibility metadata into ``Results/``.

Usage:
    python Source_Code/tools/run_experiments.py
"""

from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Ensure Source_Code/ is importable when invoked as a standalone script
_SCRIPT_PATH = Path(__file__).resolve()
_SOURCE_DIR = _SCRIPT_PATH.parent.parent
_REPO_ROOT = _SOURCE_DIR.parent
if str(_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(_SOURCE_DIR))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

from evaluation.benchmark import (  # noqa: E402
    DEFAULT_METHODS,
    METHOD_DISPLAY_NAMES,
    aggregate_reports_by_method,
    format_latex_table,
    format_markdown_table,
    load_dataset_index,
    run_benchmark_suite,
    run_guided_filter_ablation,
    save_metrics_csv,
)
from evaluation.plotting import (  # noqa: E402
    generate_ablation_and_metrics_charts,
    generate_boundary_crop_figure,
    generate_comparison_figure,
    generate_focus_sweep_figure,
)
from refocus.config import (  # noqa: E402
    ASSETS_DIR,
    DEFAULT_DEVICE,
    RESULTS_DIR,
    SUPPORTED_DEPTH_MODELS,
)
from refocus.depth import DepthAnythingV2Estimator  # noqa: E402
from refocus.io_utils import load_image_rgb, validate_depth_map  # noqa: E402
from refocus.pipeline import RefocusPipeline  # noqa: E402
from refocus.types import DepthResult, FocusParams, MetricReport, RendererMethod  # noqa: E402

DATASET_INDEX_PATH = ASSETS_DIR / "dataset_index.json"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
MANIFEST_PATH = RESULTS_DIR / "experiment_manifest.json"
PRIMARY_MODEL_KEY = "v2-base"
PRIMARY_MODEL_ID = SUPPORTED_DEPTH_MODELS[PRIMARY_MODEL_KEY]
GUIDED_RADIUS = 5
GUIDED_EPS = 2e-3
RUNTIME_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (480, 320),
    (720, 480),
    (960, 640),
)


def _read_git_head_sha(repo_root: Path) -> str:
    """Read the current git commit hash from ``.git/HEAD`` without invoking git."""
    head_file = repo_root / ".git" / "HEAD"
    if not head_file.is_file():
        return "unknown"
    try:
        head_text = head_file.read_text(encoding="utf-8").strip()
        if head_text.startswith("ref:"):
            ref_path = repo_root / ".git" / head_text.split(":", 1)[1].strip()
            if ref_path.is_file():
                return ref_path.read_text(encoding="utf-8").strip()
            packed_refs = repo_root / ".git" / "packed-refs"
            if packed_refs.is_file():
                ref_name = head_text.split(":", 1)[1].strip()
                for line in packed_refs.read_text(encoding="utf-8").splitlines():
                    if not line.startswith("#") and line.endswith(ref_name):
                        return line.split()[0]
        return head_text
    except OSError:
        return "unknown"


def _read_git_dirty(repo_root: Path) -> bool | None:
    """Return True if tracked files differ from HEAD (results came from uncommitted code)."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(out.strip())


def _save_summary_by_method_csv(summary_rows: list[dict[str, Any]], path: Path) -> Path:
    """Save aggregated method-level metrics to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "display_name",
        "use_guided_refinement",
        "count",
        "boundary_bleeding_index",
        "boundary_bleeding_std",
        "halo_gradient_error",
        "halo_gradient_std",
        "in_focus_sharpness_ratio",
        "in_focus_psnr_db",
        "in_focus_ssim",
        "blur_depth_correlation",
        "full_ref_psnr_db",
        "full_ref_ssim",
        "render_ms",
        "depth_ms",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(
                {
                    "method": row["method"],
                    "display_name": METHOD_DISPLAY_NAMES.get(row["method"], row["method"]),
                    "use_guided_refinement": row["use_guided_refinement"],
                    "count": row["count"],
                    "boundary_bleeding_index": f"{row['boundary_bleeding_index']:.6f}",
                    "boundary_bleeding_std": f"{row['boundary_bleeding_std']:.6f}",
                    "halo_gradient_error": f"{row['halo_gradient_error']:.6f}",
                    "halo_gradient_std": f"{row['halo_gradient_std']:.6f}",
                    "in_focus_sharpness_ratio": f"{row['in_focus_sharpness_ratio']:.6f}",
                    "in_focus_psnr_db": f"{row['in_focus_psnr_db']:.4f}",
                    "in_focus_ssim": f"{row['in_focus_ssim']:.6f}",
                    "blur_depth_correlation": f"{row['blur_depth_correlation']:.6f}",
                    "full_ref_psnr_db": (
                        "" if row["full_ref_psnr_db"] is None else f"{row['full_ref_psnr_db']:.4f}"
                    ),
                    "full_ref_ssim": (
                        "" if row["full_ref_ssim"] is None else f"{row['full_ref_ssim']:.6f}"
                    ),
                    "render_ms": f"{row['render_ms']:.3f}",
                    "depth_ms": f"{row['depth_ms']:.3f}",
                }
            )
    return path


def _save_runtime_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    """Save CPU runtime latency benchmark rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "width",
        "height",
        "resolution",
        "megapixels",
        "method",
        "depth_cold_ms",
        "depth_cached_ms",
        "depth_small_cold_ms",
        "depth_small_cached_ms",
        "depth_ms",
        "render_ms",
        "total_cold_ms",
        "total_cached_ms",
        "total_ms",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "width": row["width"],
                    "height": row["height"],
                    "resolution": row["resolution"],
                    "megapixels": f"{row['megapixels']:.4f}",
                    "method": row["method"],
                    "depth_cold_ms": f"{row['depth_cold_ms']:.3f}",
                    "depth_cached_ms": f"{row['depth_cached_ms']:.3f}",
                    "depth_small_cold_ms": f"{row['depth_small_cold_ms']:.3f}",
                    "depth_small_cached_ms": f"{row['depth_small_cached_ms']:.3f}",
                    "depth_ms": f"{row['depth_ms']:.3f}",
                    "render_ms": f"{row['render_ms']:.3f}",
                    "total_cold_ms": f"{row['total_cold_ms']:.3f}",
                    "total_cached_ms": f"{row['total_cached_ms']:.3f}",
                    "total_ms": f"{row['total_ms']:.3f}",
                }
            )
    return path


def _load_scene_entry(manifest: dict[str, Any], scene_id: str) -> dict[str, Any]:
    for s in manifest["scenes"]:
        if s["scene_id"] == scene_id:
            return s
    raise KeyError(f"Scene not found in dataset_index.json: {scene_id}")


def _load_gt_depth(scene_entry: dict[str, Any], target_hw: tuple[int, int]) -> DepthResult:
    gt_path = _REPO_ROOT / scene_entry["gt_depth_path"]
    raw = np.load(str(gt_path)).astype(np.float32)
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


def _generate_bokeh_shapes_figure(
    pipeline: RefocusPipeline,
    manifest: dict[str, Any],
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """Generate a 300-DPI figure comparing Gaussian, Disk, and Hexagon bokeh shapes.

    Row 1: Full-frame near-focus renders of ``syn_02_bokeh_lights`` (28 specular lights).
    Row 2: 3.5x zoomed specular-highlight crops showing circular vs hexagonal bokeh disks.
    """
    scene = _load_scene_entry(manifest, "syn_02_bokeh_lights")
    img = load_image_rgb(_REPO_ROOT / scene["image_path"])
    h, w = img.shape[:2]
    depth_res = _load_gt_depth(scene, target_hw=(h, w))

    shapes: list[tuple[str, str]] = [
        ("gaussian", "Gaussian PSF"),
        ("disk", "Circular Disk PSF"),
        ("hexagon", "Hexagonal Blade PSF"),
    ]
    renders: list[tuple[str, np.ndarray]] = [("Input RGB", img)]
    for shape_key, label in shapes:
        params = FocusParams(
            focus_depth=float(scene["focus_presets"]["near"]),
            aperture=1.0,
            max_blur_radius=22.0,
            focal_range=0.05,
            bokeh_shape=shape_key,  # type: ignore[arg-type]
            highlight_boost=1.4,
            use_guided_refinement=True,
            method="occlusion_layered",
        )
        res = pipeline.refocus(img, params, depth_result=depth_res)
        renders.append((label, res.image_rgb))

    # Crop region containing multiple bright specular point lights in the upper-right sky
    y0, y1 = int(h * 0.08), int(h * 0.44)
    x0, x1 = int(w * 0.56), int(w * 0.94)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "font.size": 9,
            "axes.titlesize": 9.5,
            "figure.titlesize": 10.5,
        }
    )
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.6))
    for col, (label, panel_img) in enumerate(renders):
        # Row 0: Full frame
        ax_top = axes[0, col]
        ax_top.imshow(np.clip(panel_img, 0.0, 1.0))
        ax_top.set_title(label, pad=4, fontweight="bold" if col > 0 else "normal")
        ax_top.set_axis_off()
        if col == 0:
            rect = plt.Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                linewidth=1.5,
                edgecolor="#FFDD00",
                facecolor="none",
            )
            ax_top.add_patch(rect)

        # Row 1: Zoomed specular highlight crop
        ax_bot = axes[1, col]
        ax_bot.imshow(np.clip(panel_img[y0:y1, x0:x1], 0.0, 1.0))
        ax_bot.set_title(f"{label} (Zoom)", pad=3, fontsize=8.5)
        for spine in ax_bot.spines.values():
            spine.set_edgecolor("#FFDD00")
            spine.set_linewidth(1.1)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])

    fig.suptitle(
        "Aperture Bokeh Shape Comparison on Specular Highlights (Occlusion-Aware Layered)",
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(pad=0.65, w_pad=0.95, h_pad=0.75, rect=(0.0, 0.0, 1.0, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _run_cpu_runtime_benchmark(
    pipeline: RefocusPipeline,
    base_image: np.ndarray,
    resolutions: tuple[tuple[int, int], ...] = RUNTIME_RESOLUTIONS,
    methods: tuple[RendererMethod, ...] = DEFAULT_METHODS,
    repeats: int = 2,
) -> list[dict[str, Any]]:
    """Profile steady-state cold vs cached CPU latency for v2-base, v2-small, and all 4 renderers."""
    cold_base_est = DepthAnythingV2Estimator(
        model_key="v2-base",
        device=DEFAULT_DEVICE,
        use_disk_cache=False,
        max_memory_items=1,
    )
    cold_base_pipe = RefocusPipeline(depth_estimator=cold_base_est, device=DEFAULT_DEVICE)

    cold_small_est = DepthAnythingV2Estimator(
        model_key="v2-small",
        device=DEFAULT_DEVICE,
        use_disk_cache=False,
        max_memory_items=1,
    )
    cold_small_pipe = RefocusPipeline(depth_estimator=cold_small_est, device=DEFAULT_DEVICE)
    cached_small_pipe = RefocusPipeline(model_key="v2-small", device=DEFAULT_DEVICE)

    # One throwaway warmup per model so steady-state CPU timings exclude PyTorch allocator warmup
    warm_img = cv2.resize(base_image, (320, 214), interpolation=cv2.INTER_AREA).astype(np.float32)
    _ = cold_base_pipe.estimate_depth(warm_img, cache_key="warmup_base", refine=True, guided_radius=GUIDED_RADIUS, guided_eps=GUIDED_EPS)
    _ = cold_small_pipe.estimate_depth(warm_img, cache_key="warmup_small", refine=True, guided_radius=GUIDED_RADIUS, guided_eps=GUIDED_EPS)

    rows: list[dict[str, Any]] = []
    for width, height in resolutions:
        img = cv2.resize(base_image, (width, height), interpolation=cv2.INTER_AREA)
        img = np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)

        # Steady-state cold inference: Depth Anything V2 Base
        base_cold_times: list[float] = []
        depth_res: DepthResult | None = None
        for rep in range(repeats):
            t0 = time.perf_counter()
            depth_res = cold_base_pipe.estimate_depth(
                img,
                cache_key=f"cold_base_{width}x{height}_{rep}_{time.perf_counter_ns()}",
                refine=True,
                guided_radius=GUIDED_RADIUS,
                guided_eps=GUIDED_EPS,
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            base_cold_times.append(depth_res.inference_ms if depth_res.inference_ms > 0.0 else elapsed)
        assert depth_res is not None
        mean_base_cold_ms = float(np.median(base_cold_times))

        # Steady-state cold inference: Depth Anything V2 Small
        small_cold_times: list[float] = []
        for rep in range(repeats):
            t0 = time.perf_counter()
            s_res = cold_small_pipe.estimate_depth(
                img,
                cache_key=f"cold_small_{width}x{height}_{rep}_{time.perf_counter_ns()}",
                refine=True,
                guided_radius=GUIDED_RADIUS,
                guided_eps=GUIDED_EPS,
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            small_cold_times.append(s_res.inference_ms if s_res.inference_ms > 0.0 else elapsed)
        mean_small_cold_ms = float(np.median(small_cold_times))

        # Cached depth lookup (warm disk/memory cache hit + guided filter)
        cache_key = f"bench_runtime_{width}x{height}"
        pipeline.estimate_depth(img, cache_key=cache_key, refine=True, guided_radius=GUIDED_RADIUS, guided_eps=GUIDED_EPS)
        cached_base_times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = pipeline.estimate_depth(img, cache_key=cache_key, refine=True, guided_radius=GUIDED_RADIUS, guided_eps=GUIDED_EPS)
            cached_base_times.append((time.perf_counter() - t0) * 1000.0)
        mean_base_cached_ms = float(np.median(cached_base_times))

        cached_small_pipe.estimate_depth(img, cache_key=cache_key, refine=True, guided_radius=GUIDED_RADIUS, guided_eps=GUIDED_EPS)
        cached_small_times: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = cached_small_pipe.estimate_depth(img, cache_key=cache_key, refine=True, guided_radius=GUIDED_RADIUS, guided_eps=GUIDED_EPS)
            cached_small_times.append((time.perf_counter() - t0) * 1000.0)
        mean_small_cached_ms = float(np.median(cached_small_times))

        for method in methods:
            params = FocusParams(
                focus_depth=0.80,
                aperture=1.0,
                max_blur_radius=20.0,
                focal_range=0.05,
                bokeh_shape="disk",
                use_guided_refinement=True,
                guided_radius=GUIDED_RADIUS,
                guided_eps=GUIDED_EPS,
                method=method,
            )
            render_times: list[float] = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                res = pipeline.refocus(img, params, depth_result=depth_res)
                elapsed = (time.perf_counter() - t0) * 1000.0
                render_times.append(res.render_ms if res.render_ms > 0.0 else elapsed)
            mean_render_ms = float(np.median(render_times))

            rows.append(
                {
                    "width": int(width),
                    "height": int(height),
                    "resolution": f"{int(width)}x{int(height)}",
                    "megapixels": float(width * height) / 1e6,
                    "method": str(method),
                    "depth_cold_ms": mean_base_cold_ms,
                    "depth_cached_ms": mean_base_cached_ms,
                    "depth_small_cold_ms": mean_small_cold_ms,
                    "depth_small_cached_ms": mean_small_cached_ms,
                    "depth_ms": mean_base_cold_ms,
                    "render_ms": mean_render_ms,
                    "total_cold_ms": mean_base_cold_ms + mean_render_ms,
                    "total_cached_ms": mean_base_cached_ms + mean_render_ms,
                    "total_ms": mean_base_cold_ms + mean_render_ms,
                }
            )
    return rows


def _render_cyan_mask_overlay(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Create a cyan-highlighted silhouette overlay matching ApertureLab Studio."""
    alpha = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)[..., None]
    dimmed = image_rgb * 0.34
    cyan = np.array([0.10, 0.78, 0.98], dtype=np.float32)
    tinted = image_rgb * 0.70 + cyan * 0.30
    vis = dimmed * (1.0 - alpha) + tinted * alpha
    bin_u8 = (alpha[..., 0] >= 0.5).astype(np.uint8)
    edge = cv2.morphologyEx(bin_u8, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8)) > 0
    vis[edge] = np.array([0.20, 0.88, 1.0], dtype=np.float32)
    return np.clip(vis, 0.0, 1.0).astype(np.float32)


def _laplacian_energy(img_rgb: np.ndarray, mask_bool: np.ndarray) -> float:
    gray = cv2.cvtColor(np.clip(img_rgb, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    if not np.any(mask_bool):
        return 0.0
    return float(np.mean(lap[mask_bool] ** 2))


def _masked_psnr_db(ref_rgb: np.ndarray, est_rgb: np.ndarray, mask_bool: np.ndarray) -> float:
    if not np.any(mask_bool):
        return 100.0
    diff = (ref_rgb[mask_bool] - est_rgb[mask_bool]).astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 100.0
    return float(min(100.0, 10.0 * np.log10(1.0 / mse)))


def _run_subject_lock_experiment(
    pipeline: RefocusPipeline,
    manifest: dict[str, Any],
    output_fig: Path,
    output_csv: Path,
    dpi: int = 300,
) -> list[dict[str, Any]]:
    """Experiment 5: Pure Depth-Plane Focus vs Hybrid AI Subject Lock + Hole Punch."""
    cases = [
        ("real_04_perspective_motorcycle", (390, 290), "Motorcycle (Angled Depth + Fork/Handlebar Gaps)"),
        ("real_02_tabletop_coffee", (300, 210), "Coffee Cup (Curved Rim Over Dining Table)"),
    ]

    rows: list[dict[str, Any]] = []
    panel_rows: list[tuple[str, tuple[int, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = []

    for scene_id, click_pt, caption in cases:
        entry = _load_scene_entry(manifest, scene_id)
        img = load_image_rgb(_REPO_ROOT / entry["image_path"])
        h, w = img.shape[:2]
        depth_res = pipeline.estimate_depth(
            img,
            cache_key=f"{scene_id}_{w}x{h}",
            refine=True,
            guided_radius=GUIDED_RADIUS,
            guided_eps=GUIDED_EPS,
        )

        # Run Mask R-CNN + SlimSAM once and measure segmentation latency
        t_seg = time.perf_counter()
        seg_res = pipeline.segment_subjects(img, cache_key=f"{scene_id}_{w}x{h}")
        seg_ms = (time.perf_counter() - t_seg) * 1000.0

        common_kwargs: dict[str, Any] = dict(
            focus_point=click_pt,
            aperture=1.0,
            max_blur_radius=24.0,
            focal_range=0.025,
            bokeh_shape="disk",
            num_layers=12,
            use_guided_refinement=True,
            guided_radius=GUIDED_RADIUS,
            guided_eps=GUIDED_EPS,
            method="occlusion_layered",
        )
        res_pure = pipeline.refocus(
            img,
            FocusParams(**common_kwargs, subject_lock=False),
            depth_result=depth_res,
        )
        res_lock = pipeline.refocus(
            img,
            FocusParams(**common_kwargs, subject_lock=True),
            depth_result=depth_res,
            segmentation_result=seg_res,
        )

        subj_mask = res_lock.metadata.get("subject_mask")
        assert isinstance(subj_mask, np.ndarray), f"Subject lock did not produce a mask for {scene_id}"
        locked_label = str(res_lock.metadata.get("locked_subject_label") or "object")

        subj_interior = subj_mask >= 0.70
        bg_region = subj_mask <= 0.15
        orig_subj_lap = max(_laplacian_energy(img, subj_interior), 1e-12)
        orig_bg_lap = max(_laplacian_energy(img, bg_region), 1e-12)

        sharp_pure = _laplacian_energy(res_pure.image_rgb, subj_interior) / orig_subj_lap
        sharp_lock = _laplacian_energy(res_lock.image_rgb, subj_interior) / orig_subj_lap
        psnr_pure = _masked_psnr_db(img, res_pure.image_rgb, subj_interior)
        psnr_lock = _masked_psnr_db(img, res_lock.image_rgb, subj_interior)
        bg_sharp_lock = _laplacian_energy(res_lock.image_rgb, bg_region) / orig_bg_lap
        bg_blur_reduction_pct = (1.0 - min(1.0, bg_sharp_lock)) * 100.0

        rows.append(
            {
                "scene_id": scene_id,
                "click_x": click_pt[0],
                "click_y": click_pt[1],
                "locked_label": locked_label,
                "mask_coverage_pct": float(np.mean(subj_mask >= 0.5) * 100.0),
                "subject_sharpness_pure_depth": sharp_pure,
                "subject_sharpness_locked": sharp_lock,
                "subject_psnr_pure_depth_db": psnr_pure,
                "subject_psnr_locked_db": psnr_lock,
                "bg_blur_reduction_pct": bg_blur_reduction_pct,
                "segment_ms": seg_ms,
                "render_ms": float(res_lock.render_ms),
            }
        )
        overlay = _render_cyan_mask_overlay(img, subj_mask)
        panel_rows.append((caption, click_pt, img, res_pure.image_rgb, overlay, res_lock.image_rgb, locked_label))

    # Save CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    k: (f"{v:.4f}" if isinstance(v, float) else v)
                    for k, v in r.items()
                }
            )

    # Render 2x4 300-DPI IEEE Figure
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "figure.titlesize": 10.5,
        }
    )
    fig, axes = plt.subplots(len(panel_rows), 4, figsize=(10.8, 4.95))
    col_titles = [
        "Input RGB + Focus Click",
        "Pure Depth-Plane Focus",
        "Subject Mask + Hole Punch",
        "AI Subject Lock (Ours)",
    ]
    for r_idx, (caption, (cx, cy), img, pure_img, mask_vis, lock_img, lbl) in enumerate(panel_rows):
        imgs = [img, pure_img, mask_vis, lock_img]
        for c_idx, panel in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.clip(panel, 0.0, 1.0))
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontweight="bold", pad=4)
            if c_idx == 0:
                ax.plot(cx, cy, marker="o", markersize=9, markerfacecolor="none", markeredgecolor="#38BDF8", markeredgewidth=1.8)
                ax.plot(cx, cy, marker="+", markersize=11, color="#38BDF8", markeredgewidth=1.4)
                ax.set_ylabel(caption.split(" (")[0], fontweight="bold", fontsize=8.5, labelpad=5)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
            else:
                if c_idx == 2:
                    ax.text(
                        0.03,
                        0.95,
                        f"Locked: {lbl}",
                        transform=ax.transAxes,
                        va="top",
                        ha="left",
                        fontsize=7.5,
                        color="#FFFFFF",
                        bbox=dict(boxstyle="round,pad=0.22", facecolor="#0B1220", edgecolor="#38BDF8", alpha=0.88),
                    )
                ax.set_axis_off()

    fig.suptitle(
        "Hybrid AI Subject-Aware Focus Lock (Mask R-CNN + SlimSAM + Depth-Gated Hole Punch)",
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(pad=0.65, w_pad=0.95, h_pad=0.75, rect=(0.0, 0.0, 1.0, 0.95))
    output_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_fig, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return rows


def main() -> None:
    t_start = time.perf_counter()
    started_at = datetime.now(UTC).isoformat()
    np.random.seed(42)
    torch.manual_seed(42)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Topic 07 — Reproducible Experiments Runner (v2.0)")
    print(f"Device: {DEFAULT_DEVICE} | Model: {PRIMARY_MODEL_ID} (r={GUIDED_RADIUS}, eps={GUIDED_EPS})")
    print("=" * 72)

    manifest_data = load_dataset_index(DATASET_INDEX_PATH)
    pipeline = RefocusPipeline(model_key=PRIMARY_MODEL_KEY, device=DEFAULT_DEVICE)

    # ------------------------------------------------------------------
    # Experiment 1: Method Comparison across Synthetic GT & Real Scenes
    # ------------------------------------------------------------------
    print("\n[Experiment 1/5] Running method comparison across 3 synthetic GT + 5 real scenes...")
    exp1_reports: list[MetricReport] = run_benchmark_suite(
        pipeline,
        DATASET_INDEX_PATH,
        methods=DEFAULT_METHODS,
        focus_presets=("near", "far"),
        use_guided_refinement=True,
        guided_radius=GUIDED_RADIUS,
        guided_eps=GUIDED_EPS,
        use_gt_depth_for_synthetic=True,
    )
    save_metrics_csv(exp1_reports, TABLES_DIR / "metrics_all.csv")

    summary_rows = aggregate_reports_by_method(exp1_reports)
    _save_summary_by_method_csv(summary_rows, TABLES_DIR / "summary_by_method.csv")

    syn_reports = [r for r in exp1_reports if r.scene_id.startswith("syn_")]
    real_reports = [r for r in exp1_reports if r.scene_id.startswith("real_")]

    md_parts = [
        "# Quantitative Evaluation Summary (Experiment 1)\n",
        "## Overall (All 8 Scenes: 3 Synthetic GT + 5 Real Photographs, Near & Far Focus)\n",
        format_markdown_table(exp1_reports, aggregate=True),
        "\n\n## Synthetic Ground-Truth Scenes (3 Scenes × Near/Far, with Full-Reference GT DoF)\n",
        format_markdown_table(syn_reports, aggregate=True),
        "\n\n## Real Photographs (5 Scenes × Near/Far, Depth Anything V2 Base CPU)\n",
        format_markdown_table(real_reports, aggregate=True),
        "\n",
    ]
    (TABLES_DIR / "summary_table.md").write_text("\n".join(md_parts), encoding="utf-8")

    latex_table = format_latex_table(
        exp1_reports,
        caption=(
            "Quantitative comparison of post-capture refocusing methods across 8 benchmark scenes "
            "(3 synthetic ground-truth scenes and 5 real photographs, near and far focal planes)."
        ),
        label="tab:quantitative_eval",
        aggregate=True,
    )
    (TABLES_DIR / "summary_table.tex").write_text(latex_table + "\n", encoding="utf-8")
    print(f"  -> Saved {len(exp1_reports)} metric rows to Results/tables/metrics_all.csv")

    # ------------------------------------------------------------------
    # Experiment 2: Guided Depth Refinement Ablation
    # ------------------------------------------------------------------
    print("\n[Experiment 2/5] Running RGB-Guided Depth Refinement ablation on real scenes...")
    real_scene_ids = [s["scene_id"] for s in manifest_data["scenes"] if s["category"] == "real"]
    ablation_reports: list[MetricReport] = run_guided_filter_ablation(
        pipeline,
        DATASET_INDEX_PATH,
        methods=("naive_depth", "occlusion_layered"),
        focus_presets=("near", "far"),
        scene_ids=real_scene_ids,
        guided_radius=GUIDED_RADIUS,
        guided_eps=GUIDED_EPS,
    )
    save_metrics_csv(ablation_reports, TABLES_DIR / "ablation_guided_filter.csv")
    print(f"  -> Saved {len(ablation_reports)} ablation rows to Results/tables/ablation_guided_filter.csv")

    # Boundary crop figure on syn_01_layered_cards (near focus, stark foreground/background edge)
    syn01 = _load_scene_entry(manifest_data, "syn_01_layered_cards")
    syn01_img = load_image_rgb(_REPO_ROOT / syn01["image_path"])
    syn01_depth = _load_gt_depth(syn01, target_hw=syn01_img.shape[:2])
    syn01_params = FocusParams(
        focus_depth=float(syn01["focus_presets"]["near"]),
        aperture=1.0,
        max_blur_radius=20.0,
        focal_range=0.05,
        bokeh_shape="disk",
        use_guided_refinement=True,
        method="occlusion_layered",
    )
    syn01_results = pipeline.compare_methods(
        syn01_img,
        syn01_params,
        DEFAULT_METHODS,
        depth_result=syn01_depth,
    )
    generate_boundary_crop_figure(
        syn01_img,
        syn01_depth.refined_depth,
        {m: syn01_results[m].image_rgb for m in DEFAULT_METHODS},
        FIGURES_DIR / "fig_boundary_crops.png",
        zoom_factor=3.5,
        title="Zoomed Depth-Boundary Inspection (syn_01_layered_cards, Near Focus)",
        dpi=300,
    )
    print("  -> Saved Results/figures/fig_boundary_crops.png")

    # ------------------------------------------------------------------
    # Experiment 3: Publication-Ready 300-DPI Visual Figures
    # ------------------------------------------------------------------
    print("\n[Experiment 3/5] Generating 300-DPI visual comparison, focus sweep, and bokeh figures...")
    # 3a. Synthetic method comparison (syn_01_layered_cards, near focus)
    generate_comparison_figure(
        syn01_img,
        syn01_depth.refined_depth,
        syn01_results["occlusion_layered"].coc_map,
        {m: syn01_results[m].image_rgb for m in DEFAULT_METHODS},
        FIGURES_DIR / "fig_method_comparison_synthetic.png",
        max_blur_radius=20.0,
        title="Synthetic Benchmark Comparison (syn_01_layered_cards, Near Focus)",
        dpi=300,
    )

    # 3b. Real photograph method comparison (real_02_tabletop_coffee, near focus)
    real02 = _load_scene_entry(manifest_data, "real_02_tabletop_coffee")
    real02_img = load_image_rgb(_REPO_ROOT / real02["image_path"])
    real02_depth = pipeline.estimate_depth(
        real02_img,
        cache_key=f"{real02['scene_id']}_{real02_img.shape[1]}x{real02_img.shape[0]}",
        refine=True,
        guided_radius=GUIDED_RADIUS,
        guided_eps=GUIDED_EPS,
    )
    real02_params = FocusParams(
        focus_depth=float(real02["focus_presets"]["near"]),
        aperture=1.0,
        max_blur_radius=20.0,
        focal_range=0.05,
        bokeh_shape="disk",
        use_guided_refinement=True,
        guided_radius=GUIDED_RADIUS,
        guided_eps=GUIDED_EPS,
        method="occlusion_layered",
    )
    real02_results = pipeline.compare_methods(
        real02_img,
        real02_params,
        DEFAULT_METHODS,
        depth_result=real02_depth,
    )
    generate_comparison_figure(
        real02_img,
        real02_depth.refined_depth,
        real02_results["occlusion_layered"].coc_map,
        {m: real02_results[m].image_rgb for m in DEFAULT_METHODS},
        FIGURES_DIR / "fig_method_comparison_real.png",
        max_blur_radius=20.0,
        title="Real Photograph Comparison (real_02_tabletop_coffee, Near Focus)",
        dpi=300,
    )

    # 3c. Focus sweep (Near / Mid / Far) + Aperture sweep (f/1.4, f/2.8, f/5.6, f/11)
    real04 = _load_scene_entry(manifest_data, "real_04_perspective_motorcycle")
    real04_img = load_image_rgb(_REPO_ROOT / real04["image_path"])
    real04_depth = pipeline.estimate_depth(
        real04_img,
        cache_key=f"{real04['scene_id']}_{real04_img.shape[1]}x{real04_img.shape[0]}",
        refine=True,
        guided_radius=GUIDED_RADIUS,
        guided_eps=GUIDED_EPS,
    )
    focus_outputs: dict[str, np.ndarray] = {}
    for label, preset_key in (
        ("Near Focus (d=0.85)", "near"),
        ("Mid Focus (d=0.48)", "mid"),
        ("Far Focus (d=0.12)", "far"),
    ):
        p = FocusParams(
            focus_depth=float(real04["focus_presets"][preset_key]),
            aperture=1.0,
            max_blur_radius=20.0,
            focal_range=0.05,
            bokeh_shape="disk",
            use_guided_refinement=True,
            guided_radius=GUIDED_RADIUS,
            guided_eps=GUIDED_EPS,
            method="occlusion_layered",
        )
        focus_outputs[label] = pipeline.refocus(real04_img, p, depth_result=real04_depth).image_rgb

    aperture_outputs: dict[str, np.ndarray] = {}
    for label, ap_val in (
        ("f/1.4 (Shallow DoF)", 1.4),
        ("f/2.8 (Medium DoF)", 0.9),
        ("f/5.6 (Moderate DoF)", 0.45),
        ("f/11 (Deep DoF)", 0.15),
    ):
        p = FocusParams(
            focus_depth=float(real04["focus_presets"]["near"]),
            aperture=ap_val,
            max_blur_radius=22.0,
            focal_range=0.05,
            bokeh_shape="disk",
            use_guided_refinement=True,
            guided_radius=GUIDED_RADIUS,
            guided_eps=GUIDED_EPS,
            method="occlusion_layered",
        )
        aperture_outputs[label] = pipeline.refocus(real04_img, p, depth_result=real04_depth).image_rgb

    generate_focus_sweep_figure(
        focus_outputs,
        FIGURES_DIR / "fig_focus_sweep.png",
        aperture_outputs=aperture_outputs,
        title="Interactive Refocusing & Aperture Sweep (real_04_perspective_motorcycle)",
        dpi=300,
    )

    # 3d. Bokeh shape comparison (Gaussian vs Disk vs Hexagon)
    _generate_bokeh_shapes_figure(
        pipeline,
        manifest_data,
        FIGURES_DIR / "fig_bokeh_shapes.png",
        dpi=300,
    )
    print("  -> Saved fig_method_comparison_synthetic.png, fig_method_comparison_real.png,")
    print("     fig_focus_sweep.png, and fig_bokeh_shapes.png")

    # ------------------------------------------------------------------
    # Experiment 4: CPU Runtime Latency Benchmark (v2-base & v2-small)
    # ------------------------------------------------------------------
    print("\n[Experiment 4/5] Profiling CPU runtime latency (v2-base & v2-small) across 3 resolutions...")
    runtime_rows = _run_cpu_runtime_benchmark(
        pipeline,
        base_image=real04_img,
        resolutions=RUNTIME_RESOLUTIONS,
        methods=DEFAULT_METHODS,
        repeats=3,
    )
    _save_runtime_csv(runtime_rows, TABLES_DIR / "runtime_benchmark.csv")
    print("  -> Saved Results/tables/runtime_benchmark.csv")

    # Generate quantitative charts via evaluation.plotting and map to canonical filenames
    chart_paths = generate_ablation_and_metrics_charts(
        exp1_reports,
        FIGURES_DIR,
        ablation_reports=ablation_reports,
        runtime_rows=runtime_rows,
        dpi=300,
    )
    rename_map = {
        "metrics_comparison": FIGURES_DIR / "fig_metrics_comparison.png",
        "guided_filter_ablation": FIGURES_DIR / "fig_ablation_guided.png",
        "runtime_scaling": FIGURES_DIR / "fig_runtime_scaling.png",
    }
    for key, target_path in rename_map.items():
        if key in chart_paths and chart_paths[key].is_file():
            shutil.move(str(chart_paths[key]), str(target_path))
    print("  -> Saved fig_metrics_comparison.png, fig_ablation_guided.png, fig_runtime_scaling.png")

    # ------------------------------------------------------------------
    # Experiment 5: Hybrid AI Subject-Aware Focus Lock Evaluation
    # ------------------------------------------------------------------
    print("\n[Experiment 5/5] Evaluating Hybrid AI Subject Focus Lock (Mask R-CNN + SlimSAM)...")
    subject_lock_rows = _run_subject_lock_experiment(
        pipeline,
        manifest_data,
        FIGURES_DIR / "fig_subject_lock.png",
        TABLES_DIR / "subject_lock_comparison.csv",
        dpi=300,
    )
    print("  -> Saved Results/tables/subject_lock_comparison.csv & Results/figures/fig_subject_lock.png")

    # ------------------------------------------------------------------
    # Reproducibility Manifest
    # ------------------------------------------------------------------
    elapsed_s = time.perf_counter() - t_start
    manifest_out = {
        "schema_version": "2.0",
        "ticket": "TKT-09",
        "started_at_utc": started_at,
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "total_elapsed_seconds": round(elapsed_s, 3),
        "git_commit": _read_git_head_sha(_REPO_ROOT),
        "git_dirty": _read_git_dirty(_REPO_ROOT),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "transformers_version": transformers.__version__,
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
        },
        "configuration": {
            "device": DEFAULT_DEVICE,
            "model_key": PRIMARY_MODEL_KEY,
            "model_id": PRIMARY_MODEL_ID,
            "methods": list(DEFAULT_METHODS),
            "focus_presets": ["near", "far"],
            "use_gt_depth_for_synthetic_exp1": True,
            "guided_radius": GUIDED_RADIUS,
            "guided_eps": GUIDED_EPS,
            "runtime_resolutions": [f"{w}x{h}" for w, h in RUNTIME_RESOLUTIONS],
            "runtime_repeats": 3,
            "seed": 42,
        },
        "summary_by_method": summary_rows,
        "ablation_summary": aggregate_reports_by_method(ablation_reports),
        "subject_lock_comparison": subject_lock_rows,
        "runtime_benchmark": runtime_rows,
        "outputs": {
            "tables": sorted(p.name for p in TABLES_DIR.glob("*")),
            "figures": sorted(p.name for p in FIGURES_DIR.glob("*.png")),
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"All experiments completed in {elapsed_s:.1f}s!")
    print(f"Manifest saved to: {MANIFEST_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
