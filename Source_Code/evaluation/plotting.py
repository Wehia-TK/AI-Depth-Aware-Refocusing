"""Publication-ready 300-DPI Matplotlib figure generators for IEEE layout (TKT-07).

Uses the headless ``Agg`` backend so figures render cleanly in CI, CLI scripts, and
non-interactive environments without requiring a display server.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evaluation.benchmark import METHOD_DISPLAY_NAMES, aggregate_reports_by_method  # noqa: E402
from refocus.io_utils import (  # noqa: E402
    coc_to_colormap,
    depth_to_colormap,
    validate_depth_map,
    validate_rgb_image,
)
from refocus.types import FloatImage, FloatMap, MetricReport  # noqa: E402

# Colorblind-safe Okabe-Ito publication palette
_PALETTE: list[str] = [
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#E69F00",  # Orange
    "#CC79A7",  # Reddish purple
    "#56B4E9",  # Sky blue
]

_METHOD_COLORS: dict[str, str] = {
    "uniform": "#D55E00",
    "naive_depth": "#E69F00",
    "occlusion_layered": "#0072B2",
    "gather_bokeh": "#009E73",
}


def _apply_ieee_style() -> None:
    """Configure crisp, legible typography and thin axes suitable for IEEE papers."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 10.5,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.35,
        }
    )


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _pretty_label(key: str) -> str:
    return METHOD_DISPLAY_NAMES.get(key, key.replace("_", " ").title())


def _find_strongest_discontinuity_center(
    depth_map: FloatMap,
    half_crop: int,
) -> tuple[int, int]:
    """Locate the (cx, cy) pixel with the strongest depth discontinuity gradient."""
    d = validate_depth_map(depth_map)
    h, w = d.shape

    gx = cv2.Sobel(d, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3, scale=0.25, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(d, ddepth=cv2.CV_32F, dx=0, dy=1, ksize=3, scale=0.25, borderType=cv2.BORDER_REFLECT_101)
    grad = np.hypot(gx, gy)

    # Smooth slightly so we pick a substantial boundary rather than an isolated pixel
    grad_smooth = cv2.GaussianBlur(grad, ksize=(0, 0), sigmaX=2.0, sigmaY=2.0)

    margin_y = min(half_crop, max(0, h // 2 - 1))
    margin_x = min(half_crop, max(0, w // 2 - 1))
    interior = grad_smooth[margin_y : h - margin_y, margin_x : w - margin_x]

    if interior.size == 0 or float(interior.max()) <= 1e-6:
        return (w // 2, h // 2)

    flat_idx = int(np.argmax(interior))
    rel_y, rel_x = divmod(flat_idx, interior.shape[1])
    return (margin_x + rel_x, margin_y + rel_y)


def generate_comparison_figure(
    original_rgb: FloatImage,
    depth_map: FloatMap,
    coc_map: FloatMap,
    method_outputs: Mapping[str, FloatImage],
    output_path: str | Path,
    *,
    max_blur_radius: float = 24.0,
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    """Generate a multi-panel IEEE comparison figure.

    Displays Input RGB, Depth Map (Inferno), Signed CoC Map (blue=BG, white=focus,
    red=FG), and all rendered method outputs (e.g., Uniform Blur, Naive Depth Blur,
    Occlusion-Aware Layered Bokeh, Gather Bokeh).
    """
    _apply_ieee_style()
    out = _ensure_parent(output_path)

    orig = validate_rgb_image(original_rgb)
    h, w = orig.shape[:2]
    depth = validate_depth_map(depth_map, expected_hw=(h, w))
    coc = np.asarray(coc_map, dtype=np.float32)

    panels: list[tuple[str, FloatImage]] = [
        ("Input RGB", orig),
        ("Depth Map (Inferno)", depth_to_colormap(depth)),
        ("Signed CoC Map", coc_to_colormap(coc, max_blur_radius=max_blur_radius)),
    ]
    for method_key, method_img in method_outputs.items():
        panels.append((_pretty_label(method_key), validate_rgb_image(method_img)))

    n_panels = len(panels)
    ncols = min(4, n_panels) if n_panels <= 4 else int(np.ceil(n_panels / 2.0))
    nrows = int(np.ceil(n_panels / float(ncols)))

    aspect = w / max(float(h), 1.0)
    panel_w = 2.4
    panel_h = max(1.6, panel_w / max(aspect, 0.5))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * panel_w, nrows * (panel_h + 0.28) + (0.45 if title else 0.15)),
        squeeze=False,
    )
    flat_axes = axes.ravel()

    for idx, ax in enumerate(flat_axes):
        if idx < n_panels:
            label, img = panels[idx]
            ax.imshow(np.clip(img, 0.0, 1.0))
            ax.set_title(label, pad=5, fontsize=9.0)
        ax.set_axis_off()

    if title:
        fig.suptitle(title, fontweight="bold", y=0.985)
        fig.tight_layout(pad=0.65, h_pad=1.35, w_pad=0.55, rect=(0.0, 0.0, 1.0, 0.95))
    else:
        fig.tight_layout(pad=0.65, h_pad=1.35, w_pad=0.55)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_boundary_crop_figure(
    original_rgb: FloatImage,
    depth_map: FloatMap,
    method_outputs: Mapping[str, FloatImage],
    output_path: str | Path,
    *,
    crop_size: int | None = None,
    zoom_factor: float = 3.0,
    roi_center: tuple[int, int] | None = None,
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    """Generate a side-by-side zoomed boundary crop figure centered on a depth edge.

    Automatically locates the strongest depth discontinuity (unless ``roi_center`` is
    provided), draws a colored ROI box on the full input image, and places zoomed
    boundary crops of the input and every method side-by-side to highlight halo removal.
    """
    _apply_ieee_style()
    out = _ensure_parent(output_path)

    orig = validate_rgb_image(original_rgb)
    h, w = orig.shape[:2]
    depth = validate_depth_map(depth_map, expected_hw=(h, w))

    if crop_size is None:
        crop_side = max(24, int(round(min(h, w) / max(zoom_factor, 1.5))))
    else:
        crop_side = max(12, min(int(crop_size), min(h, w)))
    half = crop_side // 2

    if roi_center is None:
        cx, cy = _find_strongest_discontinuity_center(depth, half_crop=half)
    else:
        cx, cy = int(roi_center[0]), int(roi_center[1])

    x0 = max(0, min(w - crop_side, cx - half))
    y0 = max(0, min(h - crop_side, cy - half))
    x1 = min(w, x0 + crop_side)
    y1 = min(h, y0 + crop_side)

    crop_panels: list[tuple[str, FloatImage]] = [("Input Crop", orig[y0:y1, x0:x1])]
    for key, img in method_outputs.items():
        validated = validate_rgb_image(img)
        crop_panels.append((_pretty_label(key), validated[y0:y1, x0:x1]))

    n_total = 1 + len(crop_panels)
    fig, axes = plt.subplots(
        1,
        n_total,
        figsize=(2.25 * n_total, 2.55 + (0.35 if title else 0.0)),
        squeeze=False,
    )
    ax_row = axes[0]

    # Panel 0: Full input image with bright ROI box
    ax_row[0].imshow(np.clip(orig, 0.0, 1.0))
    rect = patches.Rectangle(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        linewidth=1.8,
        edgecolor="#FFDD00",
        facecolor="none",
    )
    ax_row[0].add_patch(rect)
    ax_row[0].set_title(f"Full Scene ({zoom_factor:.0f}× ROI)", pad=4)
    ax_row[0].set_axis_off()

    # Panels 1..N: Zoomed boundary crops
    for idx, (label, crop_img) in enumerate(crop_panels, start=1):
        ax = ax_row[idx]
        ax.imshow(np.clip(crop_img, 0.0, 1.0), interpolation="nearest")
        ax.set_title(label, pad=4)
        for spine in ax.spines.values():
            spine.set_edgecolor("#FFDD00")
            spine.set_linewidth(1.2)
        ax.set_xticks([])
        ax.set_yticks([])

    if title:
        fig.suptitle(title, fontweight="bold", y=0.99)

    fig.tight_layout(pad=0.55)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_focus_sweep_figure(
    focus_outputs: Mapping[str, FloatImage],
    output_path: str | Path,
    *,
    aperture_outputs: Mapping[str, FloatImage] | None = None,
    title: str | None = None,
    dpi: int = 300,
) -> Path:
    """Generate a focus-plane sweep figure (Near/Mid/Far) and optional aperture sweep.

    Row 1 displays ``focus_outputs`` (e.g., Near, Mid, Far focus). If ``aperture_outputs``
    is provided (e.g., ``{"f/1.4": ..., "f/2.8": ..., "f/5.6": ...}``), Row 2 displays
    the aperture sweep directly below.
    """
    if not focus_outputs:
        raise ValueError("focus_outputs must contain at least one image")

    _apply_ieee_style()
    out = _ensure_parent(output_path)

    rows_data: list[tuple[str, list[tuple[str, FloatImage]]]] = [
        (
            "Focus Sweep",
            [(k, validate_rgb_image(v)) for k, v in focus_outputs.items()],
        )
    ]
    if aperture_outputs:
        rows_data.append(
            (
                "Aperture Sweep",
                [(k, validate_rgb_image(v)) for k, v in aperture_outputs.items()],
            )
        )

    nrows = len(rows_data)
    ncols = max(len(items) for _, items in rows_data)
    sample_img = rows_data[0][1][0][1]
    h, w = sample_img.shape[:2]
    aspect = w / max(float(h), 1.0)
    panel_w = 2.5
    panel_h = max(1.6, panel_w / max(aspect, 0.5))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * panel_w, nrows * panel_h + (0.45 if title else 0.15)),
        squeeze=False,
    )

    for r_idx, (row_label, items) in enumerate(rows_data):
        for c_idx in range(ncols):
            ax = axes[r_idx, c_idx]
            if c_idx < len(items):
                col_label, img = items[c_idx]
                ax.imshow(np.clip(img, 0.0, 1.0))
                ax.set_title(col_label, pad=4)
                if c_idx == 0 and nrows > 1:
                    ax.set_ylabel(row_label, fontweight="bold", labelpad=6)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                else:
                    ax.set_axis_off()
            else:
                ax.set_axis_off()

    if title:
        fig.suptitle(title, fontweight="bold", y=0.99)

    fig.tight_layout(pad=0.6)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_ablation_and_metrics_charts(
    reports: Sequence[MetricReport],
    output_dir: str | Path,
    *,
    ablation_reports: Sequence[MetricReport] | None = None,
    runtime_rows: Sequence[Mapping[str, Any]] | None = None,
    dpi: int = 300,
) -> dict[str, Path]:
    """Generate 300-DPI IEEE bar and line charts for metrics, ablation, and runtime.

    Produces up to three charts inside ``output_dir``:
    - ``metrics_comparison.png``: Boundary Bleeding Index, Halo Gradient Error,
      In-Focus PSNR (dB), and In-Focus Sharpness Ratio across methods.
    - ``guided_filter_ablation.png``: Raw vs. RGB-Guided Depth Refinement comparison
      (generated when ``ablation_reports`` is supplied or ``reports`` contains both
      ``use_guided_refinement=False`` and ``True``).
    - ``runtime_scaling.png``: Depth inference vs. refocus rendering latency across
      image resolutions (generated when ``runtime_rows`` is supplied).

    Returns:
        Dictionary mapping chart name to saved PNG ``Path``.
    """
    _apply_ieee_style()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    # 1. Core quantitative metrics comparison chart
    if reports:
        agg = aggregate_reports_by_method(reports)
        # Prefer guided=True rows if mixed, otherwise keep all
        guided_rows = [r for r in agg if r["use_guided_refinement"]]
        plot_rows = guided_rows if guided_rows else agg

        labels = [_pretty_label(r["method"]) for r in plot_rows]
        colors = [_METHOD_COLORS.get(r["method"], _PALETTE[i % len(_PALETTE)]) for i, r in enumerate(plot_rows)]
        x = np.arange(len(plot_rows))

        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
        specs = [
            ("boundary_bleeding_index", "Boundary Bleeding Index (↓)", axes[0, 0], None),
            ("halo_gradient_error", "Halo Gradient Error (↓)", axes[0, 1], None),
            ("in_focus_psnr_db", "In-Focus PSNR (dB, ↑)", axes[1, 0], None),
            ("in_focus_sharpness_ratio", "In-Focus Sharpness Ratio (Ideal = 1.0)", axes[1, 1], 1.0),
        ]

        for metric_key, metric_title, ax, ref_line in specs:
            vals = [float(r[metric_key]) for r in plot_rows]
            bars = ax.bar(x, vals, color=colors, width=0.58, edgecolor="#222222", linewidth=0.6)
            if ref_line is not None:
                ax.axhline(ref_line, color="#333333", linestyle="--", linewidth=0.9, label="Ideal (1.0)")
            ax.set_title(metric_title, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=15, ha="right")
            ax.grid(axis="y", linestyle=":")
            ax.set_axisbelow(True)
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    f"{val:.3f}" if val < 10.0 else f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
            y_top = max(vals) if vals else 1.0
            if ref_line is not None:
                y_top = max(y_top, ref_line)
            ax.set_ylim(0.0, y_top * 1.18 if y_top > 0 else 1.0)

        fig.tight_layout(pad=0.9)
        metrics_path = out_dir / "metrics_comparison.png"
        fig.savefig(metrics_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved["metrics_comparison"] = metrics_path

    # 2. Guided filter ablation chart
    abl_source = list(ablation_reports) if ablation_reports else list(reports)
    has_false = any(not r.use_guided_refinement for r in abl_source)
    has_true = any(r.use_guided_refinement for r in abl_source)
    if abl_source and has_false and has_true:
        agg_abl = aggregate_reports_by_method(abl_source)
        methods_present = sorted({r["method"] for r in agg_abl})
        lookup = {(r["method"], r["use_guided_refinement"]): r for r in agg_abl}

        x = np.arange(len(methods_present))
        width = 0.34
        fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.95))
        for ax, metric_key, metric_title in (
            (axes[0], "boundary_bleeding_index", "Boundary Bleeding (↓)"),
            (axes[1], "halo_gradient_error", "Halo Gradient Error (↓)"),
            (axes[2], "in_focus_sharpness_ratio", "In-Focus Sharpness (↑)"),
        ):
            raw_vals = [
                float(lookup[(m, False)][metric_key]) if (m, False) in lookup else 0.0
                for m in methods_present
            ]
            ref_vals = [
                float(lookup[(m, True)][metric_key]) if (m, True) in lookup else 0.0
                for m in methods_present
            ]
            ax.bar(x - width / 2.0, raw_vals, width, label="Raw Depth", color="#D55E00", edgecolor="#222222", linewidth=0.6)
            ax.bar(x + width / 2.0, ref_vals, width, label="RGB-Guided Depth", color="#0072B2", edgecolor="#222222", linewidth=0.6)
            ax.set_title(metric_title, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels([_pretty_label(m) for m in methods_present], rotation=12, ha="right")
            y_max_abl = max(raw_vals + ref_vals + [1e-4])
            ax.set_ylim(0.0, y_max_abl * 1.32)
            ax.grid(axis="y", linestyle=":")
            ax.set_axisbelow(True)
            ax.legend(frameon=True, loc="upper left", fontsize=7.4)

        fig.suptitle("Guided Depth Refinement Ablation (Real Photographs)", fontweight="bold", y=1.01)
        fig.tight_layout(pad=0.8)
        ablation_path = out_dir / "guided_filter_ablation.png"
        fig.savefig(ablation_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        saved["guided_filter_ablation"] = ablation_path

    # 3. Runtime scaling chart
    if runtime_rows:
        methods_rt = sorted({str(r["method"]) for r in runtime_rows})
        res_order = sorted(
            {(float(r["megapixels"]), str(r["resolution"])) for r in runtime_rows},
            key=lambda pair: pair[0],
        )
        mp_vals = [p[0] for p in res_order]
        res_labels = [p[1] for p in res_order]
        has_dual_models = any("depth_small_cold_ms" in r and "depth_cached_ms" in r for r in runtime_rows)

        if has_dual_models:
            fig, (ax_ren, ax_dep) = plt.subplots(1, 2, figsize=(8.2, 3.2))

            # Left panel: Interactive refocusing render latency + cached depth lookup
            cached_by_res: list[float] = []
            for _, res_lbl in res_order:
                vals = [float(r["depth_cached_ms"]) for r in runtime_rows if str(r["resolution"]) == res_lbl]
                cached_by_res.append(float(np.mean(vals)) if vals else 0.0)
            ax_ren.plot(
                mp_vals,
                cached_by_res,
                marker="s",
                linestyle="--",
                color="#444444",
                linewidth=1.4,
                label="Cached Depth Lookup",
            )
            all_ren_vals = list(cached_by_res)
            for idx, m in enumerate(methods_rt):
                m_vals = []
                for _, res_lbl in res_order:
                    matches = [
                        float(r["render_ms"])
                        for r in runtime_rows
                        if str(r["method"]) == m and str(r["resolution"]) == res_lbl
                    ]
                    m_vals.append(float(np.mean(matches)) if matches else 0.0)
                all_ren_vals.extend(m_vals)
                color = _METHOD_COLORS.get(m, _PALETTE[idx % len(_PALETTE)])
                ax_ren.plot(
                    mp_vals,
                    m_vals,
                    marker="o",
                    linewidth=1.8,
                    color=color,
                    label=_pretty_label(m),
                )
            ax_ren.set_title("Interactive Refocusing (Cached Depth)", fontweight="bold")
            ax_ren.set_xlabel("Resolution (Megapixels)")
            ax_ren.set_ylabel("Latency (ms)")
            ax_ren.set_xticks(mp_vals)
            ax_ren.set_xticklabels([f"{lbl}\n({mp:.2f} MP)" for lbl, mp in zip(res_labels, mp_vals)])
            ax_ren.set_ylim(0.0, max(all_ren_vals + [100.0]) * 1.44)
            ax_ren.grid(True, linestyle=":")
            ax_ren.legend(frameon=True, loc="upper left", fontsize=7.0, ncol=1)

            # Right panel: One-time cold neural depth inference (v2-small vs v2-base)
            base_cold: list[float] = []
            small_cold: list[float] = []
            for _, res_lbl in res_order:
                b_vals = [float(r["depth_cold_ms"]) for r in runtime_rows if str(r["resolution"]) == res_lbl]
                s_vals = [float(r["depth_small_cold_ms"]) for r in runtime_rows if str(r["resolution"]) == res_lbl]
                base_cold.append(float(np.mean(b_vals)) if b_vals else 0.0)
                small_cold.append(float(np.mean(s_vals)) if s_vals else 0.0)
            ax_dep.plot(
                mp_vals,
                base_cold,
                marker="D",
                linewidth=1.9,
                color="#0072B2",
                label="Depth Anything V2 Base (Default)",
            )
            ax_dep.plot(
                mp_vals,
                small_cold,
                marker="s",
                linewidth=1.9,
                color="#009E73",
                label="Depth Anything V2 Small (Fast)",
            )
            ax_dep.set_title("One-Time Cold Neural Depth (CPU)", fontweight="bold")
            ax_dep.set_xlabel("Resolution (Megapixels)")
            ax_dep.set_ylabel("Inference Time (ms)")
            ax_dep.set_xticks(mp_vals)
            ax_dep.set_xticklabels([f"{lbl}\n({mp:.2f} MP)" for lbl, mp in zip(res_labels, mp_vals)])
            ax_dep.set_ylim(0.0, max(base_cold + small_cold + [100.0]) * 1.35)
            ax_dep.grid(True, linestyle=":")
            ax_dep.legend(frameon=True, loc="upper left", fontsize=7.2)

            fig.tight_layout(pad=0.8)
            runtime_path = out_dir / "runtime_scaling.png"
            fig.savefig(runtime_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            saved["runtime_scaling"] = runtime_path
        else:
            fig, ax = plt.subplots(figsize=(5.6, 3.3))

            # Plot depth inference curve (averaged across methods per resolution)
            depth_by_res: list[float] = []
            for _, res_lbl in res_order:
                vals = [float(r["depth_ms"]) for r in runtime_rows if str(r["resolution"]) == res_lbl]
                depth_by_res.append(float(np.mean(vals)) if vals else 0.0)
            ax.plot(
                mp_vals,
                depth_by_res,
                marker="s",
                linestyle="--",
                color="#333333",
                linewidth=1.5,
                label="Depth Estimation (1× cached)",
            )

            for idx, m in enumerate(methods_rt):
                m_vals = []
                for _, res_lbl in res_order:
                    matches = [
                        float(r["render_ms"])
                        for r in runtime_rows
                        if str(r["method"]) == m and str(r["resolution"]) == res_lbl
                    ]
                    m_vals.append(float(np.mean(matches)) if matches else 0.0)
                color = _METHOD_COLORS.get(m, _PALETTE[idx % len(_PALETTE)])
                ax.plot(
                    mp_vals,
                    m_vals,
                    marker="o",
                    linewidth=1.8,
                    color=color,
                    label=_pretty_label(m),
                )

            ax.set_title("Runtime Scaling vs. Image Resolution", fontweight="bold")
            ax.set_xlabel("Resolution (Megapixels)")
            ax.set_ylabel("Latency (ms)")
            ax.set_xticks(mp_vals)
            ax.set_xticklabels([f"{lbl}\n({mp:.2f} MP)" for lbl, mp in zip(res_labels, mp_vals)])
            ax.grid(True, linestyle=":")
            ax.legend(frameon=True, loc="upper left")

            fig.tight_layout(pad=0.8)
            runtime_path = out_dir / "runtime_scaling.png"
            fig.savefig(runtime_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            saved["runtime_scaling"] = runtime_path

    return saved


__all__ = [
    "generate_comparison_figure",
    "generate_boundary_crop_figure",
    "generate_focus_sweep_figure",
    "generate_ablation_and_metrics_charts",
]
