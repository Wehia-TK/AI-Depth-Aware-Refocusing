"""Unit and integration tests for quantitative metrics, benchmarks, and plotting (TKT-07)."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pytest

from evaluation.benchmark import (
    aggregate_reports_by_method,
    format_latex_table,
    format_markdown_table,
    run_benchmark_suite,
    run_guided_filter_ablation,
    run_runtime_benchmark,
    save_metrics_csv,
)
from evaluation.metrics import (
    compute_blur_depth_correlation,
    compute_boundary_bleeding_index,
    compute_focus_quality,
    compute_full_reference_quality,
    compute_halo_gradient_error,
    evaluate_refocus,
)
from evaluation.plotting import (
    generate_ablation_and_metrics_charts,
    generate_boundary_crop_figure,
    generate_comparison_figure,
    generate_focus_sweep_figure,
)
from refocus.interfaces import RefocusPipelineProtocol
from refocus.io_utils import save_image_rgb
from refocus.optics.coc import ThinLensCoCEngine
from refocus.optics.refinement import GuidedDepthRefiner
from refocus.renderers.baselines import NaiveDepthBlurRenderer, UniformBlurRenderer
from refocus.renderers.occlusion_bokeh import (
    GatherBokehRenderer,
    OcclusionLayeredBokehRenderer,
)
from refocus.types import (
    DepthResult,
    FloatImage,
    FloatMap,
    FocusParams,
    MetricReport,
    RefocusResult,
    RendererMethod,
)


class _MockRefocusPipeline:
    """Dependency-injected mock implementing ``RefocusPipelineProtocol`` without ``refocus.pipeline``."""

    def __init__(self) -> None:
        self._coc = ThinLensCoCEngine()
        self._refiner = GuidedDepthRefiner()
        self._renderers = {
            "uniform": UniformBlurRenderer(),
            "naive_depth": NaiveDepthBlurRenderer(),
            "occlusion_layered": OcclusionLayeredBokehRenderer(),
            "gather_bokeh": GatherBokehRenderer(num_samples=16),
        }

    def estimate_depth(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
        refine: bool = True,
        guided_radius: int = 8,
        guided_eps: float = 1e-3,
    ) -> DepthResult:
        h, w = image_rgb.shape[:2]
        # Simple deterministic synthetic depth: bright red foreground vs darker background
        raw = np.clip(image_rgb[..., 0], 0.0, 1.0).astype(np.float32)
        raw = cv2.GaussianBlur(raw, ksize=(0, 0), sigmaX=3.0, sigmaY=3.0)
        refined = (
            self._refiner.refine(image_rgb, raw, radius=guided_radius, eps=guided_eps)
            if refine
            else None
        )
        return DepthResult(
            raw_depth=np.ascontiguousarray(raw, dtype=np.float32),
            refined_depth=refined,
            model_name="mock-depth",
            device="cpu",
            inference_ms=2.5,
            from_cache=False,
        )

    def refocus(
        self,
        image_rgb: FloatImage,
        params: FocusParams,
        *,
        depth_result: DepthResult | None = None,
        cache_key: str | None = None,
    ) -> RefocusResult:
        d_res = depth_result or self.estimate_depth(
            image_rgb,
            cache_key=cache_key,
            refine=params.use_guided_refinement,
            guided_radius=params.guided_radius,
            guided_eps=params.guided_eps,
        )
        depth = d_res.active_depth
        coc = self._coc.compute_coc(depth, params)
        return self._renderers[params.method].render(image_rgb, depth, coc, params)

    def compare_methods(
        self,
        image_rgb: FloatImage,
        params: FocusParams,
        methods: Sequence[RendererMethod],
        *,
        depth_result: DepthResult | None = None,
    ) -> dict[str, RefocusResult]:
        d_res = depth_result or self.estimate_depth(
            image_rgb,
            refine=params.use_guided_refinement,
            guided_radius=params.guided_radius,
            guided_eps=params.guided_eps,
        )
        out: dict[str, RefocusResult] = {}
        for m in methods:
            m_params = replace(params, method=m)
            out[m] = self.refocus(image_rgb, m_params, depth_result=d_res)
        return out

    def available_methods(self) -> list[str]:
        return list(self._renderers.keys())


def test_metrics_discriminability_on_synthetic_step_scene(
    synthetic_step_scene: tuple[FloatImage, FloatMap],
    default_focus_params: FocusParams,
) -> None:
    """Prove metrics clearly separate Uniform, Naive Depth, and Occlusion-Aware renderers."""
    img, depth = synthetic_step_scene
    coc = ThinLensCoCEngine().compute_coc(depth, default_focus_params)

    res_uniform = UniformBlurRenderer().render(img, depth, coc, default_focus_params)
    res_naive = NaiveDepthBlurRenderer().render(img, depth, coc, default_focus_params)
    res_occ = OcclusionLayeredBokehRenderer().render(img, depth, coc, default_focus_params)

    rep_uniform = evaluate_refocus(
        img,
        res_uniform.image_rgb,
        depth,
        coc,
        scene_id="step",
        method="uniform",
        focus_setting="near",
        render_ms=res_uniform.render_ms,
    )
    rep_naive = evaluate_refocus(
        img,
        res_naive.image_rgb,
        depth,
        coc,
        scene_id="step",
        method="naive_depth",
        focus_setting="near",
        render_ms=res_naive.render_ms,
    )
    rep_occ = evaluate_refocus(
        img,
        res_occ.image_rgb,
        depth,
        coc,
        scene_id="step",
        method="occlusion_layered",
        focus_setting="near",
        render_ms=res_occ.render_ms,
    )

    # 1. UniformBlurRenderer degrades in-focus sharpness & PSNR dramatically vs OcclusionLayered
    assert rep_uniform.in_focus_psnr_db + 10.0 < rep_occ.in_focus_psnr_db
    assert rep_uniform.in_focus_sharpness_ratio < 0.5
    assert rep_occ.in_focus_sharpness_ratio > 0.90
    assert rep_uniform.in_focus_ssim < rep_occ.in_focus_ssim - 0.10

    # 2. NaiveDepthBlurRenderer suffers significantly worse boundary bleeding & halo gradient error
    assert rep_naive.boundary_bleeding_index > rep_occ.boundary_bleeding_index * 2.0
    assert rep_naive.boundary_bleeding_index > rep_occ.boundary_bleeding_index + 0.03
    assert rep_naive.halo_gradient_error > rep_occ.halo_gradient_error * 1.5
    assert rep_naive.halo_gradient_error > rep_occ.halo_gradient_error + 0.02


def test_blur_depth_correlation_on_ramp_scene(
    synthetic_ramp_scene: tuple[FloatImage, FloatMap],
) -> None:
    """Occlusion-aware refocus exhibits strong positive blur-vs-CoC Spearman correlation."""
    img, depth = synthetic_ramp_scene
    params = FocusParams(focus_depth=0.5, aperture=1.0, max_blur_radius=12.0, focal_range=0.05)
    coc = ThinLensCoCEngine().compute_coc(depth, params)

    res_uniform = UniformBlurRenderer().render(img, depth, coc, params)
    res_occ = OcclusionLayeredBokehRenderer().render(img, depth, coc, params)

    corr_uniform = compute_blur_depth_correlation(img, res_uniform.image_rgb, coc, grid_size=16)
    corr_occ = compute_blur_depth_correlation(img, res_occ.image_rgb, coc, grid_size=16)

    assert np.isfinite(corr_uniform)
    assert np.isfinite(corr_occ)
    assert corr_occ > 0.70
    assert corr_occ > corr_uniform + 0.30


def test_metrics_handle_degenerate_inputs_safely() -> None:
    """All metric functions return finite floats on degenerate masks without NaN/ZeroDivision."""
    h, w = 48, 64
    flat_img = np.full((h, w, 3), 0.5, dtype=np.float32)
    uniform_depth = np.full((h, w), 0.5, dtype=np.float32)
    zero_coc = np.zeros((h, w), dtype=np.float32)
    all_oof_coc = np.full((h, w), -8.0, dtype=np.float32)

    for coc in (zero_coc, all_oof_coc):
        bleed = compute_boundary_bleeding_index(flat_img, flat_img, uniform_depth, coc)
        halo = compute_halo_gradient_error(flat_img, flat_img, uniform_depth, coc)
        sharp, psnr, ssim = compute_focus_quality(flat_img, flat_img, coc)
        corr = compute_blur_depth_correlation(flat_img, flat_img, coc, grid_size=16)
        fr_psnr, fr_ssim = compute_full_reference_quality(flat_img, flat_img)

        for val in (bleed, halo, sharp, psnr, ssim, corr, fr_psnr, fr_ssim):
            assert isinstance(val, float)
            assert np.isfinite(val)

    # Identical images yield capped finite PSNR and SSIM == 1.0
    fr_psnr, fr_ssim = compute_full_reference_quality(flat_img, flat_img)
    assert fr_psnr == pytest.approx(100.0)
    assert fr_ssim == pytest.approx(1.0)

    # Tiny 4x4 image does not crash SSIM or patch correlation
    tiny = np.linspace(0.0, 1.0, 4 * 4 * 3, dtype=np.float32).reshape(4, 4, 3)
    tiny_d = np.linspace(0.0, 1.0, 16, dtype=np.float32).reshape(4, 4)
    tiny_c = np.zeros((4, 4), dtype=np.float32)
    rep_tiny = evaluate_refocus(tiny, tiny, tiny_d, tiny_c, gt_dof_rgb=tiny)
    assert np.isfinite(rep_tiny.in_focus_psnr_db)
    assert np.isfinite(rep_tiny.in_focus_ssim)
    assert rep_tiny.full_ref_psnr_db == pytest.approx(100.0)


def test_full_reference_and_gt_boundary_bleeding(
    synthetic_step_scene: tuple[FloatImage, FloatMap],
    default_focus_params: FocusParams,
) -> None:
    """Providing gt_dof_rgb populates full_ref_psnr_db, full_ref_ssim, and gt_boundary_mae."""
    img, depth = synthetic_step_scene
    coc = ThinLensCoCEngine().compute_coc(depth, default_focus_params)
    gt_res = OcclusionLayeredBokehRenderer().render(img, depth, coc, default_focus_params)
    naive_res = NaiveDepthBlurRenderer().render(img, depth, coc, default_focus_params)

    rep_gt = evaluate_refocus(img, gt_res.image_rgb, depth, coc, gt_dof_rgb=gt_res.image_rgb)
    rep_naive = evaluate_refocus(img, naive_res.image_rgb, depth, coc, gt_dof_rgb=gt_res.image_rgb)

    assert rep_gt.full_ref_psnr_db == pytest.approx(100.0)
    assert rep_gt.full_ref_ssim == pytest.approx(1.0)
    assert rep_naive.full_ref_psnr_db is not None
    assert rep_naive.full_ref_psnr_db < 40.0
    assert "gt_boundary_mae" in rep_naive.extra
    assert rep_naive.extra["gt_boundary_mae"] > rep_gt.extra["gt_boundary_mae"]


def test_benchmark_suite_ablation_runtime_and_exporters(
    synthetic_step_scene: tuple[FloatImage, FloatMap],
    tmp_path: Path,
) -> None:
    """Verify benchmark harness, guided ablation, runtime profiler, and CSV/MD/LaTeX outputs."""
    pipeline = _MockRefocusPipeline()
    assert isinstance(pipeline, RefocusPipelineProtocol)

    img, depth = synthetic_step_scene
    scene_dir = tmp_path / "Assets" / "synthetic" / "test_step"
    img_path = save_image_rgb(img, scene_dir / "image.png")
    gt_depth_path = scene_dir / "gt_depth.npy"
    np.save(str(gt_depth_path), depth)

    manifest = {
        "schema_version": "1.0",
        "scenes": [
            {
                "scene_id": "test_step",
                "category": "synthetic",
                "image_path": str(img_path),
                "gt_depth_path": str(gt_depth_path),
                "focus_presets": {"near": 0.90, "far": 0.15},
                "reference_optics": {
                    "max_blur_radius": 12.0,
                    "aperture": 1.0,
                    "focal_range": 0.05,
                    "bokeh_shape": "disk",
                },
            }
        ],
    }
    index_path = tmp_path / "Assets" / "dataset_index.json"
    index_path.write_text(json.dumps(manifest), encoding="utf-8")

    # 1. Benchmark suite
    methods: tuple[RendererMethod, ...] = ("uniform", "naive_depth", "occlusion_layered", "gather_bokeh")
    reports = run_benchmark_suite(
        pipeline,
        index_path,
        methods=methods,
        focus_presets=("near",),
        use_gt_depth_for_synthetic=True,
    )
    assert len(reports) == 4
    assert all(isinstance(r, MetricReport) for r in reports)

    # 2. Guided filter ablation
    ablation = run_guided_filter_ablation(
        pipeline,
        index_path,
        methods=("occlusion_layered",),
        focus_presets=("near",),
    )
    assert len(ablation) == 2
    assert {r.use_guided_refinement for r in ablation} == {False, True}

    # 3. Runtime benchmark
    rt_rows = run_runtime_benchmark(
        pipeline,
        resolutions=((64, 48), (128, 96)),
        methods=("uniform", "occlusion_layered"),
        repeats=1,
    )
    assert len(rt_rows) == 4
    assert all(row["depth_ms"] >= 0.0 and row["render_ms"] >= 0.0 for row in rt_rows)

    # 4. Aggregation + CSV / Markdown / LaTeX exports
    agg = aggregate_reports_by_method(reports)
    assert len(agg) == 4

    csv_path = save_metrics_csv(reports, tmp_path / "metrics.csv")
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert rows[0]["scene_id"] == "test_step"

    md_table = format_markdown_table(reports, aggregate=True)
    assert "| Method |" in md_table
    assert "Occlusion-Aware Layered" in md_table

    latex_table = format_latex_table(reports, aggregate=True)
    assert r"\begin{table*}" in latex_table
    assert r"\toprule" in latex_table
    assert r"\bottomrule" in latex_table


def test_plotting_helpers_render_clean_pngs_headless(
    synthetic_step_scene: tuple[FloatImage, FloatMap],
    default_focus_params: FocusParams,
    tmp_path: Path,
) -> None:
    """All 4 IEEE figure generators render crisp, valid PNGs in headless Agg backend."""
    assert matplotlib.get_backend().lower() == "agg"

    img, depth = synthetic_step_scene
    coc_engine = ThinLensCoCEngine()
    coc = coc_engine.compute_coc(depth, default_focus_params)

    res_u = UniformBlurRenderer().render(img, depth, coc, default_focus_params)
    res_n = NaiveDepthBlurRenderer().render(img, depth, coc, default_focus_params)
    res_o = OcclusionLayeredBokehRenderer().render(img, depth, coc, default_focus_params)
    res_g = GatherBokehRenderer(num_samples=16).render(img, depth, coc, default_focus_params)

    method_outputs = {
        "uniform": res_u.image_rgb,
        "naive_depth": res_n.image_rgb,
        "occlusion_layered": res_o.image_rgb,
        "gather_bokeh": res_g.image_rgb,
    }

    # 1. Comparison figure
    comp_path = generate_comparison_figure(
        img,
        depth,
        coc,
        method_outputs,
        tmp_path / "fig_comparison.png",
        max_blur_radius=default_focus_params.max_blur_radius,
        title="Method Comparison",
        dpi=150,
    )

    # 2. Boundary crop figure
    crop_path = generate_boundary_crop_figure(
        img,
        depth,
        method_outputs,
        tmp_path / "fig_boundary_crop.png",
        zoom_factor=3.0,
        title="Boundary Halo Inspection",
        dpi=150,
    )

    # 3. Focus sweep + aperture sweep figure
    sweep_path = generate_focus_sweep_figure(
        focus_outputs={"Near Focus": res_o.image_rgb, "Mid Focus": res_n.image_rgb, "Far Focus": res_u.image_rgb},
        aperture_outputs={"f/1.4": res_o.image_rgb, "f/2.8": res_g.image_rgb, "f/5.6": img},
        output_path=tmp_path / "fig_focus_sweep.png",
        title="Focus and Aperture Sweep",
        dpi=150,
    )

    # 4. Ablation and metrics charts
    reports = [
        evaluate_refocus(img, res_u.image_rgb, depth, coc, scene_id="s1", method="uniform", use_guided_refinement=True, render_ms=2.0),
        evaluate_refocus(img, res_n.image_rgb, depth, coc, scene_id="s1", method="naive_depth", use_guided_refinement=True, render_ms=5.0),
        evaluate_refocus(img, res_o.image_rgb, depth, coc, scene_id="s1", method="occlusion_layered", use_guided_refinement=True, render_ms=12.0),
        evaluate_refocus(img, res_g.image_rgb, depth, coc, scene_id="s1", method="gather_bokeh", use_guided_refinement=True, render_ms=8.0),
    ]
    ablation_reports = [
        evaluate_refocus(img, res_n.image_rgb, depth, coc, scene_id="s1", method="occlusion_layered", use_guided_refinement=False, render_ms=12.0),
        evaluate_refocus(img, res_o.image_rgb, depth, coc, scene_id="s1", method="occlusion_layered", use_guided_refinement=True, render_ms=12.0),
    ]
    runtime_rows = [
        {"width": 320, "height": 240, "resolution": "320x240", "megapixels": 0.0768, "method": "uniform", "depth_ms": 40.0, "render_ms": 2.0},
        {"width": 320, "height": 240, "resolution": "320x240", "megapixels": 0.0768, "method": "occlusion_layered", "depth_ms": 40.0, "render_ms": 15.0},
        {"width": 640, "height": 480, "resolution": "640x480", "megapixels": 0.3072, "method": "uniform", "depth_ms": 95.0, "render_ms": 6.0},
        {"width": 640, "height": 480, "resolution": "640x480", "megapixels": 0.3072, "method": "occlusion_layered", "depth_ms": 95.0, "render_ms": 55.0},
    ]
    chart_paths = generate_ablation_and_metrics_charts(
        reports,
        tmp_path / "charts",
        ablation_reports=ablation_reports,
        runtime_rows=runtime_rows,
        dpi=150,
    )
    assert set(chart_paths.keys()) == {"metrics_comparison", "guided_filter_ablation", "runtime_scaling"}

    all_pngs = [comp_path, crop_path, sweep_path, *chart_paths.values()]
    for png in all_pngs:
        assert png.is_file()
        assert png.stat().st_size > 1000
        loaded = cv2.imread(str(png), cv2.IMREAD_COLOR)
        assert loaded is not None
        assert loaded.shape[0] > 100 and loaded.shape[1] > 100
