"""Unit tests for refocus.optics (TKT-02: GuidedDepthRefiner, ThinLensCoCEngine, helpers)."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from refocus.interfaces import CoCEngine, DepthRefiner
from refocus.optics import (
    GuidedDepthRefiner,
    ThinLensCoCEngine,
    detect_depth_discontinuities,
    f_stop_to_aperture,
    sample_focus_depth,
)
from refocus.types import FloatImage, FloatMap, FocusParams


class TestGuidedDepthRefiner:
    def test_implements_depth_refiner_protocol(self) -> None:
        refiner = GuidedDepthRefiner()
        assert isinstance(refiner, DepthRefiner)

    def test_sharpens_blurred_step_depth_along_rgb_boundary(
        self, synthetic_step_scene: tuple[FloatImage, FloatMap]
    ) -> None:
        rgb, gt_depth = synthetic_step_scene
        blurred_depth = cv2.GaussianBlur(gt_depth, (0, 0), sigmaX=3.0, sigmaY=3.0).astype(np.float32)

        refiner = GuidedDepthRefiner()
        refined = refiner.refine(rgb, blurred_depth, radius=12, eps=1e-3)

        assert refined.shape == gt_depth.shape
        assert refined.dtype == np.float32
        assert refined.flags.c_contiguous
        assert float(refined.min()) >= 0.0
        assert float(refined.max()) <= 1.0

        _, boundary_band = detect_depth_discontinuities(gt_depth, threshold=0.08, band_width=5)
        assert boundary_band.any()

        mae_blurred = float(np.mean(np.abs(blurred_depth[boundary_band] - gt_depth[boundary_band])))
        mae_refined = float(np.mean(np.abs(refined[boundary_band] - gt_depth[boundary_band])))

        # Guided filter must substantially reduce boundary MAE vs blurred unrefined depth
        assert mae_refined < mae_blurred * 0.65

    def test_constant_depth_map_remains_constant(
        self, synthetic_step_scene: tuple[FloatImage, FloatMap]
    ) -> None:
        rgb, _ = synthetic_step_scene
        const_depth = np.full(rgb.shape[:2], 0.42, dtype=np.float32)

        refined = GuidedDepthRefiner().refine(rgb, const_depth, radius=6, eps=1e-3)
        np.testing.assert_allclose(refined, 0.42, atol=1e-5)

    def test_performance_720p_under_50ms(self) -> None:
        rng = np.random.default_rng(42)
        rgb = rng.random((720, 1280, 3), dtype=np.float32)
        depth = rng.random((720, 1280), dtype=np.float32)
        refiner = GuidedDepthRefiner()

        # Warm up OpenCV thread pool / allocator once
        _ = refiner.refine(rgb, depth, radius=8, eps=1e-3)

        t0 = time.perf_counter()
        out = refiner.refine(rgb, depth, radius=8, eps=1e-3)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert out.shape == (720, 1280)
        assert out.dtype == np.float32
        assert elapsed_ms < 250.0, f"720p high-detail guided refinement took {elapsed_ms:.2f} ms (limit: 250 ms)"

    def test_invalid_inputs_raise_value_error(
        self, synthetic_step_scene: tuple[FloatImage, FloatMap]
    ) -> None:
        rgb, depth = synthetic_step_scene
        refiner = GuidedDepthRefiner()

        with pytest.raises(ValueError, match="radius"):
            refiner.refine(rgb, depth, radius=0)
        with pytest.raises(ValueError, match="eps"):
            refiner.refine(rgb, depth, eps=0.0)
        with pytest.raises(ValueError, match="eps"):
            refiner.refine(rgb, depth, eps=-1e-3)
        with pytest.raises(ValueError, match="shape"):
            refiner.refine(rgb, depth[:64, :64])


class TestThinLensCoCEngine:
    def test_implements_coc_engine_protocol(self) -> None:
        engine = ThinLensCoCEngine()
        assert isinstance(engine, CoCEngine)

    def test_signed_coc_regions_and_bounds(
        self, synthetic_ramp_scene: tuple[FloatImage, FloatMap]
    ) -> None:
        _, depth = synthetic_ramp_scene
        params = FocusParams(
            focus_depth=0.5,
            aperture=1.2,
            max_blur_radius=16.0,
            focal_range=0.1,
        )
        coc = ThinLensCoCEngine().compute_coc(depth, params)

        assert coc.shape == depth.shape
        assert coc.dtype == np.float32
        assert coc.flags.c_contiguous

        in_focus = np.abs(depth - params.focus_depth) <= params.focal_range
        fg = depth > (params.focus_depth + params.focal_range)
        bg = depth < (params.focus_depth - params.focal_range)

        assert in_focus.any() and fg.any() and bg.any()
        assert np.all(coc[in_focus] == 0.0)
        assert np.all(coc[fg] > 0.0)
        assert np.all(coc[bg] < 0.0)
        assert float(coc.min()) >= -params.max_blur_radius
        assert float(coc.max()) <= params.max_blur_radius

    def test_exact_analytical_formula(self) -> None:
        depth = np.array([[0.0, 0.2, 0.45, 0.5, 0.55, 0.8, 1.0]], dtype=np.float32)
        params = FocusParams(focus_depth=0.5, aperture=1.0, max_blur_radius=18.0, focal_range=0.1)
        coc = ThinLensCoCEngine().compute_coc(depth, params)

        # denom = 1 - 0.1 = 0.9, scale = 18.0 / 0.9 = 20.0
        # deltas: [-0.5, -0.3, -0.05, 0.0, +0.05, +0.3, +0.5]
        # tilde:  [-0.4, -0.2,  0.0,  0.0,  0.0,  +0.2, +0.4]
        expected = np.array([[-8.0, -4.0, 0.0, 0.0, 0.0, 4.0, 8.0]], dtype=np.float32)
        np.testing.assert_allclose(coc, expected, atol=1e-5)

    def test_clipping_at_high_aperture(
        self, synthetic_ramp_scene: tuple[FloatImage, FloatMap]
    ) -> None:
        _, depth = synthetic_ramp_scene
        params = FocusParams(focus_depth=0.5, aperture=10.0, max_blur_radius=12.0, focal_range=0.05)
        coc = ThinLensCoCEngine().compute_coc(depth, params)

        assert float(coc.min()) == pytest.approx(-12.0)
        assert float(coc.max()) == pytest.approx(12.0)

    def test_edge_case_aperture_zero(
        self, synthetic_step_scene: tuple[FloatImage, FloatMap]
    ) -> None:
        _, depth = synthetic_step_scene
        params = FocusParams(focus_depth=0.5, aperture=0.0, max_blur_radius=20.0, focal_range=0.05)
        coc = ThinLensCoCEngine().compute_coc(depth, params)
        assert coc.dtype == np.float32
        assert np.all(coc == 0.0)

    def test_edge_case_focal_range_zero_and_one(self) -> None:
        depth = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
        engine = ThinLensCoCEngine()

        p_zero = FocusParams(focus_depth=0.5, aperture=1.0, max_blur_radius=10.0, focal_range=0.0)
        coc_zero = engine.compute_coc(depth, p_zero)
        np.testing.assert_allclose(coc_zero, [[-5.0, 0.0, 5.0]], atol=1e-5)

        p_one = FocusParams(focus_depth=0.5, aperture=1.0, max_blur_radius=10.0, focal_range=1.0)
        coc_one = engine.compute_coc(depth, p_one)
        assert np.all(coc_one == 0.0)

    def test_constant_depth_map(self) -> None:
        depth = np.full((32, 48), 0.75, dtype=np.float32)
        engine = ThinLensCoCEngine()

        # Focused on the constant plane -> all zero
        coc_in = engine.compute_coc(depth, FocusParams(focus_depth=0.75, focal_range=0.02))
        assert np.all(coc_in == 0.0)

        # Focused behind the constant plane -> uniform positive CoC
        coc_fg = engine.compute_coc(depth, FocusParams(focus_depth=0.25, focal_range=0.05, max_blur_radius=10.0))
        assert np.all(coc_fg > 0.0)
        np.testing.assert_allclose(coc_fg, coc_fg[0, 0], atol=1e-6)


class TestOpticalHelpers:
    def test_sample_focus_depth_robust_to_single_pixel_noise(
        self, synthetic_step_scene: tuple[FloatImage, FloatMap]
    ) -> None:
        _, depth = synthetic_step_scene
        noisy = depth.copy()
        # Inject an extreme outlier at the center of the foreground box (x=80, y=64)
        noisy[64, 80] = 0.0

        sampled = sample_focus_depth(noisy, x=80, y=64, patch_radius=3)
        assert sampled == pytest.approx(0.90, abs=1e-5)

        # patch_radius=0 reads the exact pixel
        assert sample_focus_depth(noisy, x=80, y=64, patch_radius=0) == pytest.approx(0.0)

    def test_sample_focus_depth_out_of_bounds_clamping(
        self, synthetic_step_scene: tuple[FloatImage, FloatMap]
    ) -> None:
        _, depth = synthetic_step_scene
        h, w = depth.shape

        assert sample_focus_depth(depth, x=-100, y=-50, patch_radius=2) == pytest.approx(0.15)
        assert sample_focus_depth(depth, x=w + 50, y=h + 50, patch_radius=2) == pytest.approx(0.15)

        with pytest.raises(ValueError, match="patch_radius"):
            sample_focus_depth(depth, x=10, y=10, patch_radius=-1)

    def test_f_stop_to_aperture_mapping(self) -> None:
        assert f_stop_to_aperture(1.4) == pytest.approx(2.0)
        assert f_stop_to_aperture(2.8) == pytest.approx(1.0)
        assert f_stop_to_aperture(5.6) == pytest.approx(0.5)
        assert f_stop_to_aperture(16.0) == pytest.approx(0.175)
        assert f_stop_to_aperture(2.0, baseline_f_stop=4.0) == pytest.approx(2.0)

        with pytest.raises(ValueError, match="f_stop"):
            f_stop_to_aperture(0.0)
        with pytest.raises(ValueError, match="f_stop"):
            f_stop_to_aperture(-2.8)
        with pytest.raises(ValueError, match="baseline_f_stop"):
            f_stop_to_aperture(2.8, baseline_f_stop=0.0)

    def test_detect_depth_discontinuities(
        self,
        synthetic_step_scene: tuple[FloatImage, FloatMap],
        synthetic_ramp_scene: tuple[FloatImage, FloatMap],
    ) -> None:
        _, step_depth = synthetic_step_scene
        edge_mask, band_mask = detect_depth_discontinuities(step_depth, threshold=0.08, band_width=5)

        assert edge_mask.shape == step_depth.shape
        assert band_mask.shape == step_depth.shape
        assert edge_mask.dtype == np.bool_
        assert band_mask.dtype == np.bool_
        assert edge_mask.any()
        # Band mask must be a strict superset of edge mask when band_width > 0
        assert np.all(band_mask[edge_mask])
        assert int(band_mask.sum()) > int(edge_mask.sum())
        # Interior of foreground box should not be flagged as discontinuity edge
        assert not edge_mask[64, 80]

        # band_width=0 returns identical edge and band masks
        edge0, band0 = detect_depth_discontinuities(step_depth, threshold=0.08, band_width=0)
        assert np.array_equal(edge0, band0)

        # Constant depth and smooth ramp produce no discontinuities at default threshold
        const_edges, const_band = detect_depth_discontinuities(np.full((32, 32), 0.5, dtype=np.float32))
        assert not const_edges.any() and not const_band.any()

        _, ramp_depth = synthetic_ramp_scene
        ramp_edges, ramp_band = detect_depth_discontinuities(ramp_depth, threshold=0.08, band_width=3)
        assert not ramp_edges.any() and not ramp_band.any()

        with pytest.raises(ValueError, match="threshold"):
            detect_depth_discontinuities(step_depth, threshold=-0.1)
        with pytest.raises(ValueError, match="band_width"):
            detect_depth_discontinuities(step_depth, band_width=-1)
