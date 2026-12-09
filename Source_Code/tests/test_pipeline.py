"""Unit and integration tests for TKT-06 (Registry, RefocusPipeline, CLI)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import cli
from refocus.config import DEFAULT_DEVICE, RENDERER_METHODS
from refocus.depth import MockDepthEstimator
from refocus.interfaces import RefocusPipelineProtocol, RefocusRenderer
from refocus.io_utils import load_image_rgb, save_image_rgb
from refocus.optics import GuidedDepthRefiner
from refocus.pipeline import RefocusPipeline
from refocus.renderers.registry import get_renderer, list_renderers
from refocus.types import DepthResult, FocusParams


def _make_synthetic_scene(h: int = 64, w: int = 80) -> np.ndarray:
    """Create a deterministic high-contrast synthetic RGB scene with a sharp foreground box."""
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Cool textured background
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img[..., 0] = 0.15 + 0.10 * np.sin(xx * 0.25)
    img[..., 1] = 0.30 + 0.10 * np.cos(yy * 0.25)
    img[..., 2] = 0.65
    # Warm bright foreground box
    img[16:48, 20:56, 0] = 0.92
    img[16:48, 20:56, 1] = 0.25
    img[16:48, 20:56, 2] = 0.12
    return np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)


class _CountingDepthEstimator:
    """Wrapper around MockDepthEstimator that counts how many times estimate() is called."""

    def __init__(self, mode: str = "radial") -> None:
        self._inner = MockDepthEstimator(mode=mode)  # type: ignore[arg-type]
        self.model_name = self._inner.model_name
        self.device = self._inner.device
        self.calls: int = 0

    def estimate(self, image_rgb: np.ndarray, *, cache_key: str | None = None) -> DepthResult:
        self.calls += 1
        return self._inner.estimate(image_rgb, cache_key=cache_key)


class _CountingRefiner:
    """Wrapper around GuidedDepthRefiner that counts how many times refine() is called."""

    def __init__(self) -> None:
        self._inner = GuidedDepthRefiner()
        self.calls: int = 0

    def refine(
        self,
        image_rgb: np.ndarray,
        depth_map: np.ndarray,
        *,
        radius: int = 8,
        eps: float = 1e-3,
    ) -> np.ndarray:
        self.calls += 1
        return self._inner.refine(image_rgb, depth_map, radius=radius, eps=eps)


# ---------------------------------------------------------------------------
# Renderer Registry Tests
# ---------------------------------------------------------------------------


def test_list_renderers_matches_canonical_order() -> None:
    methods = list_renderers()
    assert methods == list(RENDERER_METHODS)
    assert methods == ["uniform", "naive_depth", "occlusion_layered", "gather_bokeh"]


@pytest.mark.parametrize("method", RENDERER_METHODS)
def test_get_renderer_returns_valid_protocol_instance(method: str) -> None:
    renderer = get_renderer(method)
    assert isinstance(renderer, RefocusRenderer)
    assert renderer.name == method


def test_get_renderer_unknown_method_raises() -> None:
    with pytest.raises(ValueError, match="Unknown renderer method"):
        get_renderer("does_not_exist")


# ---------------------------------------------------------------------------
# RefocusPipeline Protocol & Orchestration Tests
# ---------------------------------------------------------------------------


def test_pipeline_satisfies_protocol_and_cpu_defaults() -> None:
    pipe_mock = RefocusPipeline(depth_estimator=MockDepthEstimator())
    assert isinstance(pipe_mock, RefocusPipelineProtocol)
    assert pipe_mock.available_methods() == list_renderers()
    assert pipe_mock.device == DEFAULT_DEVICE == "cpu"

    # Default constructor must remain lazy (no model download) and default to CPU
    pipe_default = RefocusPipeline()
    assert isinstance(pipe_default, RefocusPipelineProtocol)
    assert pipe_default.device == "cpu"
    assert pipe_default.model_key == "v2-small"


def test_estimate_depth_refine_toggle() -> None:
    img = _make_synthetic_scene()
    pipe = RefocusPipeline(depth_estimator=MockDepthEstimator(mode="radial"))

    res_refined = pipe.estimate_depth(img, refine=True)
    assert res_refined.refined_depth is not None
    assert np.array_equal(res_refined.active_depth, res_refined.refined_depth)
    assert not np.allclose(res_refined.raw_depth, res_refined.refined_depth)

    res_raw = pipe.estimate_depth(img, refine=False)
    assert res_raw.refined_depth is None
    assert np.array_equal(res_raw.active_depth, res_raw.raw_depth)


@pytest.mark.parametrize("method", RENDERER_METHODS)
def test_refocus_all_methods_end_to_end(method: str) -> None:
    img = _make_synthetic_scene()
    pipe = RefocusPipeline(depth_estimator=MockDepthEstimator(mode="radial"))
    params = FocusParams(
        focus_depth=0.75,
        aperture=1.2,
        max_blur_radius=12.0,
        bokeh_shape="disk",
        num_layers=6,
        method=method,  # type: ignore[arg-type]
    )

    result = pipe.refocus(img, params)
    assert result.method == method
    assert result.image_rgb.shape == img.shape
    assert result.image_rgb.dtype == np.float32
    assert float(result.image_rgb.min()) >= 0.0
    assert float(result.image_rgb.max()) <= 1.0
    assert result.coc_map.shape == img.shape[:2]
    assert result.depth_used.shape == img.shape[:2]
    assert result.render_ms >= 0.0
    assert result.metadata["depth_model"] == "mock-depth-radial"
    assert result.metadata["use_guided_refinement"] is True


def test_refocus_respects_focus_point_sampling() -> None:
    img = _make_synthetic_scene(h=48, w=80)
    # Gradient depth: x=0 -> 0.0 (far), x=79 -> 1.0 (near)
    pipe = RefocusPipeline(depth_estimator=MockDepthEstimator(mode="gradient"))

    params_left = FocusParams(
        focus_depth=0.5,
        focus_point=(4, 24),
        use_guided_refinement=False,
        method="occlusion_layered",
        max_blur_radius=10.0,
        num_layers=6,
    )
    params_right = FocusParams(
        focus_depth=0.5,
        focus_point=(75, 24),
        use_guided_refinement=False,
        method="occlusion_layered",
        max_blur_radius=10.0,
        num_layers=6,
    )

    res_left = pipe.refocus(img, params_left)
    res_right = pipe.refocus(img, params_right)

    assert res_left.params.focus_depth < 0.15
    assert res_right.params.focus_depth > 0.85
    assert res_left.metadata["resolved_focus_depth"] == pytest.approx(res_left.params.focus_depth)
    assert res_right.metadata["resolved_focus_depth"] == pytest.approx(res_right.params.focus_depth)


def test_refocus_guided_refinement_ablation_with_shared_depth() -> None:
    img = _make_synthetic_scene()
    estimator = _CountingDepthEstimator(mode="radial")
    refiner = _CountingRefiner()
    pipe = RefocusPipeline(depth_estimator=estimator, depth_refiner=refiner)

    # Precompute depth with refinement enabled (contains both raw_depth and refined_depth)
    shared = pipe.estimate_depth(img, refine=True)
    assert shared.refined_depth is not None
    assert not np.allclose(shared.raw_depth, shared.refined_depth)
    assert estimator.calls == 1
    assert refiner.calls == 1

    res_guided = pipe.refocus(
        img,
        FocusParams(focus_depth=0.6, use_guided_refinement=True, method="occlusion_layered", num_layers=6),
        depth_result=shared,
    )
    res_unguided = pipe.refocus(
        img,
        FocusParams(focus_depth=0.6, use_guided_refinement=False, method="occlusion_layered", num_layers=6),
        depth_result=shared,
    )

    # Must strictly honor use_guided_refinement even when sharing the same DepthResult
    assert np.array_equal(res_guided.depth_used, shared.refined_depth)
    assert np.array_equal(res_unguided.depth_used, shared.raw_depth)
    assert not np.allclose(res_guided.depth_used, res_unguided.depth_used)
    assert estimator.calls == 1
    assert refiner.calls == 1

    # Passing a raw-only DepthResult with use_guided_refinement=True must refine on demand
    raw_only = pipe.estimate_depth(img, refine=False)
    assert raw_only.refined_depth is None
    res_on_demand = pipe.refocus(
        img,
        FocusParams(focus_depth=0.6, use_guided_refinement=True, method="uniform"),
        depth_result=raw_only,
    )
    assert refiner.calls == 2
    assert not np.allclose(res_on_demand.depth_used, raw_only.raw_depth)


def test_compare_methods_estimates_and_refines_depth_once() -> None:
    img = _make_synthetic_scene()
    estimator = _CountingDepthEstimator(mode="radial")
    refiner = _CountingRefiner()
    pipe = RefocusPipeline(depth_estimator=estimator, depth_refiner=refiner)

    methods = ("uniform", "naive_depth", "occlusion_layered", "gather_bokeh")
    params = FocusParams(
        focus_depth=0.7,
        aperture=1.0,
        max_blur_radius=10.0,
        num_layers=6,
        use_guided_refinement=True,
    )
    results = pipe.compare_methods(img, params, methods=methods)

    assert list(results.keys()) == list(methods)
    assert estimator.calls == 1
    assert refiner.calls == 1
    for m in methods:
        assert results[m].method == m
        assert results[m].image_rgb.shape == img.shape
        assert np.array_equal(results[m].depth_used, results[methods[0]].depth_used)


def test_compare_methods_rejects_unknown_method_before_depth() -> None:
    img = _make_synthetic_scene()
    estimator = _CountingDepthEstimator(mode="radial")
    pipe = RefocusPipeline(depth_estimator=estimator)

    with pytest.raises(ValueError, match="Unknown renderer method"):
        pipe.compare_methods(img, FocusParams(), methods=("uniform", "bogus_method"))  # type: ignore[arg-type]
    assert estimator.calls == 0


# ---------------------------------------------------------------------------
# CLI Tests
# ---------------------------------------------------------------------------


def test_cli_refocus_with_save_maps_and_focus_point(tmp_path: Path) -> None:
    in_path = tmp_path / "scene.png"
    out_path = tmp_path / "refocused.png"
    img = _make_synthetic_scene(h=48, w=64)
    save_image_rgb(img, in_path)

    rc = cli.main(
        [
            "refocus",
            "--input",
            str(in_path),
            "--output",
            str(out_path),
            "--focus-point",
            "32",
            "24",
            "--aperture",
            "1.2",
            "--max-blur",
            "12",
            "--shape",
            "hexagon",
            "--num-layers",
            "6",
            "--method",
            "occlusion_layered",
            "--save-maps",
            "--mock-depth",
        ]
    )
    assert rc == 0
    assert out_path.is_file()
    depth_vis = tmp_path / "refocused_depth.png"
    coc_vis = tmp_path / "refocused_coc.png"
    assert depth_vis.is_file()
    assert coc_vis.is_file()

    loaded = load_image_rgb(out_path)
    assert loaded.shape == img.shape


def test_cli_compare_writes_all_method_outputs(tmp_path: Path) -> None:
    in_path = tmp_path / "scene.png"
    out_dir = tmp_path / "comparison"
    img = _make_synthetic_scene(h=48, w=64)
    save_image_rgb(img, in_path)

    rc = cli.main(
        [
            "compare",
            "--input",
            str(in_path),
            "--output-dir",
            str(out_dir),
            "--focus-depth",
            "0.8",
            "--max-blur",
            "10",
            "--num-layers",
            "6",
            "--methods",
            "uniform",
            "naive_depth",
            "occlusion_layered",
            "gather_bokeh",
            "--no-guided-refinement",
            "--save-maps",
            "--mock-depth",
        ]
    )
    assert rc == 0
    for method in RENDERER_METHODS:
        out_file = out_dir / f"{method}.png"
        assert out_file.is_file()
        assert load_image_rgb(out_file).shape == img.shape
    assert (out_dir / "depth.png").is_file()
    assert (out_dir / "coc.png").is_file()


def test_cli_subprocess_entrypoint(tmp_path: Path) -> None:
    in_path = tmp_path / "input.png"
    out_path = tmp_path / "output.png"
    img = _make_synthetic_scene(h=40, w=56)
    save_image_rgb(img, in_path)

    cli_script = Path(__file__).resolve().parent.parent / "cli.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(cli_script),
            "refocus",
            "--input",
            str(in_path),
            "--output",
            str(out_path),
            "--focus-depth",
            "0.7",
            "--max-blur",
            "8",
            "--num-layers",
            "4",
            "--mock-depth",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    assert out_path.is_file()
    assert load_image_rgb(out_path).shape == img.shape


def test_cli_parser_defaults_and_subject_lock_flag() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(
        [
            "refocus",
            "--input",
            "in.png",
            "--output",
            "out.png",
            "--focus-point",
            "10",
            "20",
            "--subject-lock",
        ]
    )
    assert args.subject_lock is True
    assert args.focal_range == pytest.approx(0.025)
    assert args.guided_radius == 5
    assert args.guided_eps == pytest.approx(2e-3)
    assert args.model_key == "v2-base"
