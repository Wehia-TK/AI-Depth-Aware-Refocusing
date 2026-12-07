"""Unit tests for baseline blur renderers (TKT-03)."""

from __future__ import annotations

import numpy as np
import pytest

from refocus.interfaces import RefocusRenderer
from refocus.renderers.baselines import NaiveDepthBlurRenderer, UniformBlurRenderer
from refocus.types import FloatImage, FloatMap, FocusParams, RefocusResult


def _make_step_coc(depth: FloatMap, params: FocusParams) -> FloatMap:
    """Compute a simple signed thin-lens-like CoC map for unit tests."""
    diff = depth - float(params.focus_depth)
    signed_excess = np.sign(diff) * np.maximum(np.abs(diff) - float(params.focal_range), 0.0)
    coc = signed_excess * float(params.aperture) * float(params.max_blur_radius)
    return np.ascontiguousarray(
        np.clip(coc, -params.max_blur_radius, params.max_blur_radius),
        dtype=np.float32,
    )


@pytest.mark.parametrize(
    ("renderer_cls", "expected_name"),
    [
        (UniformBlurRenderer, "uniform"),
        (NaiveDepthBlurRenderer, "naive_depth"),
    ],
)
def test_protocol_and_result_contract(
    renderer_cls: type[UniformBlurRenderer] | type[NaiveDepthBlurRenderer],
    expected_name: str,
    synthetic_step_scene: tuple[FloatImage, FloatMap],
    default_focus_params: FocusParams,
) -> None:
    img, depth = synthetic_step_scene
    coc = _make_step_coc(depth, default_focus_params)
    renderer = renderer_cls()

    assert isinstance(renderer, RefocusRenderer)
    assert renderer.name == expected_name

    result = renderer.render(img, depth, coc, default_focus_params)
    assert isinstance(result, RefocusResult)
    assert result.method == expected_name
    assert result.image_rgb.shape == img.shape
    assert result.image_rgb.dtype == np.float32
    assert result.image_rgb.flags["C_CONTIGUOUS"]
    assert float(result.image_rgb.min()) >= 0.0
    assert float(result.image_rgb.max()) <= 1.0
    assert result.render_ms >= 0.0
    assert result.params == default_focus_params
    assert "effective_sigma" in result.metadata
    assert result.metadata["effective_sigma"] > 0.0
    assert result.metadata["pass_through"] is False

    if expected_name == "naive_depth":
        assert result.metadata["num_levels"] == default_focus_params.num_layers
        assert len(result.metadata["sigmas"]) == default_focus_params.num_layers


@pytest.mark.parametrize(
    "renderer",
    [UniformBlurRenderer(), NaiveDepthBlurRenderer()],
)
def test_passthrough_when_coc_zero_or_aperture_zero(
    renderer: RefocusRenderer,
    synthetic_step_scene: tuple[FloatImage, FloatMap],
    default_focus_params: FocusParams,
) -> None:
    img, depth = synthetic_step_scene

    # Case 1: all-zero CoC map
    zero_coc = np.zeros_like(depth, dtype=np.float32)
    res_zero = renderer.render(img, depth, zero_coc, default_focus_params)
    assert np.array_equal(res_zero.image_rgb, img)
    assert res_zero.metadata["pass_through"] is True
    assert res_zero.metadata["effective_sigma"] == 0.0

    # Case 2: aperture == 0 even with non-zero CoC
    non_zero_coc = _make_step_coc(depth, default_focus_params)
    zero_ap_params = FocusParams(
        focus_depth=default_focus_params.focus_depth,
        aperture=0.0,
        max_blur_radius=default_focus_params.max_blur_radius,
        focal_range=default_focus_params.focal_range,
    )
    res_ap0 = renderer.render(img, depth, non_zero_coc, zero_ap_params)
    assert np.array_equal(res_ap0.image_rgb, img)
    assert res_ap0.metadata["pass_through"] is True

    # Case 3: sub-threshold CoC (< 0.25 px)
    tiny_coc = np.full_like(depth, 0.1, dtype=np.float32)
    res_tiny = renderer.render(img, depth, tiny_coc, default_focus_params)
    assert np.array_equal(res_tiny.image_rgb, img)
    assert res_tiny.metadata["pass_through"] is True


def test_step_scene_uniform_blurs_fg_and_naive_bleeds_edge(
    synthetic_step_scene: tuple[FloatImage, FloatMap],
    default_focus_params: FocusParams,
) -> None:
    img, depth = synthetic_step_scene
    coc = _make_step_coc(depth, default_focus_params)

    uniform_res = UniformBlurRenderer().render(img, depth, coc, default_focus_params)
    naive_res = NaiveDepthBlurRenderer().render(img, depth, coc, default_focus_params)

    # Foreground box is yy in [32, 96), xx in [48, 112)
    fg_interior = (slice(40, 88), slice(56, 104))

    # 1. Uniform blur measurably blurs the in-focus foreground stripes
    fg_orig_std = float(img[fg_interior][..., 1].std())
    fg_uniform_std = float(uniform_res.image_rgb[fg_interior][..., 1].std())
    fg_uniform_mse = float(np.mean((uniform_res.image_rgb[fg_interior] - img[fg_interior]) ** 2))
    assert fg_uniform_std < fg_orig_std * 0.5
    assert fg_uniform_mse > 1e-3

    # 2. Naive depth blur preserves the in-focus foreground interior exactly
    fg_naive_mse = float(np.mean((naive_res.image_rgb[fg_interior] - img[fg_interior]) ** 2))
    assert fg_naive_mse == pytest.approx(0.0, abs=1e-7)

    # 3. Naive depth blur exhibits measurable red-channel bleeding from the warm
    #    foreground box (R ~ 0.85-0.95) into the cool background band (R ~ 0.10-0.20)
    #    immediately outside the foreground boundary (xx in [44, 48) and [112, 116)).
    bg_edge_left = (slice(36, 92), slice(44, 48))
    bg_far = (slice(36, 92), slice(4, 20))

    orig_edge_red = float(img[bg_edge_left][..., 0].mean())
    naive_edge_red = float(naive_res.image_rgb[bg_edge_left][..., 0].mean())
    naive_far_red = float(naive_res.image_rgb[bg_far][..., 0].mean())

    assert naive_edge_red > orig_edge_red + 0.10
    assert naive_edge_red > naive_far_red + 0.10


def test_ramp_scene_naive_depth_varies_blur_with_depth(
    synthetic_ramp_scene: tuple[FloatImage, FloatMap],
) -> None:
    img, depth = synthetic_ramp_scene
    params = FocusParams(focus_depth=0.5, aperture=1.0, max_blur_radius=12.0, focal_range=0.05)
    coc = _make_step_coc(depth, params)

    res = NaiveDepthBlurRenderer(num_levels=10).render(img, depth, coc, params)
    assert res.metadata["num_levels"] == 10

    # Center band (depth ~ 0.5) should be nearly identical to input
    center_mse = float(np.mean((res.image_rgb[:, 58:70] - img[:, 58:70]) ** 2))
    # Far-left and far-right bands (depth ~ 0.0 and 1.0) should be strongly blurred
    left_mse = float(np.mean((res.image_rgb[:, 4:20] - img[:, 4:20]) ** 2))
    right_mse = float(np.mean((res.image_rgb[:, 108:124] - img[:, 108:124]) ** 2))

    assert center_mse < 1e-4
    assert left_mse > center_mse + 1e-2
    assert right_mse > center_mse + 1e-2


def test_validation_errors(
    synthetic_step_scene: tuple[FloatImage, FloatMap],
    default_focus_params: FocusParams,
) -> None:
    img, depth = synthetic_step_scene
    bad_shape_coc = np.zeros((10, 10), dtype=np.float32)
    nan_coc = np.full_like(depth, np.nan, dtype=np.float32)

    for renderer in (UniformBlurRenderer(), NaiveDepthBlurRenderer()):
        with pytest.raises(ValueError, match="shape"):
            renderer.render(img, depth, bad_shape_coc, default_focus_params)
        with pytest.raises(ValueError, match="non-finite"):
            renderer.render(img, depth, nan_coc, default_focus_params)

    with pytest.raises(ValueError, match="sigma_scale"):
        UniformBlurRenderer(sigma_scale=0.0)
    with pytest.raises(ValueError, match="num_levels"):
        NaiveDepthBlurRenderer(num_levels=1)
    with pytest.raises(ValueError, match="sigma_scale"):
        NaiveDepthBlurRenderer(sigma_scale=-0.5)
