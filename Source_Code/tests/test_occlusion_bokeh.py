"""Unit and quantitative anti-bleeding tests for TKT-04 occlusion-aware bokeh renderers."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from refocus.interfaces import RefocusRenderer
from refocus.renderers.kernels import (
    apply_highlight_boost,
    convolve_psf,
    invert_highlight_boost,
    make_bokeh_kernel,
)
from refocus.renderers.occlusion_bokeh import (
    GatherBokehRenderer,
    OcclusionLayeredBokehRenderer,
)
from refocus.types import BokehShape, FloatMap, FocusParams, RefocusResult


def _simple_signed_coc(depth_map: FloatMap, params: FocusParams) -> FloatMap:
    """Compute a clean thin-lens signed CoC map for self-contained renderer tests."""
    diff = depth_map - np.float32(params.focus_depth)
    abs_diff = np.abs(diff)
    effective = np.maximum(abs_diff - np.float32(params.focal_range), np.float32(0.0))
    scale = np.float32(params.aperture * params.max_blur_radius / max(1.0 - params.focal_range, 1e-4))
    coc = np.sign(diff) * np.minimum(effective * scale, np.float32(params.max_blur_radius))
    return np.ascontiguousarray(coc, dtype=np.float32)


def _psnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10(1.0 / mse))


# ---------------------------------------------------------------------------
# Part A: Aperture PSF Kernels, Highlight Boost, and Convolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", ["gaussian", "disk", "hexagon"])
@pytest.mark.parametrize("radius", [0.0, 0.2, 1.0, 3.5, 7.0, 12.0, 20.0])
def test_make_bokeh_kernel_properties(shape: BokehShape, radius: float) -> None:
    kernel = make_bokeh_kernel(radius, shape)
    assert kernel.ndim == 2
    assert kernel.dtype == np.float32
    assert kernel.shape[0] == kernel.shape[1]
    assert kernel.shape[0] % 2 == 1
    assert float(kernel.min()) >= 0.0
    assert abs(float(kernel.sum(dtype=np.float64)) - 1.0) < 1e-5


def test_make_bokeh_kernel_shapes_are_distinct() -> None:
    k_disk = make_bokeh_kernel(12.0, "disk")
    k_hex = make_bokeh_kernel(12.0, "hexagon")
    k_gauss = make_bokeh_kernel(12.0, "gaussian")
    assert k_disk.shape == k_hex.shape
    assert not np.allclose(k_disk, k_hex, atol=1e-4)
    # Center of Gaussian is strictly higher than uniform disk
    c_g = k_gauss.shape[0] // 2
    c_d = k_disk.shape[0] // 2
    assert float(k_gauss[c_g, c_g]) > float(k_disk[c_d, c_d])


def test_make_bokeh_kernel_invalid_shape_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported bokeh shape"):
        make_bokeh_kernel(5.0, "pentagon")  # type: ignore[arg-type]


@pytest.mark.parametrize("radius", [0.0, 3.0, 7.0, 8.0, 14.0])
@pytest.mark.parametrize("channels", [None, 3, 4])
def test_convolve_psf_energy_conservation(radius: float, channels: int | None) -> None:
    kernel = make_bokeh_kernel(radius, "disk")
    shape = (64, 80) if channels is None else (64, 80, channels)
    const = np.full(shape, 0.73, dtype=np.float32)
    out = convolve_psf(const, kernel)
    assert out.shape == const.shape
    assert out.dtype == np.float32
    assert np.max(np.abs(out - const)) < 1e-4


def test_highlight_boost_roundtrip_and_midtone_preservation() -> None:
    vals = np.linspace(0.0, 1.0, 101, dtype=np.float32).reshape(1, 101, 1)
    img = np.repeat(vals, 3, axis=2)

    boosted, eff = apply_highlight_boost(img, boost=2.5)
    assert eff == pytest.approx(2.5)
    # Midtones <= 0.85 are untouched
    mid_mask = img <= 0.85
    assert np.allclose(boosted[mid_mask], img[mid_mask], atol=1e-6)
    # Highlights > 0.85 are strictly expanded
    hi_mask = img > 0.86
    assert np.all(boosted[hi_mask] > img[hi_mask])

    recovered = invert_highlight_boost(boosted, eff)
    assert np.max(np.abs(recovered - img)) < 1e-5


# ---------------------------------------------------------------------------
# Part B & C: Renderer Protocol, Anti-Bleeding, Occlusion, and Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("renderer", [OcclusionLayeredBokehRenderer(), GatherBokehRenderer()])
def test_renderer_protocol_and_result_contract(
    renderer: RefocusRenderer,
    synthetic_step_scene: tuple[np.ndarray, np.ndarray],
    default_focus_params: FocusParams,
) -> None:
    assert isinstance(renderer, RefocusRenderer)
    img, depth = synthetic_step_scene
    coc = _simple_signed_coc(depth, default_focus_params)

    res = renderer.render(img, depth, coc, default_focus_params)
    assert isinstance(res, RefocusResult)
    assert res.method == renderer.name
    assert res.image_rgb.shape == img.shape
    assert res.image_rgb.dtype == np.float32
    assert float(res.image_rgb.min()) >= 0.0
    assert float(res.image_rgb.max()) <= 1.0
    assert res.render_ms >= 0.0


def test_occlusion_layered_anti_bleeding_foreground_focus(
    synthetic_step_scene: tuple[np.ndarray, np.ndarray],
) -> None:
    """Quantitative proof: focused on foreground (d=0.90), foreground stays sharp (PSNR > 35 dB)
    and red foreground color does NOT bleed into the blurred blue-green background.
    """
    img, depth = synthetic_step_scene
    params = FocusParams(
        focus_depth=0.90,
        aperture=1.0,
        max_blur_radius=12.0,
        focal_range=0.05,
        bokeh_shape="disk",
        num_layers=12,
    )
    coc = _simple_signed_coc(depth, params)
    renderer = OcclusionLayeredBokehRenderer()
    res = renderer.render(img, depth, coc, params)
    out = res.image_rgb

    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    fg_mask = (yy >= 32) & (yy < 96) & (xx >= 48) & (xx < 112)
    fg_interior = (yy >= 34) & (yy < 94) & (xx >= 50) & (xx < 110)

    # 1. Foreground interior sharpness: PSNR > 35 dB
    fg_psnr = _psnr_db(img[fg_interior], out[fg_interior])
    assert fg_psnr > 35.0, f"Expected foreground PSNR > 35 dB, got {fg_psnr:.2f} dB"

    # 2. Zero red foreground color bleeding into the 10px background ring around the foreground box
    bg_ring = (~fg_mask) & (yy >= 22) & (yy < 106) & (xx >= 38) & (xx < 122)
    # Original background red channel is in [0.10, 0.20]; foreground red is in [0.85, 0.95]
    max_bg_ring_red = float(out[bg_ring, 0].max())
    mean_bg_ring_red = float(out[bg_ring, 0].mean())
    assert max_bg_ring_red < 0.21, f"Red foreground bled into background ring: max R={max_bg_ring_red:.4f}"
    assert abs(mean_bg_ring_red - 0.15) < 0.03

    # 3. Background is actually blurred (green checkerboard variance drops substantially)
    bg_orig_std = float(img[~fg_mask, 1].std())
    bg_out_std = float(out[~fg_mask, 1].std())
    assert bg_out_std < bg_orig_std * 0.5


def test_gather_bokeh_anti_bleeding_foreground_focus(
    synthetic_step_scene: tuple[np.ndarray, np.ndarray],
) -> None:
    """GatherBokehRenderer also preserves sharp foreground and prevents red bleed into background."""
    img, depth = synthetic_step_scene
    params = FocusParams(
        focus_depth=0.90,
        aperture=1.0,
        max_blur_radius=12.0,
        focal_range=0.05,
        bokeh_shape="disk",
    )
    coc = _simple_signed_coc(depth, params)
    renderer = GatherBokehRenderer(num_samples=28)
    res = renderer.render(img, depth, coc, params)
    out = res.image_rgb

    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    fg_mask = (yy >= 32) & (yy < 96) & (xx >= 48) & (xx < 112)
    fg_interior = (yy >= 34) & (yy < 94) & (xx >= 50) & (xx < 110)
    bg_ring = (~fg_mask) & (yy >= 22) & (yy < 106) & (xx >= 38) & (xx < 122)

    fg_psnr = _psnr_db(img[fg_interior], out[fg_interior])
    assert fg_psnr > 35.0, f"Expected gather foreground PSNR > 35 dB, got {fg_psnr:.2f} dB"
    assert float(out[bg_ring, 0].max()) < 0.25


@pytest.mark.parametrize("renderer", [OcclusionLayeredBokehRenderer(), GatherBokehRenderer(num_samples=28)])
def test_background_focus_foreground_blurs_over_without_black_rings(
    renderer: RefocusRenderer,
    synthetic_step_scene: tuple[np.ndarray, np.ndarray],
) -> None:
    """Focused on background (d=0.15): foreground blurs smoothly OVER sharp background
    without harsh black rings around the boundary.
    """
    img, depth = synthetic_step_scene
    params = FocusParams(
        focus_depth=0.15,
        aperture=1.0,
        max_blur_radius=12.0,
        focal_range=0.05,
        bokeh_shape="disk",
        num_layers=12,
    )
    coc = _simple_signed_coc(depth, params)
    res = renderer.render(img, depth, coc, params)
    out = res.image_rgb

    h, w = depth.shape
    yy, xx = np.mgrid[0:h, 0:w]
    fg_mask = (yy >= 32) & (yy < 96) & (xx >= 48) & (xx < 112)

    # Far background (away from foreground blur halo) stays crisp
    far_bg = (yy < 12) | (yy >= 116)
    far_bg_psnr = _psnr_db(img[far_bg], out[far_bg])
    assert far_bg_psnr > 40.0, f"Far background lost sharpness: {far_bg_psnr:.2f} dB"

    # Translucent foreground spreads red color into adjacent background pixels (1-4 px outside box)
    near_outer = (~fg_mask) & (yy >= 28) & (yy < 100) & (xx >= 44) & (xx < 116)
    assert float(out[near_outer, 0].mean()) > float(img[near_outer, 0].mean()) + 0.05

    # No harsh black ring anywhere in the boundary band (4 px inside to 4 px outside)
    boundary_band = (
        (yy >= 28)
        & (yy < 100)
        & (xx >= 44)
        & (xx < 116)
        & ~((yy >= 36) & (yy < 92) & (xx >= 52) & (xx < 108))
    )
    luminance = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
    assert float(luminance[boundary_band].min()) > 0.22, (
        f"Dark ring artifact detected: min boundary luminance={float(luminance[boundary_band].min()):.4f}"
    )


@pytest.mark.parametrize("renderer", [OcclusionLayeredBokehRenderer(), GatherBokehRenderer(num_samples=28)])
@pytest.mark.parametrize("shape", ["gaussian", "disk", "hexagon"])
def test_all_bokeh_shapes_on_ramp_scene(
    renderer: RefocusRenderer,
    shape: BokehShape,
    synthetic_ramp_scene: tuple[np.ndarray, np.ndarray],
) -> None:
    img, depth = synthetic_ramp_scene
    params = FocusParams(
        focus_depth=0.50,
        aperture=1.0,
        max_blur_radius=10.0,
        focal_range=0.05,
        bokeh_shape=shape,
        num_layers=8,
    )
    coc = _simple_signed_coc(depth, params)
    res = renderer.render(img, depth, coc, params)
    assert res.image_rgb.shape == img.shape
    assert np.all(np.isfinite(res.image_rgb))
    assert float(res.image_rgb.min()) >= 0.0
    assert float(res.image_rgb.max()) <= 1.0


@pytest.mark.parametrize("renderer", [OcclusionLayeredBokehRenderer(), GatherBokehRenderer(num_samples=28)])
def test_zero_coc_and_zero_aperture_passthrough(
    renderer: RefocusRenderer,
    synthetic_step_scene: tuple[np.ndarray, np.ndarray],
) -> None:
    img, depth = synthetic_step_scene
    zero_coc = np.zeros_like(depth)
    params = FocusParams(focus_depth=0.5, aperture=1.0, max_blur_radius=12.0)

    res_zero_coc = renderer.render(img, depth, zero_coc, params)
    assert np.max(np.abs(res_zero_coc.image_rgb - img)) < 1e-6
    assert res_zero_coc.metadata.get("passthrough") is True

    params_zero_ap = FocusParams(focus_depth=0.9, aperture=0.0, max_blur_radius=12.0)
    coc = _simple_signed_coc(depth, params)
    res_zero_ap = renderer.render(img, depth, coc, params_zero_ap)
    assert np.max(np.abs(res_zero_ap.image_rgb - img)) < 1e-6


def test_highlight_boost_enhances_specular_bokeh_balls() -> None:
    h, w = 96, 96
    img = np.full((h, w, 3), 0.15, dtype=np.float32)
    # Bright 3x3 specular light source in the center
    img[47:50, 47:50, :] = 1.0
    depth = np.full((h, w), 0.1, dtype=np.float32)

    params_off = FocusParams(
        focus_depth=0.9,
        aperture=1.0,
        max_blur_radius=10.0,
        bokeh_shape="hexagon",
        highlight_boost=0.0,
    )
    params_on = FocusParams(
        focus_depth=0.9,
        aperture=1.0,
        max_blur_radius=10.0,
        bokeh_shape="hexagon",
        highlight_boost=2.5,
    )
    coc = _simple_signed_coc(depth, params_off)

    renderer = OcclusionLayeredBokehRenderer()
    out_off = renderer.render(img, depth, coc, params_off).image_rgb
    out_on = renderer.render(img, depth, coc, params_on).image_rgb

    # Specular bokeh disc center should be brighter with highlight boost enabled
    assert float(out_on[48, 48, 0]) > float(out_off[48, 48, 0]) + 0.02
    # Distant dark background stays identical (<= 0.85 untouched)
    assert abs(float(out_on[5, 5, 0]) - float(out_off[5, 5, 0])) < 1e-4


def test_constant_image_energy_conservation_on_ramp(
    synthetic_ramp_scene: tuple[np.ndarray, np.ndarray],
) -> None:
    _, depth = synthetic_ramp_scene
    const_img = np.full((*depth.shape, 3), 0.65, dtype=np.float32)
    params = FocusParams(focus_depth=0.5, aperture=1.0, max_blur_radius=10.0, num_layers=10)
    coc = _simple_signed_coc(depth, params)

    for renderer in (OcclusionLayeredBokehRenderer(), GatherBokehRenderer(num_samples=28)):
        out = renderer.render(const_img, depth, coc, params).image_rgb
        assert np.max(np.abs(out - const_img)) < 1e-3, f"{renderer.name} failed energy conservation"


def test_continuous_foreground_ramp_no_background_blob_leakage() -> None:
    """Regression test: solid continuous foreground ramp must never leak background blobs."""
    h, w = 128, 160
    img = np.ones((h, w, 3), dtype=np.float32)  # Bright white background
    depth = np.full((h, w), 0.15, dtype=np.float32)

    # Solid dark-red foreground covering bottom half with a continuous depth ramp [0.55, 0.95]
    img[64:, :, 0] = 0.60
    img[64:, :, 1] = 0.10
    img[64:, :, 2] = 0.10
    ramp = np.linspace(0.55, 0.95, w, dtype=np.float32)[None, :].repeat(64, axis=0)
    depth[64:, :] = ramp

    params = FocusParams(
        focus_depth=0.35,
        aperture=1.2,
        max_blur_radius=16.0,
        focal_range=0.04,
        bokeh_shape="disk",
        num_layers=12,
    )
    coc = _simple_signed_coc(depth, params)
    out = OcclusionLayeredBokehRenderer().render(img, depth, coc, params).image_rgb

    # Deep inside the solid foreground ramp (well away from the y=64 seam), color must stay pure
    interior = out[96:, 16:-16]
    expected = img[96:, 16:-16]
    max_err = float(np.max(np.abs(interior - expected)))
    assert max_err < 1e-3, f"Foreground ramp leaked background blobs (max_err={max_err:.4f})"


def test_focal_plane_cliff_crossing_no_sharp_speckles() -> None:
    """Regression test: focusing midground across a near/far cliff must not leave sharp specks."""
    h, w = 128, 160
    img = np.full((h, w, 3), 0.15, dtype=np.float32)  # Dark far background
    depth = np.full((h, w), 0.10, dtype=np.float32)

    # Bright red foreground bar on the left half with a 1-px mid-depth transition seam
    img[:, :80, 0] = 0.90
    img[:, :80, 1] = 0.10
    img[:, :80, 2] = 0.10
    depth[:, :80] = 0.90
    # 1-px interpolated depth seam right at the midground focus depth (0.50)
    depth[:, 80] = 0.50
    img[:, 80, :] = 1.0  # Bright white 1-px seam pixel that would pop as a sharp speckle if unguarded

    params = FocusParams(
        focus_depth=0.50,
        aperture=1.2,
        max_blur_radius=16.0,
        focal_range=0.04,
        bokeh_shape="disk",
        num_layers=12,
    )
    coc = _simple_signed_coc(depth, params)
    out = OcclusionLayeredBokehRenderer().render(img, depth, coc, params).image_rgb

    # The 1-px white seam should be blurred away by the cliff-crossing guard, not left at 1.0!
    seam_max_green = float(np.max(out[16:-16, 80, 1]))
    assert seam_max_green < 0.70, f"Unblurred cliff-crossing speckle detected (max_g={seam_max_green:.3f})"


def test_gather_bokeh_large_radius_smooth_no_stippling() -> None:
    """Regression test: GatherBokehRenderer at large radius must render smooth disks without dot stippling."""
    h, w = 256, 256
    img = np.full((h, w, 3), 0.05, dtype=np.float32)
    # Compact bright specular point source in defocused background
    img[124:132, 124:132, :] = 1.0
    depth = np.full((h, w), 0.08, dtype=np.float32)

    params = FocusParams(
        focus_depth=0.92,
        aperture=1.0,
        max_blur_radius=22.0,
        focal_range=0.03,
        bokeh_shape="disk",
        highlight_boost=0.5,
    )
    coc = _simple_signed_coc(depth, params)
    out = GatherBokehRenderer().render(img, depth, coc, params).image_rgb

    # Inside the bokeh disk (radius 4..12 around center), check smoothness (no isolated polka-dot spikes)
    patch = out[116:140, 116:140, 0]
    laplacian_std = float(np.std(cv2.Laplacian(patch, cv2.CV_32F)))
    assert laplacian_std < 0.08, f"GatherBokehRenderer produced polka-dot stippling (lap_std={laplacian_std:.4f})"
    assert float(np.max(patch)) > 0.12, "Specular bokeh disk vanished"

