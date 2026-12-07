"""Wave-0 contract and I/O utility verification tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from refocus.config import DEFAULT_DEPTH_MODEL, RENDERER_METHODS
from refocus.io_utils import (
    coc_to_colormap,
    depth_to_colormap,
    load_image_rgb,
    save_image_rgb,
    validate_depth_map,
    validate_rgb_image,
)
from refocus.types import DepthResult, FocusParams


def test_focus_params_validation() -> None:
    params = FocusParams(focus_depth=0.75, aperture=1.2, max_blur_radius=16.0)
    assert params.focus_depth == 0.75
    assert params.method == "occlusion_layered"

    with pytest.raises(ValueError):
        FocusParams(focus_depth=1.5)
    with pytest.raises(ValueError):
        FocusParams(aperture=-0.1)
    with pytest.raises(ValueError):
        FocusParams(num_layers=1)


def test_depth_result_active_depth(sample_depth_result: DepthResult) -> None:
    assert sample_depth_result.active_depth.shape == (128, 160)
    raw_only = DepthResult(
        raw_depth=sample_depth_result.raw_depth,
        model_name="test",
        device="cpu",
        inference_ms=0.5,
    )
    assert np.array_equal(raw_only.active_depth, raw_only.raw_depth)


def test_io_roundtrip_and_colormaps(
    synthetic_step_scene: tuple[np.ndarray, np.ndarray],
    tmp_path: Path,
) -> None:
    img, depth = synthetic_step_scene
    validated = validate_rgb_image(img)
    assert validated.dtype == np.float32
    assert validate_depth_map(depth, expected_hw=img.shape[:2]).shape == (128, 160)

    out_path = save_image_rgb(img, tmp_path / "roundtrip.png")
    loaded = load_image_rgb(out_path)
    assert loaded.shape == img.shape
    assert np.allclose(loaded, img, atol=1.0 / 255.0 + 1e-4)

    depth_vis = depth_to_colormap(depth)
    assert depth_vis.shape == img.shape
    assert depth_vis.dtype == np.float32

    coc = (depth - 0.5) * 20.0
    coc_vis = coc_to_colormap(coc, max_blur_radius=10.0)
    assert coc_vis.shape == img.shape
    assert float(coc_vis.min()) >= 0.0 and float(coc_vis.max()) <= 1.0


def test_config_constants() -> None:
    assert "Depth-Anything-V2" in DEFAULT_DEPTH_MODEL
    assert set(RENDERER_METHODS) == {
        "uniform",
        "naive_depth",
        "occlusion_layered",
        "gather_bokeh",
    }
