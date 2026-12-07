"""Shared pytest fixtures for fast, deterministic, offline tests (Wave-0 immutable contract)."""

from __future__ import annotations

import numpy as np
import pytest

from refocus.types import DepthResult, FloatImage, FloatMap, FocusParams


@pytest.fixture()
def synthetic_step_scene() -> tuple[FloatImage, FloatMap]:
    """Return a clean 128x160 two-plane scene with a sharp foreground/background boundary.

    - Background (disparity = 0.15): cool blue-green checkerboard texture.
    - Foreground rectangle (disparity = 0.90): warm red-orange vertical stripe pattern.
    Ideal for unit-testing boundary bleeding, CoC sign, and guided depth alignment.
    """
    h, w = 128, 160
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((yy // 8) + (xx // 8)) % 2).astype(np.float32)

    img = np.zeros((h, w, 3), dtype=np.float32)
    img[..., 0] = 0.10 + 0.10 * checker
    img[..., 1] = 0.35 + 0.30 * checker
    img[..., 2] = 0.65 + 0.25 * (1.0 - checker)

    depth = np.full((h, w), 0.15, dtype=np.float32)

    # Sharp foreground box in center
    fg_mask = (yy >= 32) & (yy < 96) & (xx >= 48) & (xx < 112)
    stripes = ((xx // 4) % 2).astype(np.float32)
    img[fg_mask, 0] = 0.85 + 0.10 * stripes[fg_mask]
    img[fg_mask, 1] = 0.25 + 0.20 * stripes[fg_mask]
    img[fg_mask, 2] = 0.10
    depth[fg_mask] = 0.90

    return np.ascontiguousarray(img), np.ascontiguousarray(depth)


@pytest.fixture()
def synthetic_ramp_scene() -> tuple[FloatImage, FloatMap]:
    """Return a 96x128 smooth horizontal disparity gradient from 0.0 (left) to 1.0 (right)."""
    h, w = 96, 128
    yy, xx = np.mgrid[0:h, 0:w]
    depth = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :].repeat(h, axis=0)
    pattern = (0.5 + 0.45 * np.sin(xx * 0.5) * np.cos(yy * 0.5)).astype(np.float32)
    img = np.stack([pattern, np.clip(pattern * 0.8 + 0.1, 0, 1), 1.0 - pattern * 0.5], axis=-1)
    return np.ascontiguousarray(img, dtype=np.float32), np.ascontiguousarray(depth, dtype=np.float32)


@pytest.fixture()
def sample_depth_result(synthetic_step_scene: tuple[FloatImage, FloatMap]) -> DepthResult:
    """Return a DepthResult matching `synthetic_step_scene`."""
    _, depth = synthetic_step_scene
    return DepthResult(
        raw_depth=depth,
        refined_depth=depth.copy(),
        model_name="mock-depth",
        device="cpu",
        inference_ms=1.0,
        from_cache=False,
    )


@pytest.fixture()
def default_focus_params() -> FocusParams:
    """Return default FocusParams focused on the foreground plane (d=0.90)."""
    return FocusParams(focus_depth=0.90, aperture=1.0, max_blur_radius=12.0, focal_range=0.05)
