"""Baseline blur renderers for Topic 07 (TKT-03).

Provides the two comparison baselines required to evaluate occlusion-aware refocusing:
1. `UniformBlurRenderer` (`name = "uniform"`):
   Spatially uniform Gaussian blur using the scene's equivalent global blur radius.
   Demonstrates how depth-unaware blur degrades sharpness in the intended focal plane.
2. `NaiveDepthBlurRenderer` (`name = "naive_depth"`):
   Depth-dependent multi-scale Gaussian stack with per-pixel linear interpolation
   based solely on `|coc_map|`, without foreground/background occlusion separation.
   Keeps the focal plane sharp but exhibits foreground-into-background color bleeding
   across sharp depth discontinuities.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from refocus.io_utils import validate_depth_map, validate_rgb_image
from refocus.types import FloatImage, FloatMap, FocusParams, RefocusResult

_MIN_ACTIVE_COC_PX: float = 0.25


def _validate_coc_map(coc_map: np.ndarray, expected_hw: tuple[int, int]) -> FloatMap:
    """Validate and coerce a signed CoC map to contiguous float32 with matching shape."""
    arr = np.asarray(coc_map, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D coc_map of shape (H, W), got {arr.shape}")
    if arr.shape != expected_hw:
        raise ValueError(
            f"CoC map shape {arr.shape} does not match image shape {expected_hw}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("coc_map contains non-finite values (NaN or Inf)")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _gaussian_blur_rgb(image_rgb: FloatImage, sigma: float) -> FloatImage:
    """Apply an isotropic Gaussian blur to a float32 RGB image in [0, 1]."""
    if sigma <= 1e-4:
        return image_rgb.copy()
    blurred = cv2.GaussianBlur(
        image_rgb,
        ksize=(0, 0),
        sigmaX=float(sigma),
        sigmaY=float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )
    return np.ascontiguousarray(np.clip(blurred, 0.0, 1.0), dtype=np.float32)


class UniformBlurRenderer:
    """Spatially uniform Gaussian blur baseline (`name = "uniform"`).

    Computes a single scene-wide blur radius from the mean out-of-focus `|coc_map|`
    (falling back to `0.5 * aperture * max_blur_radius` if needed, and performing an
    exact pass-through when `aperture == 0`, `max_blur_radius == 0`, or
    `max(|coc_map|) < 0.25`) and applies a uniform Gaussian filter across the entire
    image.
    """

    name: str = "uniform"

    def __init__(self, sigma_scale: float = 0.5) -> None:
        if sigma_scale <= 0.0:
            raise ValueError(f"sigma_scale must be > 0, got {sigma_scale}")
        self.sigma_scale = float(sigma_scale)

    def render(
        self,
        image_rgb: FloatImage,
        depth_map: FloatMap,
        coc_map: FloatMap,
        params: FocusParams,
    ) -> RefocusResult:
        t0 = time.perf_counter()

        img = validate_rgb_image(image_rgb)
        depth = validate_depth_map(depth_map, expected_hw=img.shape[:2])
        coc = _validate_coc_map(coc_map, expected_hw=img.shape[:2])

        abs_coc = np.abs(coc)
        max_abs_coc = float(abs_coc.max()) if abs_coc.size > 0 else 0.0
        mean_abs_coc = float(abs_coc.mean()) if abs_coc.size > 0 else 0.0

        if (
            params.aperture <= 0.0
            or params.max_blur_radius <= 0.0
            or max_abs_coc < _MIN_ACTIVE_COC_PX
        ):
            out = np.ascontiguousarray(img.copy(), dtype=np.float32)
            effective_radius = 0.0
            effective_sigma = 0.0
            pass_through = True
        else:
            oof_mask = abs_coc >= _MIN_ACTIVE_COC_PX
            if np.any(oof_mask):
                effective_radius = float(abs_coc[oof_mask].mean())
            else:
                effective_radius = 0.5 * float(params.aperture) * float(params.max_blur_radius)

            if effective_radius < 1e-3:
                effective_radius = 0.5 * float(params.aperture) * float(params.max_blur_radius)

            effective_sigma = effective_radius * self.sigma_scale
            out = _gaussian_blur_rgb(img, effective_sigma)
            pass_through = False

        render_ms = (time.perf_counter() - t0) * 1000.0
        metadata: dict[str, Any] = {
            "effective_radius": float(effective_radius),
            "effective_sigma": float(effective_sigma),
            "mean_abs_coc": float(mean_abs_coc),
            "max_abs_coc": float(max_abs_coc),
            "pass_through": bool(pass_through),
        }
        return RefocusResult(
            image_rgb=out,
            coc_map=coc,
            depth_used=depth,
            method=self.name,
            render_ms=float(render_ms),
            params=params,
            metadata=metadata,
        )


class NaiveDepthBlurRenderer:
    """Depth-aware but occlusion-unaware multi-scale Gaussian stack baseline.

    Builds a stack of uniformly blurred full-RGB images across blur radii
    `[0, r_max]` and linearly interpolates each pixel's RGB value according to
    `|coc_map[y, x]|`. Because no foreground/background matting or occlusion
    separation is performed, sharp depth discontinuities suffer from color
    bleeding and halo artifacts.
    """

    name: str = "naive_depth"

    def __init__(
        self,
        num_levels: int | None = None,
        sigma_scale: float = 0.5,
    ) -> None:
        if num_levels is not None and num_levels < 2:
            raise ValueError(f"num_levels must be >= 2, got {num_levels}")
        if sigma_scale <= 0.0:
            raise ValueError(f"sigma_scale must be > 0, got {sigma_scale}")
        self.num_levels = num_levels
        self.sigma_scale = float(sigma_scale)

    def render(
        self,
        image_rgb: FloatImage,
        depth_map: FloatMap,
        coc_map: FloatMap,
        params: FocusParams,
    ) -> RefocusResult:
        t0 = time.perf_counter()

        img = validate_rgb_image(image_rgb)
        depth = validate_depth_map(depth_map, expected_hw=img.shape[:2])
        coc = _validate_coc_map(coc_map, expected_hw=img.shape[:2])

        n_levels = (
            int(self.num_levels)
            if self.num_levels is not None
            else max(2, int(params.num_layers))
        )
        abs_coc = np.clip(np.abs(coc), 0.0, float(params.max_blur_radius))
        max_abs_coc = float(abs_coc.max()) if abs_coc.size > 0 else 0.0

        if (
            params.aperture <= 0.0
            or params.max_blur_radius <= 0.0
            or max_abs_coc < _MIN_ACTIVE_COC_PX
        ):
            out = np.ascontiguousarray(img.copy(), dtype=np.float32)
            radii_list = [0.0]
            sigmas_list = [0.0]
            pass_through = True
        else:
            r_max = max(max_abs_coc, 1e-6)
            radii = np.linspace(0.0, r_max, n_levels, dtype=np.float32)
            sigmas = radii * self.sigma_scale

            h, w, _ = img.shape
            stack = np.empty((n_levels, h, w, 3), dtype=np.float32)
            stack[0] = img
            for lvl in range(1, n_levels):
                stack[lvl] = _gaussian_blur_rgb(img, float(sigmas[lvl]))

            pos = np.clip((abs_coc / r_max) * float(n_levels - 1), 0.0, float(n_levels - 1))
            idx_lo = np.floor(pos).astype(np.int32)
            idx_hi = np.minimum(idx_lo + 1, n_levels - 1)
            alpha = (pos - idx_lo).astype(np.float32)[..., None]

            yy, xx = np.ogrid[:h, :w]
            low = stack[idx_lo, yy, xx]
            high = stack[idx_hi, yy, xx]
            out = np.ascontiguousarray(
                np.clip((1.0 - alpha) * low + alpha * high, 0.0, 1.0),
                dtype=np.float32,
            )
            radii_list = [float(r) for r in radii]
            sigmas_list = [float(s) for s in sigmas]
            pass_through = False

        render_ms = (time.perf_counter() - t0) * 1000.0
        metadata: dict[str, Any] = {
            "num_levels": int(n_levels),
            "radii": radii_list,
            "sigmas": sigmas_list,
            "effective_sigma": float(sigmas_list[-1]),
            "max_abs_coc": float(max_abs_coc),
            "pass_through": bool(pass_through),
        }
        return RefocusResult(
            image_rgb=out,
            coc_map=coc,
            depth_used=depth,
            method=self.name,
            render_ms=float(render_ms),
            params=params,
            metadata=metadata,
        )


__all__ = ["UniformBlurRenderer", "NaiveDepthBlurRenderer"]
