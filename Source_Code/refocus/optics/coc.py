"""Signed disparity-linear thin-lens Circle of Confusion (CoC) engine and optical helpers."""

from __future__ import annotations

import numpy as np

from refocus.io_utils import validate_depth_map
from refocus.types import FloatMap, FocusParams


class ThinLensCoCEngine:
    """Computes signed Circle of Confusion (CoC) blur radii in pixels from disparity.

    Follows the disparity-linear thin-lens approximation:
        Delta(x) = d(x) - d_f
        tilde_Delta(x) = sign(Delta(x)) * max(0, |Delta(x)| - tau)
        c(x) = clip(alpha * r_max * tilde_Delta(x) / max(1 - tau, eps), -r_max, +r_max)

    where:
        - c(x) > 0: foreground out-of-focus (closer than focal plane)
        - c(x) == 0: in-focus dead-zone (|d(x) - d_f| <= focal_range)
        - c(x) < 0: background out-of-focus (farther than focal plane)
    """

    def compute_coc(
        self,
        depth_map: FloatMap,
        params: FocusParams,
    ) -> FloatMap:
        """Compute signed CoC radius map in pixels.

        Args:
            depth_map: Normalized disparity map of shape (H, W), float32 in [0, 1].
            params: FocusParams specifying focus_depth, focal_range, aperture, and max_blur_radius.

        Returns:
            Signed CoC map of shape (H, W), contiguous float32 in [-max_blur_radius, +max_blur_radius].
        """
        d = validate_depth_map(depth_map)

        r_max = float(params.max_blur_radius)
        alpha = float(params.aperture)
        if alpha == 0.0 or r_max == 0.0:
            return np.zeros(d.shape, dtype=np.float32)

        d_f = np.float32(params.focus_depth)
        tau = np.float32(params.focal_range)
        denom = np.float32(max(1.0 - float(params.focal_range), 1e-6))

        delta = d - d_f
        mag = np.maximum(np.float32(0.0), np.abs(delta) - tau)
        tilde_delta = np.sign(delta) * mag

        scale = np.float32(alpha * r_max) / denom
        coc = np.clip(tilde_delta * scale, np.float32(-r_max), np.float32(r_max))
        # Ensure exact +0.0 (avoid -0.0) in the dead-zone
        coc = np.where(mag == 0.0, np.float32(0.0), coc)
        return np.ascontiguousarray(coc, dtype=np.float32)


def sample_focus_depth(
    depth_map: FloatMap,
    x: int,
    y: int,
    patch_radius: int = 3,
) -> float:
    """Sample a noise-robust median disparity around a clicked pixel `(x, y)`.

    Out-of-bounds `(x, y)` coordinates are clamped to `[0, W - 1]` and `[0, H - 1]`.

    Args:
        depth_map: Normalized disparity map of shape (H, W), float32 in [0, 1].
        x: Horizontal pixel coordinate (column).
        y: Vertical pixel coordinate (row).
        patch_radius: Half-size of the square neighborhood around `(x, y)` (>= 0).

    Returns:
        Median disparity value in `[0.0, 1.0]` as a Python float.
    """
    if patch_radius < 0:
        raise ValueError(f"patch_radius must be >= 0, got {patch_radius}")

    d = validate_depth_map(depth_map)
    h, w = d.shape
    cx = int(np.clip(int(x), 0, w - 1))
    cy = int(np.clip(int(y), 0, h - 1))

    y0 = max(0, cy - patch_radius)
    y1 = min(h, cy + patch_radius + 1)
    x0 = max(0, cx - patch_radius)
    x1 = min(w, cx + patch_radius + 1)

    return float(np.median(d[y0:y1, x0:x1]))


def f_stop_to_aperture(
    f_stop: float,
    baseline_f_stop: float = 2.8,
) -> float:
    """Convert a photographic f-number (e.g., f/1.4, f/2.8, f/5.6) to `FocusParams.aperture`.

    Aperture scales inversely with f-number relative to `baseline_f_stop`:
    `f/1.4 -> 2.0`, `f/2.8 -> 1.0`, `f/5.6 -> 0.5`, `f/16 -> 0.175` (at baseline `f/2.8`).

    Args:
        f_stop: Photographic f-number (> 0).
        baseline_f_stop: Reference f-number corresponding to aperture 1.0 (> 0).

    Returns:
        Relative aperture scale factor (> 0).
    """
    if f_stop <= 0.0:
        raise ValueError(f"f_stop must be > 0, got {f_stop}")
    if baseline_f_stop <= 0.0:
        raise ValueError(f"baseline_f_stop must be > 0, got {baseline_f_stop}")
    return float(baseline_f_stop / f_stop)
