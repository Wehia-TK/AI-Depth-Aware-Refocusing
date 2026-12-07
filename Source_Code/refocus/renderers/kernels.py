"""Aperture PSF kernel bank, highlight tone mapping, and fast PSF convolution.

Owned by TKT-04 (Boundary-Preserving Occlusion-Aware Bokeh Renderer).
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import fft as sp_fft

from refocus.types import BokehShape, FloatImage

_HIGHLIGHT_THRESHOLD = 0.85
_HIGHLIGHT_GAIN_SCALE = 3.0
_SPATIAL_RADIUS_THRESHOLD = 7


def make_bokeh_kernel(radius: float, shape: BokehShape = "disk") -> NDArray[np.float32]:
    """Build a normalized, non-negative, odd-sized 2D float32 aperture PSF kernel.

    Args:
        radius: Blur radius in pixels. Values <= 0.25 return a 1x1 identity kernel.
        shape: Aperture geometry — ``"disk"``, ``"hexagon"``, or ``"gaussian"``.

    Returns:
        2D float32 array of odd shape ``(K, K)`` with non-negative entries summing to 1.0.
    """
    r = float(radius)
    if shape not in ("disk", "hexagon", "gaussian"):
        raise ValueError(f"Unsupported bokeh shape: {shape!r}. Expected 'disk', 'hexagon', or 'gaussian'.")

    if r <= 0.25:
        return np.ones((1, 1), dtype=np.float32)

    if shape == "gaussian":
        sigma = max(r / 2.0, 1e-3)
        half = max(1, int(math.ceil(3.0 * sigma)))
        coords = np.arange(-half, half + 1, dtype=np.float32)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        kernel = np.exp(-0.5 * (xx * xx + yy * yy) / (sigma * sigma)).astype(np.float32)
    elif shape == "disk":
        half = max(1, int(math.ceil(r + 0.5)))
        coords = np.arange(-half, half + 1, dtype=np.float32)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        dist = np.hypot(xx, yy)
        # Smooth sub-pixel anti-aliased edge transition across [r - 0.5, r + 0.5]
        kernel = np.clip(r + 0.5 - dist, 0.0, 1.0).astype(np.float32)
    else:  # shape == "hexagon"
        half = max(1, int(math.ceil(r + 0.5)))
        coords = np.arange(-half, half + 1, dtype=np.float32)
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        # Regular 6-blade polygon inscribed in circle of radius r -> inradius r * sqrt(3) / 2
        inradius = r * (math.sqrt(3.0) * 0.5)
        cos30 = math.sqrt(3.0) * 0.5
        sin30 = 0.5
        d1 = np.abs(yy)
        d2 = np.abs(cos30 * xx + sin30 * yy)
        d3 = np.abs(cos30 * xx - sin30 * yy)
        hex_dist = np.maximum(d1, np.maximum(d2, d3))
        kernel = np.clip(inradius + 0.5 - hex_dist, 0.0, 1.0).astype(np.float32)

    total = float(kernel.sum(dtype=np.float64))
    if total <= 0.0:
        return np.ones((1, 1), dtype=np.float32)

    kernel = (kernel / np.float32(total)).astype(np.float32, copy=False)
    return np.ascontiguousarray(kernel, dtype=np.float32)


def apply_highlight_boost(image_rgb: FloatImage, boost: float) -> tuple[FloatImage, float]:
    """Expand bright specular highlights (> 0.85) prior to bokeh convolution.

    Uses a C1-continuous quadratic highlight expansion above ``t = 0.85`` so midtones
    and shadows remain completely unchanged while bright specular pixels gain HDR
    energy for crisp circular/hexagonal bokeh discs.

    Args:
        image_rgb: Float32 RGB image in [0, 1].
        boost: Non-negative boost factor (0.0 disables expansion).

    Returns:
        Tuple of ``(boosted_image_rgb, effective_boost)``.
    """
    b = float(boost)
    img = np.asarray(image_rgb, dtype=np.float32)
    if b <= 0.0:
        return np.ascontiguousarray(img, dtype=np.float32), 0.0

    t = np.float32(_HIGHLIGHT_THRESHOLD)
    span = np.float32(1.0 - _HIGHLIGHT_THRESHOLD)
    k = np.float32((_HIGHLIGHT_GAIN_SCALE * b) / (float(span) * float(span)))

    excess = np.maximum(img - t, np.float32(0.0))
    boosted = img + k * (excess * excess)
    return np.ascontiguousarray(boosted, dtype=np.float32), b


def invert_highlight_boost(image_rgb: FloatImage, boost: float) -> FloatImage:
    """Invert ``apply_highlight_boost`` analytically and clip to [0, 1]."""
    b = float(boost)
    img = np.asarray(image_rgb, dtype=np.float32)
    if b <= 0.0:
        return np.ascontiguousarray(np.clip(img, 0.0, 1.0), dtype=np.float32)

    t = np.float32(_HIGHLIGHT_THRESHOLD)
    span = np.float32(1.0 - _HIGHLIGHT_THRESHOLD)
    k = float((_HIGHLIGHT_GAIN_SCALE * b) / (float(span) * float(span)))

    out = img.copy()
    mask = img > t
    if np.any(mask):
        d = np.maximum(img[mask] - t, np.float32(0.0)).astype(np.float64)
        e = (-1.0 + np.sqrt(1.0 + 4.0 * k * d)) / (2.0 * k)
        out[mask] = (float(t) + e).astype(np.float32)

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


def convolve_psf(img_or_rgba: np.ndarray, kernel: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convolve a 2D ``(H, W)`` or 3D ``(H, W, C)`` float32 array with a 2D PSF kernel.

    Automatically selects ``cv2.filter2D`` for small radii (<= 7 px) and batched
    ``scipy.fft.rfft2`` convolution with edge-replicate padding for large radii (> 7 px),
    preserving exact energy conservation and border consistency.
    """
    arr = np.asarray(img_or_rgba, dtype=np.float32)
    ker = np.asarray(kernel, dtype=np.float32)
    if ker.ndim != 2:
        raise ValueError(f"Expected 2D kernel, got shape {ker.shape}")

    kh, kw = ker.shape
    if kh == 1 and kw == 1:
        val = float(ker[0, 0])
        if abs(val - 1.0) < 1e-7:
            return np.ascontiguousarray(arr.copy(), dtype=np.float32)
        return np.ascontiguousarray(arr * np.float32(val), dtype=np.float32)

    radius_est = max(kh, kw) // 2
    if radius_est <= _SPATIAL_RADIUS_THRESHOLD:
        # Flip kernel so cv2.filter2D (correlation) performs exact convolution
        flipped = np.ascontiguousarray(ker[::-1, ::-1], dtype=np.float32)
        if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] in (1, 3, 4)):
            out = cv2.filter2D(arr, cv2.CV_32F, flipped, borderType=cv2.BORDER_REPLICATE)
            return np.ascontiguousarray(out, dtype=np.float32)
        channels = [
            cv2.filter2D(arr[..., c], cv2.CV_32F, flipped, borderType=cv2.BORDER_REPLICATE)
            for c in range(arr.shape[2])
        ]
        return np.ascontiguousarray(np.stack(channels, axis=-1), dtype=np.float32)

    # Large kernel: batched FFT convolution with replicate padding for exact energy conservation
    pad_h = kh // 2
    pad_w = kw // 2
    h, w = arr.shape[:2]

    if arr.ndim == 2:
        padded = np.pad(arr, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    elif arr.ndim == 3:
        padded = np.pad(arr, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="edge")
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")

    ph, pw = padded.shape[:2]
    fft_h = sp_fft.next_fast_len(ph + kh - 1)
    fft_w = sp_fft.next_fast_len(pw + kw - 1)

    ker_f = sp_fft.rfft2(ker, s=(fft_h, fft_w))
    if padded.ndim == 2:
        arr_f = sp_fft.rfft2(padded, s=(fft_h, fft_w))
        conv_full = sp_fft.irfft2(arr_f * ker_f, s=(fft_h, fft_w))
        start_h = 2 * pad_h
        start_w = 2 * pad_w
        out = conv_full[start_h : start_h + h, start_w : start_w + w]
    else:
        arr_f = sp_fft.rfft2(padded, s=(fft_h, fft_w), axes=(0, 1))
        conv_full = sp_fft.irfft2(arr_f * ker_f[..., None], s=(fft_h, fft_w), axes=(0, 1))
        start_h = 2 * pad_h
        start_w = 2 * pad_w
        out = conv_full[start_h : start_h + h, start_w : start_w + w, :]

    return np.ascontiguousarray(out, dtype=np.float32)
