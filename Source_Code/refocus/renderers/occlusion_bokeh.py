"""Boundary-preserving occlusion-aware bokeh renderers (Topic 07 Core Contribution).

Provides:
- ``OcclusionLayeredBokehRenderer`` (``name = "occlusion_layered"``):
  Back-to-front depth-stratified layered compositor with premultiplied-alpha
  background normalization, sharp in-focus compositing, disocclusion background fill,
  and translucent foreground over-compositing. Eliminates foreground/background color
  bleeding halos across depth discontinuities.
- ``GatherBokehRenderer`` (``name = "gather_bokeh"``):
  CPU-friendly vectorized Vogel-spiral / Fibonacci disk depth-gated gather bokeh
  renderer for fast interactive refocusing and quality-vs-speed benchmarking.

Owned by TKT-04.
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np
from numpy.typing import NDArray

from refocus.io_utils import validate_depth_map, validate_rgb_image
from refocus.renderers.kernels import (
    apply_highlight_boost,
    convolve_psf,
    invert_highlight_boost,
    make_bokeh_kernel,
)
from refocus.types import BokehShape, FloatImage, FloatMap, FocusParams, RefocusResult

_EPS_ALPHA = 1e-5
_INFOCUS_COC_THRESHOLD = 0.25
_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


def _validate_coc_map(coc_map: np.ndarray, expected_hw: tuple[int, int]) -> FloatMap:
    arr = np.asarray(coc_map, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D coc_map of shape (H, W), got {arr.shape}")
    if arr.shape != expected_hw:
        raise ValueError(f"CoC map shape {arr.shape} does not match image shape {expected_hw}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _build_layer_centers(
    c_min: float,
    c_max: float,
    num_layers: int,
) -> NDArray[np.float32]:
    """Build strictly increasing signed-CoC layer centers from back to front.

    Always pins ``0.0`` as an exact layer center whenever the scene spans across
    the focal plane so in-focus pixels receive exact zero-radius sharp compositing
    while transitions into foreground/background blur remain continuous.
    """
    n_total = max(2, int(num_layers))
    if abs(c_max - c_min) < 1e-4:
        return np.array([0.5 * (c_min + c_max)], dtype=np.float32)

    has_bg = c_min < -_INFOCUS_COC_THRESHOLD
    has_fg = c_max > _INFOCUS_COC_THRESHOLD

    if has_bg and has_fg and n_total >= 3:
        n_intervals = n_total - 1
        bg_span = abs(c_min)
        fg_span = abs(c_max)
        n_bg = max(1, min(n_intervals - 1, int(round(n_intervals * (bg_span / (bg_span + fg_span))))))
        n_fg = n_intervals - n_bg
        bg_centers = np.linspace(c_min, 0.0, n_bg + 1, dtype=np.float32)
        fg_centers = np.linspace(0.0, c_max, n_fg + 1, dtype=np.float32)[1:]
        return np.concatenate([bg_centers, fg_centers])

    if has_bg and c_max >= -_INFOCUS_COC_THRESHOLD:
        return np.linspace(c_min, 0.0, n_total, dtype=np.float32)

    if has_fg and c_min <= _INFOCUS_COC_THRESHOLD:
        return np.linspace(0.0, c_max, n_total, dtype=np.float32)

    return np.linspace(c_min, c_max, n_total, dtype=np.float32)


def _build_tent_strata(
    coc_map: FloatMap,
    centers: NDArray[np.float32],
) -> list[tuple[float, FloatMap]]:
    """Compute continuous piecewise-linear (tent) weights summing to 1.0 everywhere."""
    m = int(centers.size)
    if m == 1:
        return [(float(centers[0]), np.ones_like(coc_map, dtype=np.float32))]

    strata: list[tuple[float, FloatMap]] = []
    for k in range(m):
        ck = float(centers[k])
        w = np.zeros_like(coc_map, dtype=np.float32)

        if k == 0:
            w[coc_map <= ck] = 1.0
        else:
            c_prev = float(centers[k - 1])
            left_span = max(ck - c_prev, 1e-6)
            left_mask = (coc_map > c_prev) & (coc_map <= ck)
            w[left_mask] = (coc_map[left_mask] - np.float32(c_prev)) / np.float32(left_span)

        if k == m - 1:
            w[coc_map >= ck] = 1.0
        else:
            c_next = float(centers[k + 1])
            right_span = max(c_next - ck, 1e-6)
            right_mask = (coc_map > ck) & (coc_map < c_next)
            w[right_mask] = (np.float32(c_next) - coc_map[right_mask]) / np.float32(right_span)

        if float(w.max()) > 1e-6:
            strata.append((ck, np.ascontiguousarray(w, dtype=np.float32)))

    return strata


class OcclusionLayeredBokehRenderer:
    """Boundary-preserving occlusion-aware layered depth-of-field compositor.

    Decomposes the scene into a unified back-to-front stack of continuous
    tent-weighted signed-CoC strata (with an exact zero-blur focal layer) and
    composites premultiplied RGB + alpha with a single final alpha normalization.
    This eliminates both foreground/background color-bleeding halos across sharp
    discontinuities and stepped contour banding on continuous depth ramps.
    """

    name: str = "occlusion_layered"

    def render(
        self,
        image_rgb: FloatImage,
        depth_map: FloatMap,
        coc_map: FloatMap,
        params: FocusParams,
    ) -> RefocusResult:
        t0 = time.perf_counter()

        img = validate_rgb_image(image_rgb)
        h, w = img.shape[:2]
        depth = validate_depth_map(depth_map, expected_hw=(h, w))
        coc = _validate_coc_map(coc_map, expected_hw=(h, w))

        max_abs_coc = float(np.max(np.abs(coc))) if coc.size > 0 else 0.0
        if params.aperture <= 0.0 or params.max_blur_radius <= 0.0 or max_abs_coc <= _INFOCUS_COC_THRESHOLD:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RefocusResult(
                image_rgb=img.copy(),
                coc_map=coc,
                depth_used=depth,
                method=self.name,
                render_ms=elapsed_ms,
                params=params,
                metadata={
                    "passthrough": True,
                    "num_layers_used": 0,
                    "bokeh_shape": params.bokeh_shape,
                },
            )

        work_img, boost_val = apply_highlight_boost(img, params.highlight_boost)

        # Suppress 1-pixel focal-plane cliff-crossing speckles:
        # Where a blurred foreground edge (coc > +2 px) directly abuts a blurred background
        # (coc < -2 px), anti-aliased depth interpolation can cross coc == 0 for a single pixel,
        # stamping floating sharp dots onto thin chains/railings. Real in-focus silhouettes have
        # either max <= 0 or min >= 0 and are completely unaffected.
        k3 = np.ones((3, 3), dtype=np.uint8)
        coc_min_3 = cv2.erode(coc, k3, borderType=cv2.BORDER_REPLICATE)
        coc_max_3 = cv2.dilate(coc, k3, borderType=cv2.BORDER_REPLICATE)
        cliff_crossing = (
            (coc_min_3 < np.float32(-2.0))
            & (coc_max_3 > np.float32(2.0))
            & (np.abs(coc) < np.float32(1.5))
        )
        if np.any(cliff_crossing):
            snapped = np.where(coc >= np.float32(0.0), coc_max_3, coc_min_3)
            coc_clean = np.where(cliff_crossing, snapped, coc).astype(np.float32)
        else:
            coc_clean = coc

        c_min = float(np.min(coc_clean))
        c_max = float(np.max(coc_clean))
        centers = _build_layer_centers(c_min, c_max, params.num_layers)
        strata = _build_tent_strata(coc_clean, centers)

        canvas_rgb = np.zeros((h, w, 3), dtype=np.float32)
        canvas_alpha = np.zeros((h, w), dtype=np.float32)
        bg_layers = 0
        fg_layers = 0

        # Unified back-to-front premultiplied-alpha compositing (farthest -> nearest)
        for center_coc, weight in strata:
            radius = abs(center_coc)
            if center_coc < -_INFOCUS_COC_THRESHOLD:
                bg_layers += 1
            elif center_coc > _INFOCUS_COC_THRESHOLD:
                fg_layers += 1

            if radius < _INFOCUS_COC_THRESHOLD:
                # Exact in-focus plane: razor-sharp with zero convolution overhead
                b_rgb = work_img * weight[..., None]
                b_a = weight
            else:
                kernel = make_bokeh_kernel(radius, params.bokeh_shape)
                premult = np.empty((h, w, 4), dtype=np.float32)
                premult[..., :3] = work_img * weight[..., None]
                premult[..., 3] = weight

                blurred = convolve_psf(premult, kernel)
                b_rgb = blurred[..., :3]
                b_a = np.clip(blurred[..., 3], 0.0, 1.0)

            inv_a = 1.0 - b_a
            canvas_rgb = b_rgb + inv_a[..., None] * canvas_rgb
            canvas_alpha = b_a + inv_a * canvas_alpha

        # Single final alpha normalization:
        # - On continuous ramps, overlapping tent weights normalize cleanly to 1.0 (zero blobs/banding)
        # - On sharp occlusion boundaries, foreground occludes background cleanly without color bleed
        valid = canvas_alpha > _EPS_ALPHA
        safe_alpha = np.where(valid, canvas_alpha, 1.0)[..., None]
        normalized_rgb = np.where(valid[..., None], canvas_rgb / safe_alpha, work_img).astype(np.float32)

        out_rgb = invert_highlight_boost(normalized_rgb, boost_val)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return RefocusResult(
            image_rgb=out_rgb,
            coc_map=coc,
            depth_used=depth,
            method=self.name,
            render_ms=elapsed_ms,
            params=params,
            metadata={
                "passthrough": False,
                "num_layers_used": len(strata),
                "bg_layers": bg_layers,
                "fg_layers": fg_layers,
                "bokeh_shape": params.bokeh_shape,
            },
        )


def _vogel_disk_samples(
    num_samples: int,
    shape: BokehShape,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
    """Generate concentric Vogel-spiral / Fibonacci disk sample offsets and weights.

    Returns ``(dx, dy, norm_dist, sample_weight)`` each of shape ``(num_samples,)``.
    """
    idx = np.arange(num_samples, dtype=np.float64)
    r = np.sqrt((idx + 0.5) / float(num_samples))
    theta = idx * _GOLDEN_ANGLE

    if shape == "hexagon":
        # Warp circular radius to a regular 6-blade polygon inscribed in unit circle
        sector = (theta % (math.pi / 3.0)) - (math.pi / 6.0)
        hex_scale = (math.sqrt(3.0) * 0.5) / np.cos(sector)
        r_eff = r * hex_scale
        weights = np.ones(num_samples, dtype=np.float32)
    elif shape == "gaussian":
        r_eff = r
        weights = np.exp(-2.0 * (r * r)).astype(np.float32)
    else:  # "disk"
        r_eff = r
        weights = np.ones(num_samples, dtype=np.float32)

    dx = (r_eff * np.cos(theta)).astype(np.float32)
    dy = (r_eff * np.sin(theta)).astype(np.float32)
    norm_dist = np.hypot(dx, dy).astype(np.float32)
    return dx, dy, norm_dist, weights


class GatherBokehRenderer:
    """CPU-friendly vectorized depth-aware gather bokeh renderer.

    Samples a concentric Vogel-spiral / Fibonacci disk neighborhood around each pixel
    with depth-occlusion gating:
    - Rejects background samples leaking onto closer sharp foreground pixels.
    - Rejects sharp foreground samples bleeding into distant blurred background pixels.
    - Composites blurred foreground samples smoothly over sharp background pixels.
    """

    name: str = "gather_bokeh"

    def __init__(self, num_samples: int = 28) -> None:
        if num_samples < 4:
            raise ValueError(f"num_samples must be >= 4, got {num_samples}")
        self.num_samples = int(num_samples)

    def render(
        self,
        image_rgb: FloatImage,
        depth_map: FloatMap,
        coc_map: FloatMap,
        params: FocusParams,
    ) -> RefocusResult:
        t0 = time.perf_counter()

        img = validate_rgb_image(image_rgb)
        h, w = img.shape[:2]
        depth = validate_depth_map(depth_map, expected_hw=(h, w))
        coc = _validate_coc_map(coc_map, expected_hw=(h, w))

        abs_coc = np.abs(coc)
        max_abs_coc = float(np.max(abs_coc)) if abs_coc.size > 0 else 0.0
        if params.aperture <= 0.0 or params.max_blur_radius <= 0.0 or max_abs_coc <= _INFOCUS_COC_THRESHOLD:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RefocusResult(
                image_rgb=img.copy(),
                coc_map=coc,
                depth_used=depth,
                method=self.name,
                render_ms=elapsed_ms,
                params=params,
                metadata={
                    "passthrough": True,
                    "num_samples": self.num_samples,
                    "bokeh_shape": params.bokeh_shape,
                },
            )

        work_img, boost_val = apply_highlight_boost(img, params.highlight_boost)

        # Dilate foreground positive CoC so sharp background pixels can gather nearby blurred FG
        fg_coc = np.maximum(coc, np.float32(0.0))
        max_fg = float(np.max(fg_coc))
        if max_fg > _INFOCUS_COC_THRESHOLD:
            dil_r = min(max(1, int(math.ceil(max_fg))), 32)
            ksize = 2 * dil_r + 1
            dil_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ksize, ksize))
            dilated_fg = cv2.dilate(fg_coc, dil_kernel, borderType=cv2.BORDER_REPLICATE)
            sample_radius = np.maximum(abs_coc, dilated_fg)
        else:
            sample_radius = abs_coc

        dx_arr, dy_arr, norm_dist_arr, shape_w_arr = _vogel_disk_samples(
            self.num_samples, params.bokeh_shape
        )
        total_shape_w = float(np.sum(shape_w_arr, dtype=np.float64))

        # Pack (R, G, B, depth) into 4-channel float32 for fast SIMD cv2.remap
        rgbd = np.empty((h, w, 4), dtype=np.float32)
        rgbd[..., :3] = work_img
        rgbd[..., 3] = depth

        base_y, base_x = np.mgrid[0:h, 0:w].astype(np.float32)
        delta = np.float32(max(0.03, params.focal_range * 0.5))

        # Two-accumulator gather: base (same-plane + translucent bg) and foreground overlay
        base_rgb = work_img.copy()
        base_w = np.ones((h, w), dtype=np.float32)

        fg_rgb = np.zeros((h, w, 3), dtype=np.float32)
        fg_w = np.zeros((h, w), dtype=np.float32)

        # Center pixel foreground translucency factor (0 when sharp, 1 when blurred)
        center_translucency = np.clip((abs_coc - np.float32(0.5)) / np.float32(2.0), 0.0, 1.0)
        inv_delta = np.float32(1.0 / float(delta))
        inv_15 = np.float32(1.0 / 1.5)

        # Preallocated scratch buffers to minimize per-sample allocations on CPU
        map_x = np.empty((h, w), dtype=np.float32)
        map_y = np.empty((h, w), dtype=np.float32)
        dist = np.empty((h, w), dtype=np.float32)
        sampled_rgbd = np.empty((h, w, 4), dtype=np.float32)
        sampled_r = np.empty((h, w), dtype=np.float32)
        dd = np.empty((h, w), dtype=np.float32)
        is_fg = np.empty((h, w), dtype=np.float32)
        is_bg = np.empty((h, w), dtype=np.float32)
        is_same = np.empty((h, w), dtype=np.float32)
        w_fg = np.empty((h, w), dtype=np.float32)
        w_base = np.empty((h, w), dtype=np.float32)
        tmp = np.empty((h, w), dtype=np.float32)
        rgb_buf = np.empty((h, w, 3), dtype=np.float32)

        for i in range(self.num_samples):
            dx = dx_arr[i]
            dy = dy_arr[i]
            sw = shape_w_arr[i]

            np.multiply(sample_radius, norm_dist_arr[i], out=dist)
            np.multiply(sample_radius, dx, out=map_x)
            map_x += base_x
            np.multiply(sample_radius, dy, out=map_y)
            map_y += base_y

            cv2.remap(
                rgbd,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                dst=sampled_rgbd,
                borderMode=cv2.BORDER_REPLICATE,
            )
            cv2.remap(
                abs_coc,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                dst=sampled_r,
                borderMode=cv2.BORDER_REPLICATE,
            )

            s_rgb = sampled_rgbd[..., :3]
            s_depth = sampled_rgbd[..., 3]

            np.subtract(s_depth, depth, out=dd)
            np.multiply(dd, inv_delta, out=is_fg)
            np.clip(is_fg, 0.0, 1.0, out=is_fg)

            np.multiply(dd, -inv_delta, out=is_bg)
            np.clip(is_bg, 0.0, 1.0, out=is_bg)

            np.add(is_fg, is_bg, out=is_same)
            np.subtract(np.float32(1.0), is_same, out=is_same)
            np.clip(is_same, 0.0, 1.0, out=is_same)

            # Foreground sample q reaches p only if q's blur radius covers dist(p, q)
            np.subtract(sampled_r, dist, out=w_fg)
            w_fg += np.float32(1.0)
            w_fg *= inv_15
            np.clip(w_fg, 0.0, 1.0, out=w_fg)
            w_fg *= is_fg
            w_fg *= sw

            # Background sample q is visible through p only if p itself is out of focus
            np.subtract(abs_coc, dist, out=tmp)
            tmp += np.float32(0.5)
            tmp *= inv_15
            np.clip(tmp, 0.0, 1.0, out=tmp)
            tmp *= center_translucency
            tmp *= is_bg

            # Same-plane sample q contributes when both p and q are blurred enough to overlap
            np.minimum(abs_coc, sampled_r, out=w_base)
            w_base -= dist
            w_base += np.float32(1.0)
            w_base *= inv_15
            np.clip(w_base, 0.0, 1.0, out=w_base)
            w_base *= is_same

            w_base += tmp
            w_base *= sw

            np.multiply(s_rgb, w_base[..., None], out=rgb_buf)
            base_rgb += rgb_buf
            base_w += w_base

            np.multiply(s_rgb, w_fg[..., None], out=rgb_buf)
            fg_rgb += rgb_buf
            fg_w += w_fg

        base_color = base_rgb / np.maximum(base_w[..., None], np.float32(_EPS_ALPHA))
        fg_alpha = np.clip(fg_w / np.float32(max(total_shape_w, 1e-6)), 0.0, 1.0)
        fg_color = np.where(
            fg_w[..., None] > _EPS_ALPHA,
            fg_rgb / np.maximum(fg_w[..., None], np.float32(_EPS_ALPHA)),
            base_color,
        )

        composed = fg_alpha[..., None] * fg_color + (1.0 - fg_alpha[..., None]) * base_color
        out_rgb = invert_highlight_boost(composed, boost_val)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return RefocusResult(
            image_rgb=out_rgb,
            coc_map=coc,
            depth_used=depth,
            method=self.name,
            render_ms=elapsed_ms,
            params=params,
            metadata={
                "passthrough": False,
                "num_samples": self.num_samples,
                "bokeh_shape": params.bokeh_shape,
            },
        )
