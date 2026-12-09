"""Edge-preserving RGB-guided depth refinement and depth discontinuity detection."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from refocus.io_utils import validate_depth_map, validate_rgb_image
from refocus.types import FloatImage, FloatMap


class GuidedDepthRefiner:
    """Fast O(N) RGB-guided filter (He et al., 2013; Fast Guided Filter, He & Sun, 2015).

    Uses OpenCV box filters and analytical vectorized 3x3 symmetric covariance inversion
    in NumPy, with automatic Fast Guided Filter subsampling on high-resolution images
    so coarse neural depth boundaries snap tightly to full-resolution RGB edges in <50 ms.
    """

    def __init__(self, subsample: int | None = None) -> None:
        """Initialize the refiner.

        Args:
            subsample: Optional fixed subsampling factor (>= 1) for Fast Guided Filter.
                When None (default), automatically selects 2 for >=700px images with
                radius >= 6 (preserving full-resolution RGB edge alignment via Fast
                Guided Filter upsampling of linear coefficients) and 1 (exact full-res)
                otherwise.
        """
        if subsample is not None and subsample < 1:
            raise ValueError(f"subsample must be >= 1, got {subsample}")
        self._subsample = subsample

    def _choose_subsample(self, h: int, w: int, radius: int) -> int:
        if self._subsample is not None:
            return self._subsample
        min_dim = min(h, w)
        if min_dim >= 700 and radius >= 6:
            return 2
        return 1

    def refine(
        self,
        image_rgb: FloatImage,
        depth_map: FloatMap,
        *,
        radius: int = 8,
        eps: float = 1e-3,
    ) -> FloatMap:
        """Refine a disparity map using an RGB guidance image.

        Args:
            image_rgb: Guidance RGB image of shape (H, W, 3), float32 in [0, 1].
            depth_map: Input normalized disparity map of shape (H, W), float32 in [0, 1].
            radius: Local window radius in pixels (>= 1); box window is (2*radius + 1).
            eps: Regularization constant (> 0) controlling edge preservation vs. smoothing.

        Returns:
            Edge-aligned disparity map of shape (H, W), contiguous float32 in [0, 1].
        """
        if radius < 1:
            raise ValueError(f"radius must be >= 1, got {radius}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")

        img = validate_rgb_image(image_rgb)
        p = validate_depth_map(depth_map, expected_hw=img.shape[:2])
        h, w = p.shape

        s = self._choose_subsample(h, w, int(radius))
        if s > 1:
            sub_h, sub_w = max(1, h // s), max(1, w // s)
            img_work = cv2.resize(img, (sub_w, sub_h), interpolation=cv2.INTER_AREA)
            p_work = cv2.resize(p, (sub_w, sub_h), interpolation=cv2.INTER_AREA)
            r_work = max(1, int(round(radius / s)))
        else:
            img_work = img
            p_work = p
            r_work = int(radius)

        ksize = (2 * r_work + 1, 2 * r_work + 1)
        border = cv2.BORDER_REFLECT_101
        eps32 = np.float32(eps)

        def box(arr: np.ndarray) -> np.ndarray:
            return cv2.boxFilter(arr, ddepth=cv2.CV_32F, ksize=ksize, borderType=border)

        # Local means of guidance I (3-channel) and input p
        mean_i = box(img_work)
        mean_r = mean_i[..., 0]
        mean_g = mean_i[..., 1]
        mean_b = mean_i[..., 2]
        mean_p = box(p_work)

        # Cross-covariance cov(I, p) across all 3 RGB channels in one boxFilter pass
        mean_ip = box(img_work * p_work[..., None])
        cov_ip_r = mean_ip[..., 0] - mean_r * mean_p
        cov_ip_g = mean_ip[..., 1] - mean_g * mean_p
        cov_ip_b = mean_ip[..., 2] - mean_b * mean_p

        # Symmetric 3x3 covariance matrix (Sigma_k + eps * I) per pixel (batched 3-ch boxFilter)
        i_r = img_work[..., 0]
        i_g = img_work[..., 1]
        i_b = img_work[..., 2]

        diag_sq = box(img_work * img_work)
        cross_prod = box(np.stack((i_r * i_g, i_r * i_b, i_g * i_b), axis=-1))

        var_rr = diag_sq[..., 0] - mean_r * mean_r + eps32
        var_gg = diag_sq[..., 1] - mean_g * mean_g + eps32
        var_bb = diag_sq[..., 2] - mean_b * mean_b + eps32
        var_rg = cross_prod[..., 0] - mean_r * mean_g
        var_rb = cross_prod[..., 1] - mean_r * mean_b
        var_gb = cross_prod[..., 2] - mean_g * mean_b

        # Analytical symmetric 3x3 inverse via cofactors (vectorized over all pixels)
        cof_rr = var_gg * var_bb - var_gb * var_gb
        cof_rg = var_rb * var_gb - var_rg * var_bb
        cof_rb = var_rg * var_gb - var_rb * var_gg
        cof_gg = var_rr * var_bb - var_rb * var_rb
        cof_gb = var_rg * var_rb - var_rr * var_gb
        cof_bb = var_rr * var_gg - var_rg * var_rg

        det = var_rr * cof_rr + var_rg * cof_rg + var_rb * cof_rb
        inv_det = np.float32(1.0) / np.maximum(det, np.float32(1e-24))

        # Linear coefficients a = (Sigma_k + eps * I)^-1 * cov(I, p)
        a_r = (cof_rr * cov_ip_r + cof_rg * cov_ip_g + cof_rb * cov_ip_b) * inv_det
        a_g = (cof_rg * cov_ip_r + cof_gg * cov_ip_g + cof_gb * cov_ip_b) * inv_det
        a_b = (cof_rb * cov_ip_r + cof_gb * cov_ip_g + cof_bb * cov_ip_b) * inv_det
        b_term = mean_p - (a_r * mean_r + a_g * mean_g + a_b * mean_b)

        # Average linear coefficients in a single 4-channel boxFilter pass
        ab = np.stack((a_r, a_g, a_b, b_term), axis=-1)
        mean_ab = box(ab)

        if s > 1:
            mean_ab = cv2.resize(mean_ab, (w, h), interpolation=cv2.INTER_LINEAR)

        q = (
            mean_ab[..., 0] * img[..., 0]
            + mean_ab[..., 1] * img[..., 1]
            + mean_ab[..., 2] * img[..., 2]
            + mean_ab[..., 3]
        )
        np.clip(q, np.float32(0.0), np.float32(1.0), out=q)
        return np.ascontiguousarray(q, dtype=np.float32)


def detect_depth_discontinuities(
    depth_map: FloatMap,
    threshold: float = 0.08,
    band_width: int = 5,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Detect depth discontinuity edges and a dilated boundary band around them.

    Uses Sobel gradient magnitude normalized so a step of height Delta yields gradient
    magnitude ~Delta, followed by elliptical morphological dilation.

    Args:
        depth_map: Normalized disparity map of shape (H, W), float32 in [0, 1].
        threshold: Minimum gradient magnitude to mark a depth discontinuity (>= 0).
        band_width: Dilation radius in pixels around discontinuity edges (>= 0).

    Returns:
        Tuple of boolean masks `(edge_mask, boundary_band_mask)`, each of shape (H, W).
    """
    if threshold < 0.0:
        raise ValueError(f"threshold must be >= 0, got {threshold}")
    if band_width < 0:
        raise ValueError(f"band_width must be >= 0, got {band_width}")

    d = validate_depth_map(depth_map)

    # Scale by 1/4 so a unit step edge in a 3x3 Sobel neighborhood has magnitude ~1.0.
    gx = cv2.Sobel(d, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3, scale=0.25, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(d, ddepth=cv2.CV_32F, dx=0, dy=1, ksize=3, scale=0.25, borderType=cv2.BORDER_REFLECT_101)
    grad_mag = np.hypot(gx, gy)

    edge_mask: NDArray[np.bool_] = np.ascontiguousarray(grad_mag >= threshold, dtype=np.bool_)

    if band_width == 0:
        return edge_mask, edge_mask.copy()

    k = 2 * int(band_width) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(edge_mask.astype(np.uint8), kernel, iterations=1)
    boundary_band_mask: NDArray[np.bool_] = np.ascontiguousarray(dilated > 0, dtype=np.bool_)
    return edge_mask, boundary_band_mask
