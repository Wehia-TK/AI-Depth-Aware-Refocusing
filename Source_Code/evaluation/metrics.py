"""Quantitative evaluation metrics for post-capture refocusing (Topic 07, TKT-07).

Implements metrics directly aligned with the Topic 07 evaluation rubric
("Boundary artifacts, focus quality, and comparison with uniform blur"):

- ``compute_boundary_bleeding_index``: Quantifies unintended color transfer across
  sharp foreground/background depth discontinuities (lower = cleaner boundaries).
- ``compute_halo_gradient_error``: Measures spurious gradient halo / edge-ringing
  magnitude along in-focus silhouettes (lower = fewer halo artifacts).
- ``compute_focus_quality``: Computes ``(in_focus_sharpness_ratio, in_focus_psnr_db,
  in_focus_ssim)`` inside the in-focus mask ``|coc_map| <= 0.5``.
- ``compute_blur_depth_correlation``: Spearman rank correlation between local
  high-frequency attenuation and mean ``|coc_map|`` across image patches
  (higher = stronger depth-dependent blur fidelity).
- ``compute_full_reference_quality``: Full-image PSNR (dB) and SSIM against
  ground-truth DoF renders for synthetic scenes.
- ``evaluate_refocus``: Standardized single-call aggregator returning ``MetricReport``.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity

from refocus.io_utils import validate_depth_map, validate_rgb_image
from refocus.optics.refinement import detect_depth_discontinuities
from refocus.types import FloatImage, FloatMap, MetricReport

_EPS = 1e-8
_MAX_PSNR_DB = 100.0


def _validate_coc_map(coc_map: np.ndarray, expected_hw: tuple[int, int]) -> FloatMap:
    """Validate and coerce a signed CoC map to contiguous float32 matching image shape."""
    arr = np.asarray(coc_map, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D coc_map of shape (H, W), got {arr.shape}")
    if arr.shape != expected_hw:
        raise ValueError(f"CoC map shape {arr.shape} does not match image shape {expected_hw}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("coc_map contains non-finite values (NaN or Inf)")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _rgb_to_luma(image_rgb: FloatImage) -> FloatMap:
    """Convert float32 RGB image in [0, 1] to Rec. 601 luminance."""
    return np.ascontiguousarray(
        0.299 * image_rgb[..., 0] + 0.587 * image_rgb[..., 1] + 0.114 * image_rgb[..., 2],
        dtype=np.float32,
    )


def _tenengrad_energy(luma: FloatMap) -> FloatMap:
    """Compute per-pixel Tenengrad gradient energy (gx^2 + gy^2)."""
    gx = cv2.Sobel(luma, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(luma, ddepth=cv2.CV_32F, dx=0, dy=1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    return np.ascontiguousarray(gx * gx + gy * gy, dtype=np.float32)


def _rgb_sobel_gradients(image_rgb: FloatImage) -> tuple[FloatImage, FloatImage]:
    """Compute per-channel normalized Sobel (gx, gy) gradients of an RGB image."""
    gx = cv2.Sobel(
        image_rgb,
        ddepth=cv2.CV_32F,
        dx=1,
        dy=0,
        ksize=3,
        scale=0.25,
        borderType=cv2.BORDER_REFLECT_101,
    )
    gy = cv2.Sobel(
        image_rgb,
        ddepth=cv2.CV_32F,
        dx=0,
        dy=1,
        ksize=3,
        scale=0.25,
        borderType=cv2.BORDER_REFLECT_101,
    )
    return gx, gy


def _safe_ssim_win_size(h: int, w: int, preferred: int = 7) -> int:
    """Choose a valid odd SSIM window size <= min(h, w)."""
    m = min(h, w)
    if m < 3:
        return 1
    win = min(preferred, m)
    if win % 2 == 0:
        win -= 1
    return max(3, win)


def _side_isolated_blur(
    original_rgb: FloatImage,
    side_mask: np.ndarray,
    sigma: float,
) -> tuple[FloatImage, np.ndarray]:
    """Compute normalized Gaussian blur restricted strictly to ``side_mask`` pixels.

    This represents the ideal color distribution on one side of a depth discontinuity
    when no color leaks across the boundary from the opposite depth plane.
    """
    mask_f = side_mask.astype(np.float32)
    sigma_clamped = float(np.clip(sigma, 0.75, 12.0))
    premult = original_rgb * mask_f[..., None]
    blur_rgb = cv2.GaussianBlur(
        premult,
        ksize=(0, 0),
        sigmaX=sigma_clamped,
        sigmaY=sigma_clamped,
        borderType=cv2.BORDER_REFLECT_101,
    )
    blur_w = cv2.GaussianBlur(
        mask_f,
        ksize=(0, 0),
        sigmaX=sigma_clamped,
        sigmaY=sigma_clamped,
        borderType=cv2.BORDER_REFLECT_101,
    )
    valid = blur_w > 1e-4
    safe_w = np.where(valid, blur_w, 1.0)[..., None]
    expected = np.where(valid[..., None], blur_rgb / safe_w, original_rgb).astype(np.float32)
    return np.ascontiguousarray(np.clip(expected, 0.0, 1.0), dtype=np.float32), valid


def compute_boundary_bleeding_index(
    original_rgb: FloatImage,
    refocused_rgb: FloatImage,
    depth_map: FloatMap,
    coc_map: FloatMap,
    edge_threshold: float = 0.08,
    band_width: int = 5,
    gt_dof_rgb: FloatImage | None = None,
) -> float:
    """Quantify unintended color bleeding across sharp depth discontinuities.

    Uses ``detect_depth_discontinuities(depth_map)`` to isolate the transition band
    around depth edges and measures:
    1. **Blurred-background side** (``coc < -0.5`` inside the boundary band): L1 color
       deviation from the side-isolated expected background blur (penalizes foreground
       color leaking into the blurred background, e.g., naive depth blur).
    2. **Sharp-foreground / unoccluded in-focus side** (``|coc| <= 0.5`` inside the
       boundary band, excluding pixels occluded by a closer blurred foreground): L1 color
       deviation from ``original_rgb`` (penalizes background blur leaking onto sharp
       foreground silhouettes, e.g., uniform blur).
    3. When ``gt_dof_rgb`` is provided, incorporates direct boundary-band MAE against
       the ground-truth DoF render.

    Lower values indicate cleaner, halo-free boundaries (ideal = ``0.0``).
    """
    orig = validate_rgb_image(original_rgb)
    ref = validate_rgb_image(refocused_rgb)
    if orig.shape != ref.shape:
        raise ValueError(f"Image shape mismatch: {orig.shape} vs {ref.shape}")

    h, w = orig.shape[:2]
    depth = validate_depth_map(depth_map, expected_hw=(h, w))
    coc = _validate_coc_map(coc_map, expected_hw=(h, w))

    _, band_mask = detect_depth_discontinuities(
        depth,
        threshold=edge_threshold,
        band_width=band_width,
    )
    if not np.any(band_mask):
        return 0.0

    # Component 1: Blurred background adjacent to closer objects (coc < -0.5)
    bg_blur_mask = coc < -0.5
    bg_band = band_mask & bg_blur_mask

    # Component 2: In-focus pixels adjacent to out-of-focus regions (|coc| <= 0.5)
    # Exclude sharp background pixels directly adjacent to blurred foreground (coc > 0.5),
    # because physically accurate foreground bokeh should partially scatter over them.
    sharp_mask = np.abs(coc) <= 0.5
    fg_blur_mask = coc > 0.5
    if np.any(fg_blur_mask):
        k = 2 * max(1, int(band_width)) + 1
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        near_blurred_fg = cv2.dilate(fg_blur_mask.astype(np.uint8), dil_kernel) > 0
        sharp_band = band_mask & sharp_mask & (~near_blurred_fg)
    else:
        sharp_band = band_mask & sharp_mask

    weighted_err_sum = 0.0
    total_pixels = 0

    if np.any(bg_band):
        med_coc = float(np.median(np.abs(coc[bg_band])))
        sigma = max(1.0, 0.5 * med_coc)
        expected_bg, valid_bg = _side_isolated_blur(orig, bg_blur_mask, sigma=sigma)
        eval_bg = bg_band & valid_bg
        if np.any(eval_bg):
            bg_err = float(np.mean(np.abs(ref[eval_bg] - expected_bg[eval_bg])))
            n_bg = int(np.count_nonzero(eval_bg))
            weighted_err_sum += bg_err * n_bg
            total_pixels += n_bg

    if np.any(sharp_band):
        sharp_err = float(np.mean(np.abs(ref[sharp_band] - orig[sharp_band])))
        n_sharp = int(np.count_nonzero(sharp_band))
        weighted_err_sum += sharp_err * n_sharp
        total_pixels += n_sharp

    # Fallback when boundary exists purely between blurred FG and sharp BG
    if total_pixels == 0 and np.any(band_mask & fg_blur_mask):
        fg_band = band_mask & fg_blur_mask
        med_fg = float(np.median(np.abs(coc[fg_band])))
        expected_fg, valid_fg = _side_isolated_blur(orig, fg_blur_mask, sigma=max(1.0, 0.5 * med_fg))
        eval_fg = fg_band & valid_fg
        if np.any(eval_fg):
            fg_err = float(np.mean(np.abs(ref[eval_fg] - expected_fg[eval_fg])))
            n_fg = int(np.count_nonzero(eval_fg))
            weighted_err_sum += fg_err * n_fg
            total_pixels += n_fg

    nr_bleeding = weighted_err_sum / float(total_pixels) if total_pixels > 0 else 0.0

    if gt_dof_rgb is not None:
        gt = validate_rgb_image(gt_dof_rgb)
        if gt.shape != orig.shape:
            raise ValueError(f"gt_dof_rgb shape {gt.shape} does not match image shape {orig.shape}")
        gt_band_mae = float(np.mean(np.abs(ref[band_mask] - gt[band_mask])))
        score = 0.5 * nr_bleeding + 0.5 * gt_band_mae
    else:
        score = nr_bleeding

    return float(score) if np.isfinite(score) else 0.0


def compute_halo_gradient_error(
    original_rgb: FloatImage,
    refocused_rgb: FloatImage,
    depth_map: FloatMap,
    coc_map: FloatMap,
    edge_threshold: float = 0.08,
    band_width: int = 5,
) -> float:
    """Measure spurious gradient halo / edge-ringing along in-focus object silhouettes.

    Computes ``|nabla I_refocus - nabla I_orig|`` along the sharp side of detected depth
    discontinuities (and combines with spurious gradient mismatch on the adjacent blurred
    background band when present). Lower values indicate cleaner silhouettes without
    halo ringing (ideal = ``0.0``).
    """
    orig = validate_rgb_image(original_rgb)
    ref = validate_rgb_image(refocused_rgb)
    if orig.shape != ref.shape:
        raise ValueError(f"Image shape mismatch: {orig.shape} vs {ref.shape}")

    h, w = orig.shape[:2]
    depth = validate_depth_map(depth_map, expected_hw=(h, w))
    coc = _validate_coc_map(coc_map, expected_hw=(h, w))

    edge_mask, band_mask = detect_depth_discontinuities(
        depth,
        threshold=edge_threshold,
        band_width=band_width,
    )
    if not np.any(edge_mask):
        return 0.0

    gx_orig, gy_orig = _rgb_sobel_gradients(orig)
    gx_ref, gy_ref = _rgb_sobel_gradients(ref)

    grad_diff = np.sqrt((gx_ref - gx_orig) ** 2 + (gy_ref - gy_orig) ** 2)
    grad_diff_mean_ch = np.mean(grad_diff, axis=-1)

    sharp_mask = np.abs(coc) <= 0.5
    fg_blur_mask = coc > 0.5
    if np.any(fg_blur_mask):
        k = 2 * max(1, int(band_width)) + 1
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        near_blurred_fg = cv2.dilate(fg_blur_mask.astype(np.uint8), dil_kernel) > 0
        unoccluded_sharp = sharp_mask & (~near_blurred_fg)
    else:
        unoccluded_sharp = sharp_mask

    sharp_edge = edge_mask & unoccluded_sharp
    sharp_band = band_mask & unoccluded_sharp

    if np.any(sharp_edge):
        err = float(np.mean(grad_diff_mean_ch[sharp_edge]))
    elif np.any(sharp_band):
        err = float(np.mean(grad_diff_mean_ch[sharp_band]))
    else:
        err = float(np.mean(grad_diff_mean_ch[edge_mask]))

    return float(err) if np.isfinite(err) else 0.0


def compute_focus_quality(
    original_rgb: FloatImage,
    refocused_rgb: FloatImage,
    coc_map: FloatMap,
    infocus_threshold: float = 0.5,
) -> tuple[float, float, float]:
    """Evaluate sharpness and fidelity inside the in-focus region (``|coc_map| <= 0.5``).

    Returns:
        Tuple ``(in_focus_sharpness_ratio, in_focus_psnr_db, in_focus_ssim)``:
        - ``in_focus_sharpness_ratio``: ``Tenengrad(refocused) / max(Tenengrad(original), eps)``
          (ideal = ``1.0``).
        - ``in_focus_psnr_db``: Peak Signal-to-Noise Ratio in dB (capped at ``100.0``).
        - ``in_focus_ssim``: Mean local Structural Similarity inside the in-focus mask.
    """
    orig = validate_rgb_image(original_rgb)
    ref = validate_rgb_image(refocused_rgb)
    if orig.shape != ref.shape:
        raise ValueError(f"Image shape mismatch: {orig.shape} vs {ref.shape}")

    h, w = orig.shape[:2]
    coc = _validate_coc_map(coc_map, expected_hw=(h, w))

    mask = np.abs(coc) <= float(infocus_threshold)
    if not np.any(mask):
        return (0.0, 0.0, 0.0)

    # 1. Tenengrad sharpness ratio
    ten_orig = _tenengrad_energy(_rgb_to_luma(orig))
    ten_ref = _tenengrad_energy(_rgb_to_luma(ref))
    mean_ten_orig = float(np.mean(ten_orig[mask]))
    mean_ten_ref = float(np.mean(ten_ref[mask]))
    if mean_ten_orig <= _EPS:
        sharpness_ratio = 1.0 if mean_ten_ref <= _EPS else 0.0
    else:
        sharpness_ratio = mean_ten_ref / max(mean_ten_orig, _EPS)

    # 2. In-focus PSNR (dB)
    mse = float(np.mean((orig[mask] - ref[mask]) ** 2))
    if mse <= 1e-12:
        psnr_db = _MAX_PSNR_DB
    else:
        psnr_db = float(min(_MAX_PSNR_DB, 10.0 * np.log10(1.0 / mse)))

    # 3. In-focus SSIM
    win_size = _safe_ssim_win_size(h, w, preferred=7)
    if win_size < 3:
        ssim_val = 1.0 if mse <= 1e-12 else float(max(0.0, 1.0 - mse))
    else:
        _, ssim_map = structural_similarity(
            orig,
            ref,
            channel_axis=-1,
            data_range=1.0,
            win_size=win_size,
            full=True,
        )
        ssim_val = float(np.mean(ssim_map[mask]))
        ssim_val = float(np.clip(ssim_val, -1.0, 1.0))

    return (
        float(sharpness_ratio) if np.isfinite(sharpness_ratio) else 0.0,
        float(psnr_db) if np.isfinite(psnr_db) else 0.0,
        float(ssim_val) if np.isfinite(ssim_val) else 0.0,
    )


def compute_blur_depth_correlation(
    original_rgb: FloatImage,
    refocused_rgb: FloatImage,
    coc_map: FloatMap,
    grid_size: int = 16,
) -> float:
    """Compute Spearman rank correlation between local blur attenuation and ``|coc_map|``.

    Divides the image into non-overlapping patches of size ``grid_size x grid_size``,
    computes high-frequency attenuation ``1 - Tenengrad(refocused) / Tenengrad(original)``
    against mean ``|coc_map|`` per textured patch, and returns Spearman's rho.
    Higher values indicate stronger depth-dependent blur fidelity (ideal -> ``+1.0``).
    """
    if grid_size < 2:
        raise ValueError(f"grid_size must be >= 2, got {grid_size}")

    orig = validate_rgb_image(original_rgb)
    ref = validate_rgb_image(refocused_rgb)
    if orig.shape != ref.shape:
        raise ValueError(f"Image shape mismatch: {orig.shape} vs {ref.shape}")

    h, w = orig.shape[:2]
    coc = _validate_coc_map(coc_map, expected_hw=(h, w))
    abs_coc = np.abs(coc)

    ten_orig = _tenengrad_energy(_rgb_to_luma(orig))
    ten_ref = _tenengrad_energy(_rgb_to_luma(ref))

    step = min(int(grid_size), max(2, min(h, w) // 2))
    cocs: list[float] = []
    attens: list[float] = []

    for y0 in range(0, h - step + 1, step):
        y1 = y0 + step
        for x0 in range(0, w - step + 1, step):
            x1 = x0 + step
            t_o = float(np.mean(ten_orig[y0:y1, x0:x1]))
            if t_o < 1e-6:
                continue
            t_r = float(np.mean(ten_ref[y0:y1, x0:x1]))
            atten = float(np.clip(1.0 - (t_r / t_o), -1.0, 1.0))
            c_mean = float(np.mean(abs_coc[y0:y1, x0:x1]))
            cocs.append(c_mean)
            attens.append(atten)

    if len(cocs) < 3:
        return 0.0

    coc_arr = np.asarray(cocs, dtype=np.float64)
    att_arr = np.asarray(attens, dtype=np.float64)
    if float(np.std(coc_arr)) < 1e-7 or float(np.std(att_arr)) < 1e-7:
        return 0.0

    rho, _ = spearmanr(coc_arr, att_arr)
    return float(rho) if np.isfinite(rho) else 0.0


def compute_full_reference_quality(
    refocused_rgb: FloatImage,
    gt_dof_rgb: FloatImage,
) -> tuple[float, float]:
    """Compute full-image PSNR (dB) and SSIM against a ground-truth DoF image."""
    ref = validate_rgb_image(refocused_rgb)
    gt = validate_rgb_image(gt_dof_rgb)
    if ref.shape != gt.shape:
        raise ValueError(f"Image shape mismatch: {ref.shape} vs {gt.shape}")

    mse = float(np.mean((ref - gt) ** 2))
    if mse <= 1e-12:
        psnr_db = _MAX_PSNR_DB
    else:
        psnr_db = float(min(_MAX_PSNR_DB, 10.0 * np.log10(1.0 / mse)))

    h, w = ref.shape[:2]
    win_size = _safe_ssim_win_size(h, w, preferred=7)
    if win_size < 3:
        ssim_val = 1.0 if mse <= 1e-12 else float(max(0.0, 1.0 - mse))
    else:
        ssim_val = float(
            structural_similarity(
                gt,
                ref,
                channel_axis=-1,
                data_range=1.0,
                win_size=win_size,
            )
        )
        ssim_val = float(np.clip(ssim_val, -1.0, 1.0))

    return (
        float(psnr_db) if np.isfinite(psnr_db) else 0.0,
        float(ssim_val) if np.isfinite(ssim_val) else 0.0,
    )


def evaluate_refocus(
    original_rgb: FloatImage,
    refocused_rgb: FloatImage,
    depth_map: FloatMap,
    coc_map: FloatMap,
    *,
    scene_id: str = "unknown",
    method: str = "unknown",
    focus_setting: str = "custom",
    use_guided_refinement: bool = True,
    gt_dof_rgb: FloatImage | None = None,
    render_ms: float = 0.0,
    depth_ms: float = 0.0,
    edge_threshold: float = 0.08,
    band_width: int = 5,
    grid_size: int = 16,
) -> MetricReport:
    """Compute all Topic 07 quantitative metrics in one standardized call."""
    bleeding = compute_boundary_bleeding_index(
        original_rgb,
        refocused_rgb,
        depth_map,
        coc_map,
        edge_threshold=edge_threshold,
        band_width=band_width,
        gt_dof_rgb=gt_dof_rgb,
    )
    halo_err = compute_halo_gradient_error(
        original_rgb,
        refocused_rgb,
        depth_map,
        coc_map,
        edge_threshold=edge_threshold,
        band_width=band_width,
    )
    sharp_ratio, focus_psnr, focus_ssim = compute_focus_quality(
        original_rgb,
        refocused_rgb,
        coc_map,
    )
    blur_corr = compute_blur_depth_correlation(
        original_rgb,
        refocused_rgb,
        coc_map,
        grid_size=grid_size,
    )

    full_psnr: float | None = None
    full_ssim: float | None = None
    extra: dict[str, float] = {}

    if gt_dof_rgb is not None:
        full_psnr, full_ssim = compute_full_reference_quality(refocused_rgb, gt_dof_rgb)
        orig = validate_rgb_image(original_rgb)
        depth = validate_depth_map(depth_map, expected_hw=orig.shape[:2])
        _, band_mask = detect_depth_discontinuities(
            depth,
            threshold=edge_threshold,
            band_width=band_width,
        )
        if np.any(band_mask):
            ref = validate_rgb_image(refocused_rgb)
            gt = validate_rgb_image(gt_dof_rgb)
            extra["gt_boundary_mae"] = float(np.mean(np.abs(ref[band_mask] - gt[band_mask])))

    return MetricReport(
        scene_id=str(scene_id),
        method=str(method),
        focus_setting=str(focus_setting),
        use_guided_refinement=bool(use_guided_refinement),
        boundary_bleeding_index=float(bleeding),
        halo_gradient_error=float(halo_err),
        in_focus_sharpness_ratio=float(sharp_ratio),
        in_focus_psnr_db=float(focus_psnr),
        in_focus_ssim=float(focus_ssim),
        blur_depth_correlation=float(blur_corr),
        full_ref_psnr_db=full_psnr,
        full_ref_ssim=full_ssim,
        render_ms=float(render_ms),
        depth_ms=float(depth_ms),
        extra=extra,
    )


__all__ = [
    "compute_boundary_bleeding_index",
    "compute_halo_gradient_error",
    "compute_focus_quality",
    "compute_blur_depth_correlation",
    "compute_full_reference_quality",
    "evaluate_refocus",
]
