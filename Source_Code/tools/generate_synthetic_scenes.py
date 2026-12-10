"""Deterministic synthetic multi-plane ground-truth scene generator (TKT-05).

Generates 3 rich synthetic scenes under ``Assets/synthetic/`` with:
- ``image.png``: sharp all-in-focus RGB input
- ``gt_depth.npy``: exact float32 normalized inverse depth map in [0, 1] (1=near)
- ``gt_depth_vis.png``: Inferno colormap visualization of ground-truth depth
- ``gt_dof_near.png``: analytically blurred & back-to-front composited near-focus GT
- ``gt_dof_far.png``: analytically blurred & back-to-front composited far-focus GT
- ``metadata.json``: optical parameters, focus presets, and scene description

Usage:
    py -3.12 Source_Code/tools/generate_synthetic_scenes.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Ensure Source_Code is importable when executed directly as a script
_THIS_FILE = Path(__file__).resolve()
_SOURCE_DIR = _THIS_FILE.parent.parent
if str(_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(_SOURCE_DIR))

from refocus.config import ASSETS_DIR, REPO_ROOT
from refocus.io_utils import (
    depth_to_colormap,
    save_image_rgb,
    validate_depth_map,
    validate_rgb_image,
)

DEFAULT_WIDTH: int = 640
DEFAULT_HEIGHT: int = 480
DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class SceneLayer:
    """Single unoccluded depth plane prior to flattening."""

    rgb: np.ndarray  # (H, W, 3) float32 in [0, 1]
    alpha: np.ndarray  # (H, W) float32 in [0, 1]
    depth: float  # scalar normalized disparity in [0, 1], 1=near


@dataclass(frozen=True)
class SyntheticSceneSpec:
    """Complete generated synthetic scene package."""

    scene_id: str
    description: str
    image_rgb: np.ndarray
    gt_depth: np.ndarray
    gt_dof_near: np.ndarray
    gt_dof_far: np.ndarray
    metadata: dict[str, Any]


def compute_coc_radius(
    depth: float | np.ndarray,
    focus_depth: float,
    max_blur_radius: float,
    aperture: float = 1.0,
    focal_range: float = 0.05,
) -> float | np.ndarray:
    """Compute unsigned thin-lens Circle of Confusion radius (px) from disparity."""
    diff = np.abs(np.asarray(depth, dtype=np.float32) - float(focus_depth))
    effective = np.maximum(diff - float(focal_range), 0.0)
    radius = np.clip(effective * float(aperture) * float(max_blur_radius), 0.0, float(max_blur_radius))
    if np.ndim(depth) == 0:
        return float(radius)
    return radius.astype(np.float32)


def make_disk_kernel(radius: float) -> np.ndarray:
    """Create a normalized anti-aliased circular disk PSF kernel for radius (px)."""
    r = float(radius)
    if r < 0.5:
        return np.array([[1.0]], dtype=np.float32)
    k = int(np.ceil(r))
    yy, xx = np.mgrid[-k : k + 1, -k : k + 1].astype(np.float32)
    dist = np.sqrt(xx * xx + yy * yy)
    # Smooth 1px anti-aliased edge transition around radius r
    kernel = np.clip(r + 0.5 - dist, 0.0, 1.0).astype(np.float32)
    total = float(kernel.sum())
    if total <= 1e-8:
        return np.array([[1.0]], dtype=np.float32)
    return kernel / total


def _filter_with_disk(arr: np.ndarray, radius: float, border_mode: int = cv2.BORDER_REPLICATE) -> np.ndarray:
    """Convolve a 2D or 3D float32 array with a circular disk kernel."""
    if radius < 0.5:
        return arr.astype(np.float32, copy=True)
    kernel = make_disk_kernel(radius)
    if arr.ndim == 2:
        return cv2.filter2D(arr.astype(np.float32), cv2.CV_32F, kernel, borderType=border_mode)
    out = np.empty_like(arr, dtype=np.float32)
    for c in range(arr.shape[2]):
        out[..., c] = cv2.filter2D(arr[..., c].astype(np.float32), cv2.CV_32F, kernel, borderType=border_mode)
    return out


def flatten_layers(layers_back_to_front: list[SceneLayer]) -> tuple[np.ndarray, np.ndarray]:
    """Composite crisp unoccluded layers back-to-front into (image_rgb, gt_depth)."""
    h, w = layers_back_to_front[0].alpha.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    depth = np.zeros((h, w), dtype=np.float32)
    for layer in layers_back_to_front:
        a = np.clip(layer.alpha, 0.0, 1.0)[..., None]
        rgb = layer.rgb * a + rgb * (1.0 - a)
        # Hard depth ownership where layer is visible (>= 0.5 alpha)
        mask = layer.alpha >= 0.5
        depth[mask] = np.float32(layer.depth)
    return validate_rgb_image(rgb), validate_depth_map(depth)


def render_gt_dof_layered(
    layers_back_to_front: list[SceneLayer],
    *,
    focus_depth: float,
    max_blur_radius: float,
    aperture: float = 1.0,
    focal_range: float = 0.05,
) -> np.ndarray:
    """Analytically blur each unoccluded layer by its exact CoC and composite back-to-front.

    Because each layer's unoccluded RGB and alpha matte are known before flattening,
    this produces true physical occlusion ground truth:
    - Blurred backgrounds never bleed into sharp foregrounds.
    - Blurred foregrounds softly spread semi-transparently over sharp backgrounds.
    """
    h, w = layers_back_to_front[0].alpha.shape
    accum = np.zeros((h, w, 3), dtype=np.float32)

    for idx, layer in enumerate(layers_back_to_front):
        radius = float(
            compute_coc_radius(
                layer.depth,
                focus_depth=focus_depth,
                max_blur_radius=max_blur_radius,
                aperture=aperture,
                focal_range=focal_range,
            )
        )
        if idx == 0:
            # Opaque background layer
            accum = _filter_with_disk(layer.rgb, radius, border_mode=cv2.BORDER_REPLICATE)
        else:
            alpha = np.clip(layer.alpha, 0.0, 1.0).astype(np.float32)
            premult = layer.rgb * alpha[..., None]
            blur_premult = _filter_with_disk(premult, radius, border_mode=cv2.BORDER_REPLICATE)
            blur_alpha = np.clip(
                _filter_with_disk(alpha, radius, border_mode=cv2.BORDER_REPLICATE),
                0.0,
                1.0,
            )
            accum = blur_premult + (1.0 - blur_alpha[..., None]) * accum

    return validate_rgb_image(accum)


def _rounded_rect_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int, corner_r: int = 16) -> np.ndarray:
    """Create a crisp binary mask for a rounded rectangle."""
    mask = np.zeros((h, w), dtype=np.float32)
    r = max(1, min(corner_r, (x1 - x0) // 2, (y1 - y0) // 2))
    mask[y0 + r : y1 - r, x0:x1] = 1.0
    mask[y0:y1, x0 + r : x1 - r] = 1.0
    yy, xx = np.mgrid[0:h, 0:w]
    corners = [
        (x0 + r, y0 + r),
        (x1 - r - 1, y0 + r),
        (x0 + r, y1 - r - 1),
        (x1 - r - 1, y1 - r - 1),
    ]
    for cx, cy in corners:
        inside = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        mask[inside] = 1.0
    return mask


def build_scene_layered_cards(
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    seed: int = DEFAULT_SEED,
) -> SyntheticSceneSpec:
    """Scene 1: 3 crisp textured depth planes with strong color & frequency contrast."""
    _ = np.random.default_rng(seed)  # reserved for deterministic extensions
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # --- Far plane (d = 0.12): Deep teal-navy architectural checkerboard + vertical stripes ---
    d_far = 0.12
    far_rgb = np.zeros((height, width, 3), dtype=np.float32)
    checker = (((xx // 24).astype(np.int32) + (yy // 24).astype(np.int32)) % 2).astype(np.float32)
    vstripe = (((xx // 6).astype(np.int32) % 2) == 0).astype(np.float32)
    # Upper half checkerboard, lower half high-frequency vertical stripes
    split_y = height // 2
    far_rgb[:split_y, :, 0] = 0.08 + 0.10 * checker[:split_y]
    far_rgb[:split_y, :, 1] = 0.24 + 0.34 * checker[:split_y]
    far_rgb[:split_y, :, 2] = 0.44 + 0.36 * checker[:split_y]

    far_rgb[split_y:, :, 0] = 0.06 + 0.14 * vstripe[split_y:]
    far_rgb[split_y:, :, 1] = 0.18 + 0.32 * vstripe[split_y:]
    far_rgb[split_y:, :, 2] = 0.36 + 0.38 * vstripe[split_y:]
    # Crisp white horizon divider line
    far_rgb[split_y - 2 : split_y + 2, :] = np.array([0.85, 0.92, 0.98], dtype=np.float32)
    far_alpha = np.ones((height, width), dtype=np.float32)

    # --- Mid plane (d = 0.52): Warm amber/ochre textured card (left-center) ---
    d_mid = 0.52
    mx0, my0, mx1, my1 = int(0.11 * width), int(0.16 * height), int(0.56 * width), int(0.84 * height)
    mid_alpha = _rounded_rect_mask(height, width, mx0, my0, mx1, my1, corner_r=18)
    mid_rgb = np.zeros((height, width, 3), dtype=np.float32)
    diag = (((xx + yy) // 10).astype(np.int32) % 2).astype(np.float32)
    mid_rgb[..., 0] = 0.78 + 0.18 * diag
    mid_rgb[..., 1] = 0.52 + 0.24 * diag
    mid_rgb[..., 2] = 0.10 + 0.12 * diag
    # Concentric rings emblem in the center of the mid card
    mcx, mcy = (mx0 + mx1) * 0.5, (my0 + my1) * 0.5
    mdist = np.sqrt((xx - mcx) ** 2 + (yy - mcy) ** 2)
    ring = ((mdist < 72.0) & (((mdist // 12).astype(np.int32) % 2) == 0))
    mid_rgb[ring] = np.array([0.16, 0.20, 0.28], dtype=np.float32)
    # Dark border around mid card
    mid_inner = _rounded_rect_mask(height, width, mx0 + 6, my0 + 6, mx1 - 6, my1 - 6, corner_r=14)
    mid_border = (mid_alpha > 0.5) & (mid_inner < 0.5)
    mid_rgb[mid_border] = np.array([0.14, 0.10, 0.06], dtype=np.float32)

    # --- Near plane (d = 0.92): Vibrant crimson & ivory geometric card (right-center, overlaps mid & far) ---
    d_near = 0.92
    nx0, ny0, nx1, ny1 = int(0.42 * width), int(0.24 * height), int(0.88 * width), int(0.80 * height)
    near_alpha = _rounded_rect_mask(height, width, nx0, ny0, nx1, ny1, corner_r=18)
    near_rgb = np.zeros((height, width, 3), dtype=np.float32)
    hbars = (((yy // 8).astype(np.int32) % 2) == 0).astype(np.float32)
    near_rgb[..., 0] = 0.76 + 0.18 * hbars
    near_rgb[..., 1] = 0.12 + 0.12 * hbars
    near_rgb[..., 2] = 0.18 + 0.14 * hbars
    # High-contrast fine checkerboard patch on upper portion of near card
    patch_mask = (xx >= nx0 + 22) & (xx <= nx1 - 22) & (yy >= ny0 + 22) & (yy <= ny0 + 110)
    fine_chk = ((((xx // 8).astype(np.int32) + (yy // 8).astype(np.int32)) % 2) == 0)
    near_rgb[patch_mask & fine_chk] = np.array([0.96, 0.95, 0.92], dtype=np.float32)
    near_rgb[patch_mask & (~fine_chk)] = np.array([0.12, 0.08, 0.12], dtype=np.float32)
    # White geometric bullseye on lower portion of near card
    ncx, ncy = (nx0 + nx1) * 0.5, ny0 + 185.0
    ndist = np.sqrt((xx - ncx) ** 2 + (yy - ncy) ** 2)
    near_rgb[ndist <= 48.0] = np.array([0.97, 0.97, 0.97], dtype=np.float32)
    near_rgb[ndist <= 30.0] = np.array([0.82, 0.12, 0.20], dtype=np.float32)
    near_rgb[ndist <= 14.0] = np.array([0.98, 0.94, 0.25], dtype=np.float32)
    # Crisp white inner trim
    near_inner = _rounded_rect_mask(height, width, nx0 + 5, ny0 + 5, nx1 - 5, ny1 - 5, corner_r=14)
    near_border = (near_alpha > 0.5) & (near_inner < 0.5)
    near_rgb[near_border] = np.array([0.96, 0.96, 0.96], dtype=np.float32)

    layers = [
        SceneLayer(rgb=far_rgb, alpha=far_alpha, depth=d_far),
        SceneLayer(rgb=mid_rgb, alpha=mid_alpha, depth=d_mid),
        SceneLayer(rgb=near_rgb, alpha=near_alpha, depth=d_near),
    ]

    image_rgb, gt_depth = flatten_layers(layers)
    max_blur = 20.0
    aperture = 1.0
    focal_range = 0.05

    gt_dof_near = render_gt_dof_layered(
        layers,
        focus_depth=d_near,
        max_blur_radius=max_blur,
        aperture=aperture,
        focal_range=focal_range,
    )
    gt_dof_far = render_gt_dof_layered(
        layers,
        focus_depth=d_far,
        max_blur_radius=max_blur,
        aperture=aperture,
        focal_range=focal_range,
    )

    metadata = {
        "scene_id": "syn_01_layered_cards",
        "description": (
            "Three crisp textured depth planes (near=0.92, mid=0.52, far=0.12) with "
            "high-frequency stripes, checkerboards, and strong color contrast across boundaries."
        ),
        "width": width,
        "height": height,
        "seed": seed,
        "near_focus_depth": d_near,
        "mid_focus_depth": d_mid,
        "far_focus_depth": d_far,
        "max_blur_radius": max_blur,
        "aperture": aperture,
        "focal_range": focal_range,
        "bokeh_shape": "disk",
        "depth_planes": [d_far, d_mid, d_near],
    }

    return SyntheticSceneSpec(
        scene_id="syn_01_layered_cards",
        description=metadata["description"],
        image_rgb=image_rgb,
        gt_depth=gt_depth,
        gt_dof_near=gt_dof_near,
        gt_dof_far=gt_dof_far,
        metadata=metadata,
    )


def build_scene_bokeh_lights(
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    seed: int = DEFAULT_SEED,
) -> SyntheticSceneSpec:
    """Scene 2: Dark foreground silhouette against night background with bright point lights."""
    rng = np.random.default_rng(seed + 101)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # --- Far plane (d = 0.10): Deep twilight gradient with bright point-light speculars ---
    d_far = 0.10
    t_y = yy / max(float(height - 1), 1.0)
    far_rgb = np.zeros((height, width, 3), dtype=np.float32)
    far_rgb[..., 0] = 0.02 + 0.05 * t_y
    far_rgb[..., 1] = 0.03 + 0.06 * t_y
    far_rgb[..., 2] = 0.09 + 0.10 * (1.0 - t_y)

    # Distant city skyline blocks at bottom of far plane
    skyline_y = int(0.72 * height)
    far_rgb[skyline_y:, :] *= 0.45
    bldg_specs = [
        (0.02, 0.12, 0.56),
        (0.14, 0.25, 0.62),
        (0.28, 0.40, 0.50),
        (0.45, 0.57, 0.58),
        (0.62, 0.74, 0.48),
        (0.78, 0.94, 0.55),
    ]
    for bx0, bx1, by0 in bldg_specs:
        x0, x1, y0 = int(bx0 * width), int(bx1 * width), int(by0 * height)
        far_rgb[y0:skyline_y, x0:x1] = np.array([0.04, 0.05, 0.09], dtype=np.float32)

    # Bright circular point-light specular highlights (28 deterministic lights)
    palette = np.array(
        [
            [1.00, 0.92, 0.65],  # warm gold
            [1.00, 0.72, 0.30],  # amber
            [0.65, 0.92, 1.00],  # cool cyan
            [1.00, 0.55, 0.78],  # neon rose
            [1.00, 1.00, 0.96],  # pure white
        ],
        dtype=np.float32,
    )
    light_positions = [
        (0.08, 0.18), (0.16, 0.34), (0.22, 0.14), (0.31, 0.26), (0.38, 0.44),
        (0.44, 0.18), (0.52, 0.32), (0.58, 0.16), (0.64, 0.40), (0.70, 0.22),
        (0.76, 0.36), (0.83, 0.18), (0.90, 0.28), (0.93, 0.48), (0.12, 0.64),
        (0.20, 0.58), (0.34, 0.62), (0.48, 0.66), (0.56, 0.54), (0.68, 0.60),
        (0.74, 0.52), (0.85, 0.64), (0.91, 0.74), (0.18, 0.78), (0.42, 0.76),
        (0.60, 0.74), (0.78, 0.80), (0.50, 0.44),
    ]
    for i, (lx_frac, ly_frac) in enumerate(light_positions):
        cx = lx_frac * width + float(rng.uniform(-6.0, 6.0))
        cy = ly_frac * height + float(rng.uniform(-6.0, 6.0))
        rad = float(rng.choice([3.0, 3.5, 4.5, 5.0]))
        color = palette[i % len(palette)]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        dot = np.clip(rad + 0.5 - dist, 0.0, 1.0)[..., None]
        far_rgb = np.clip(far_rgb + dot * color, 0.0, 1.0)
    far_alpha = np.ones((height, width), dtype=np.float32)

    # --- Mid plane (d = 0.48): Subtle dark bridge railing silhouette ---
    d_mid = 0.48
    mid_alpha = np.zeros((height, width), dtype=np.float32)
    rail_y0, rail_y1 = int(0.80 * height), int(0.84 * height)
    mid_alpha[rail_y0:rail_y1, :] = 1.0
    for px in range(int(0.08 * width), width, int(0.14 * width)):
        mid_alpha[rail_y1:, px : px + 10] = 1.0
    mid_rgb = np.full((height, width, 3), np.array([0.08, 0.09, 0.13], dtype=np.float32), dtype=np.float32)

    # --- Near plane (d = 0.88): Crisp foreground silhouette (lantern post + hanging frame) ---
    d_near = 0.88
    near_alpha = np.zeros((height, width), dtype=np.float32)
    # Left-center vertical sculptural post + arched arm + diamond lantern silhouette
    post_x0, post_x1 = int(0.24 * width), int(0.31 * width)
    near_alpha[int(0.12 * height) :, post_x0:post_x1] = 1.0
    # Horizontal cross-arm
    arm_y0, arm_y1 = int(0.20 * height), int(0.25 * height)
    near_alpha[arm_y0:arm_y1, post_x0 : int(0.56 * width)] = 1.0
    # Diagonal brace
    brace = (
        (xx >= post_x1)
        & (xx <= int(0.42 * width))
        & (np.abs((yy - arm_y1) + 0.85 * (xx - int(0.42 * width))) <= 8.0)
    )
    near_alpha[brace] = 1.0
    # Hanging geometric hexagonal medallion at end of cross-arm
    hcx, hcy = int(0.52 * width), int(0.44 * height)
    near_alpha[arm_y1 : hcy - 54, hcx - 3 : hcx + 3] = 1.0
    dx, dy = np.abs(xx - hcx), np.abs(yy - hcy)
    hex_outer = (dx <= 56.0) & (dy <= 64.0) & (0.5 * dy + 0.866 * dx <= 56.0)
    hex_inner = (dx <= 34.0) & (dy <= 38.0) & (0.5 * dy + 0.866 * dx <= 34.0)
    near_alpha[hex_outer & (~hex_inner)] = 1.0

    # Subtle dark charcoal-bronze texture on foreground silhouette so sharp focus is measurable
    near_rgb = np.zeros((height, width, 3), dtype=np.float32)
    grain = (((xx + 2.0 * yy) // 4).astype(np.int32) % 2).astype(np.float32)
    near_rgb[..., 0] = 0.13 + 0.05 * grain
    near_rgb[..., 1] = 0.12 + 0.04 * grain
    near_rgb[..., 2] = 0.14 + 0.04 * grain

    layers = [
        SceneLayer(rgb=far_rgb, alpha=far_alpha, depth=d_far),
        SceneLayer(rgb=mid_rgb, alpha=mid_alpha, depth=d_mid),
        SceneLayer(rgb=near_rgb, alpha=near_alpha, depth=d_near),
    ]

    image_rgb, gt_depth = flatten_layers(layers)
    max_blur = 22.0
    aperture = 1.0
    focal_range = 0.05

    gt_dof_near = render_gt_dof_layered(
        layers,
        focus_depth=d_near,
        max_blur_radius=max_blur,
        aperture=aperture,
        focal_range=focal_range,
    )
    gt_dof_far = render_gt_dof_layered(
        layers,
        focus_depth=d_far,
        max_blur_radius=max_blur,
        aperture=aperture,
        focal_range=focal_range,
    )

    metadata = {
        "scene_id": "syn_02_bokeh_lights",
        "description": (
            "Dark foreground architectural silhouette (d=0.88) over a twilight night background "
            "(d=0.10) with 28 bright circular point-light specular highlights."
        ),
        "width": width,
        "height": height,
        "seed": seed,
        "near_focus_depth": d_near,
        "mid_focus_depth": d_mid,
        "far_focus_depth": d_far,
        "max_blur_radius": max_blur,
        "aperture": aperture,
        "focal_range": focal_range,
        "bokeh_shape": "disk",
        "depth_planes": [d_far, d_mid, d_near],
    }

    return SyntheticSceneSpec(
        scene_id="syn_02_bokeh_lights",
        description=metadata["description"],
        image_rgb=image_rgb,
        gt_depth=gt_depth,
        gt_dof_near=gt_dof_near,
        gt_dof_far=gt_dof_far,
        metadata=metadata,
    )


def _render_continuous_ramp_dof(
    ramp_rgb: np.ndarray,
    ramp_depth: np.ndarray,
    *,
    focus_depth: float,
    max_blur_radius: float,
    aperture: float = 1.0,
    focal_range: float = 0.05,
    num_slices: int = 32,
) -> np.ndarray:
    """High-precision multi-slice analytical DoF for a continuous background depth ramp."""
    h, w = ramp_depth.shape
    d_min, d_max = float(ramp_depth.min()), float(ramp_depth.max())
    centers = np.linspace(d_min, d_max, num_slices, dtype=np.float32)
    step = float(centers[1] - centers[0]) if num_slices > 1 else 1.0

    accum_rgb = np.zeros((h, w, 3), dtype=np.float32)
    accum_w = np.zeros((h, w), dtype=np.float32)

    for c in centers:
        # Smooth triangular membership weight along the continuous ramp
        weight = np.clip(1.0 - np.abs(ramp_depth - c) / max(step, 1e-6), 0.0, 1.0).astype(np.float32)
        if float(weight.max()) <= 1e-6:
            continue
        radius = float(
            compute_coc_radius(
                float(c),
                focus_depth=focus_depth,
                max_blur_radius=max_blur_radius,
                aperture=aperture,
                focal_range=focal_range,
            )
        )
        blur_rgb = _filter_with_disk(ramp_rgb, radius, border_mode=cv2.BORDER_REPLICATE)
        accum_rgb += blur_rgb * weight[..., None]
        accum_w += weight

    return validate_rgb_image(accum_rgb / np.maximum(accum_w[..., None], 1e-6))


def build_scene_depth_ramp(
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    seed: int = DEFAULT_SEED,
) -> SyntheticSceneSpec:
    """Scene 3: Continuous depth ramp (0.05 -> 0.95) plus sharp foreground pillar (0.90)."""
    _ = np.random.default_rng(seed + 202)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # --- Continuous depth ramp (0.05 at left -> 0.95 at right) ---
    t_x = xx / max(float(width - 1), 1.0)
    ramp_depth = (0.05 + 0.90 * t_x).astype(np.float32)

    # Textured corridor wall: high-contrast vertical texture markers + horizontal bands
    ramp_rgb = np.zeros((height, width, 3), dtype=np.float32)
    fine_vert = (((xx // 8).astype(np.int32) % 2) == 0).astype(np.float32)
    band_h = (((yy // 48).astype(np.int32) % 2) == 0).astype(np.float32)

    # Cool slate-emerald to soft cyan gradient along the ramp
    ramp_rgb[..., 0] = 0.14 + 0.18 * t_x + 0.16 * fine_vert
    ramp_rgb[..., 1] = 0.30 + 0.24 * (1.0 - 0.3 * band_h) + 0.18 * fine_vert
    ramp_rgb[..., 2] = 0.42 + 0.22 * (1.0 - t_x) + 0.14 * fine_vert

    # Crisp dark vertical milestone markers every 10% of depth
    for frac in np.linspace(0.1, 0.9, 9):
        mx = int(round(frac * (width - 1)))
        ramp_rgb[:, max(0, mx - 2) : min(width, mx + 2)] = np.array([0.06, 0.08, 0.10], dtype=np.float32)
        # Bright tick diamond at center line
        dist = np.abs(xx - mx) + np.abs(yy - height * 0.5)
        ramp_rgb[dist <= 14.0] = np.array([0.96, 0.96, 0.92], dtype=np.float32)

    # --- Overlapping sharp foreground pillar (d = 0.90) on the far side of the ramp ---
    d_pillar = 0.90
    px0, px1 = int(0.18 * width), int(0.34 * width)
    py0, py1 = int(0.08 * height), int(0.94 * height)
    pillar_alpha = _rounded_rect_mask(height, width, px0, py0, px1, py1, corner_r=10)
    pillar_rgb = np.zeros((height, width, 3), dtype=np.float32)
    # High-contrast terracotta & cream brick/chevron pattern
    brick_row = (yy // 20).astype(np.int32)
    brick_col = ((xx + (brick_row % 2) * 16) // 32).astype(np.int32)
    mortar = ((yy % 20) < 3) | (((xx + (brick_row % 2) * 16) % 32) < 3)
    alt = ((brick_row + brick_col) % 2).astype(np.float32)
    pillar_rgb[..., 0] = 0.78 + 0.12 * alt
    pillar_rgb[..., 1] = 0.30 + 0.10 * alt
    pillar_rgb[..., 2] = 0.18 + 0.06 * alt
    pillar_rgb[mortar] = np.array([0.94, 0.90, 0.82], dtype=np.float32)
    # Crisp dark pillar edge
    p_inner = _rounded_rect_mask(height, width, px0 + 4, py0 + 4, px1 - 4, py1 - 4, corner_r=8)
    pillar_rgb[(pillar_alpha > 0.5) & (p_inner < 0.5)] = np.array([0.16, 0.08, 0.06], dtype=np.float32)

    # Flatten sharp all-in-focus image and exact ground-truth depth
    a = pillar_alpha[..., None]
    image_rgb = validate_rgb_image(pillar_rgb * a + ramp_rgb * (1.0 - a))
    gt_depth = ramp_depth.copy()
    gt_depth[pillar_alpha >= 0.5] = np.float32(d_pillar)
    gt_depth = validate_depth_map(gt_depth)

    max_blur = 20.0
    aperture = 1.0
    focal_range = 0.05
    d_near = 0.90
    d_mid = 0.50
    d_far = 0.15

    def _compose_ramp_and_pillar(focus_d: float) -> np.ndarray:
        bg_dof = _render_continuous_ramp_dof(
            ramp_rgb,
            ramp_depth,
            focus_depth=focus_d,
            max_blur_radius=max_blur,
            aperture=aperture,
            focal_range=focal_range,
        )
        p_rad = float(
            compute_coc_radius(
                d_pillar,
                focus_depth=focus_d,
                max_blur_radius=max_blur,
                aperture=aperture,
                focal_range=focal_range,
            )
        )
        premult = pillar_rgb * pillar_alpha[..., None]
        blur_premult = _filter_with_disk(premult, p_rad, border_mode=cv2.BORDER_REPLICATE)
        blur_alpha = np.clip(
            _filter_with_disk(pillar_alpha, p_rad, border_mode=cv2.BORDER_REPLICATE),
            0.0,
            1.0,
        )
        return validate_rgb_image(blur_premult + (1.0 - blur_alpha[..., None]) * bg_dof)

    gt_dof_near = _compose_ramp_and_pillar(d_near)
    gt_dof_far = _compose_ramp_and_pillar(d_far)

    metadata = {
        "scene_id": "syn_03_depth_ramp",
        "description": (
            "Continuous horizontal depth ramp (d from 0.05 to 0.95) with vertical texture markers "
            "and an overlapping sharp foreground terracotta pillar (d=0.90)."
        ),
        "width": width,
        "height": height,
        "seed": seed,
        "near_focus_depth": d_near,
        "mid_focus_depth": d_mid,
        "far_focus_depth": d_far,
        "max_blur_radius": max_blur,
        "aperture": aperture,
        "focal_range": focal_range,
        "bokeh_shape": "disk",
        "depth_range": [0.05, 0.95],
        "foreground_pillar_depth": d_pillar,
    }

    return SyntheticSceneSpec(
        scene_id="syn_03_depth_ramp",
        description=metadata["description"],
        image_rgb=image_rgb,
        gt_depth=gt_depth,
        gt_dof_near=gt_dof_near,
        gt_dof_far=gt_dof_far,
        metadata=metadata,
    )


def save_synthetic_scene(spec: SyntheticSceneSpec, base_dir: Path) -> Path:
    """Write all artifacts for a single synthetic scene to ``base_dir/<scene_id>/``."""
    scene_dir = base_dir / spec.scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)

    save_image_rgb(spec.image_rgb, scene_dir / "image.png")
    np.save(scene_dir / "gt_depth.npy", spec.gt_depth.astype(np.float32))
    save_image_rgb(depth_to_colormap(spec.gt_depth), scene_dir / "gt_depth_vis.png")
    save_image_rgb(spec.gt_dof_near, scene_dir / "gt_dof_near.png")
    save_image_rgb(spec.gt_dof_far, scene_dir / "gt_dof_far.png")

    meta = dict(spec.metadata)
    meta["files"] = {
        "image": "image.png",
        "gt_depth": "gt_depth.npy",
        "gt_depth_vis": "gt_depth_vis.png",
        "gt_dof_near": "gt_dof_near.png",
        "gt_dof_far": "gt_dof_far.png",
    }
    (scene_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return scene_dir


def generate_all_synthetic_scenes(
    output_dir: Path | None = None,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    seed: int = DEFAULT_SEED,
) -> list[SyntheticSceneSpec]:
    """Generate and persist all 3 deterministic synthetic ground-truth scenes."""
    out_base = Path(output_dir) if output_dir is not None else (ASSETS_DIR / "synthetic")
    out_base.mkdir(parents=True, exist_ok=True)

    specs = [
        build_scene_layered_cards(width=width, height=height, seed=seed),
        build_scene_bokeh_lights(width=width, height=height, seed=seed),
        build_scene_depth_ramp(width=width, height=height, seed=seed),
    ]
    for spec in specs:
        save_synthetic_scene(spec, out_base)
    return specs


def _to_repo_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic ground-truth scenes (TKT-05).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ASSETS_DIR / "synthetic",
        help="Target directory for synthetic scenes (default: Assets/synthetic).",
    )
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Image width in pixels.")
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="Image height in pixels.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    specs = generate_all_synthetic_scenes(
        output_dir=args.output_dir,
        width=args.width,
        height=args.height,
        seed=args.seed,
    )
    for spec in specs:
        scene_dir = args.output_dir / spec.scene_id
        print(
            f"[OK] Generated {spec.scene_id} ({spec.image_rgb.shape[1]}x{spec.image_rgb.shape[0]}) -> "
            f"{_to_repo_posix(scene_dir)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
