"""Shared image/depth I/O, validation, and visualization helpers (Wave-0 utility)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from refocus.types import FloatImage, FloatMap


def validate_rgb_image(image_rgb: np.ndarray) -> FloatImage:
    """Validate and coerce an RGB image to contiguous float32 in [0, 1]."""
    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {arr.shape}")
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32, copy=False)
    return np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)


def validate_depth_map(depth_map: np.ndarray, expected_hw: tuple[int, int] | None = None) -> FloatMap:
    """Validate and coerce a depth/disparity map to contiguous float32 in [0, 1]."""
    arr = np.asarray(depth_map, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D depth map of shape (H, W), got {arr.shape}")
    if expected_hw is not None and arr.shape != expected_hw:
        raise ValueError(f"Depth map shape {arr.shape} does not match image shape {expected_hw}")
    return np.ascontiguousarray(np.clip(arr, 0.0, 1.0), dtype=np.float32)


def load_image_rgb(path: str | Path, max_side: int | None = None) -> FloatImage:
    """Load an image from disk as float32 RGB in [0, 1], optionally downscaling max dimension."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image at: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if max_side is not None and max(rgb.shape[:2]) > max_side:
        h, w = rgb.shape[:2]
        scale = max_side / float(max(h, w))
        new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb.astype(np.float32) / 255.0, dtype=np.float32)


def save_image_rgb(image_rgb: FloatImage, path: str | Path) -> Path:
    """Save a float32 RGB image in [0, 1] to disk (creates parent directories)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = validate_rgb_image(image_rgb)
    uint8_rgb = np.round(rgb * 255.0).astype(np.uint8)
    bgr = cv2.cvtColor(uint8_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(out_path), bgr):
        raise OSError(f"Failed to write image to: {out_path}")
    return out_path


def depth_to_colormap(depth_map: FloatMap) -> FloatImage:
    """Convert normalized depth map [0, 1] (1=near) to an RGB Inferno visualization in [0, 1]."""
    d = validate_depth_map(depth_map)
    u8 = np.round(d * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.astype(np.float32) / 255.0, dtype=np.float32)


def coc_to_colormap(coc_map: FloatMap, max_blur_radius: float) -> FloatImage:
    """Visualize signed CoC map: blue=background (<0), white=in-focus (0), red=foreground (>0)."""
    coc = np.asarray(coc_map, dtype=np.float32)
    denom = max(float(max_blur_radius), 1e-6)
    norm = np.clip(coc / denom, -1.0, 1.0)
    rgb = np.ones((*coc.shape, 3), dtype=np.float32)
    fg = np.clip(norm, 0.0, 1.0)
    bg = np.clip(-norm, 0.0, 1.0)
    # Foreground -> warm red/orange, Background -> cool blue
    rgb[..., 0] = 1.0 - 0.85 * bg
    rgb[..., 1] = 1.0 - 0.72 * fg - 0.55 * bg
    rgb[..., 2] = 1.0 - 0.85 * fg
    return np.ascontiguousarray(np.clip(rgb, 0.0, 1.0), dtype=np.float32)
