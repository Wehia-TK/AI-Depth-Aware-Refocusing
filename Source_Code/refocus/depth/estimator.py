"""Monocular depth estimators (Depth Anything V2 & offline MockDepthEstimator)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image

from refocus.config import CACHE_DIR, DEFAULT_DEVICE, SUPPORTED_DEPTH_MODELS
from refocus.depth.cache import DepthCache
from refocus.io_utils import validate_rgb_image
from refocus.types import DepthResult, FloatImage, FloatMap


def normalize_depth(
    raw_disparity: np.ndarray,
    *,
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
    eps: float = 1e-6,
) -> FloatMap:
    """Normalize raw relative disparity into float32 [0.0, 1.0] (1.0 = nearest).

    Uses robust percentile clipping (`low_percentile`–`high_percentile`) with a
    min-max fallback and constant-array guard so NaNs, Infs, or flat predictions
    never produce invalid values.
    """
    arr = np.asarray(raw_disparity, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D disparity array, got shape {arr.shape}")

    if not np.all(np.isfinite(arr)):
        finite_mask = np.isfinite(arr)
        fill_val = float(np.median(arr[finite_mask])) if np.any(finite_mask) else 0.0
        arr = np.where(finite_mask, arr, fill_val).astype(np.float32, copy=False)

    lo, hi = np.percentile(arr, [low_percentile, high_percentile])
    span = float(hi - lo)
    if span < eps:
        lo = float(arr.min())
        hi = float(arr.max())
        span = hi - lo
        if span < eps:
            return np.zeros(arr.shape, dtype=np.float32)

    norm = (arr - float(lo)) / span
    return np.ascontiguousarray(np.clip(norm, 0.0, 1.0), dtype=np.float32)


def _resolve_model_name(model_key: str) -> str:
    if model_key in SUPPORTED_DEPTH_MODELS:
        return SUPPORTED_DEPTH_MODELS[model_key]
    if model_key in SUPPORTED_DEPTH_MODELS.values():
        return model_key
    supported = ", ".join(sorted(SUPPORTED_DEPTH_MODELS))
    raise ValueError(f"Unsupported model_key '{model_key}'. Choose one of: {supported}")


class DepthAnythingV2Estimator:
    """Monocular relative inverse-depth estimator backed by Depth Anything V2.

    Defaults strictly to CPU (`DEFAULT_DEVICE = "cpu"`) and lazy-loads
    HuggingFace weights on the first `.estimate(...)` cache miss so importing
    and instantiating the estimator is instant and works offline.
    """

    def __init__(
        self,
        model_key: str = "v2-small",
        device: str = DEFAULT_DEVICE,
        cache_dir: Path | str | None = CACHE_DIR,
        use_disk_cache: bool = True,
        max_memory_items: int = 16,
    ) -> None:
        self.model_key: str = model_key
        self.model_name: str = _resolve_model_name(model_key)
        self.device: str = device
        self.use_disk_cache: bool = use_disk_cache

        effective_cache_dir = Path(cache_dir) if (use_disk_cache and cache_dir is not None) else None
        self._cache: DepthCache = DepthCache(
            cache_dir=effective_cache_dir,
            max_memory_items=max_memory_items,
        )
        self._processor: Any = None
        self._model: Any = None

    @property
    def cache(self) -> DepthCache:
        """Return the underlying `DepthCache` instance."""
        return self._cache

    def _ensure_loaded(self) -> None:
        """Lazy-load HuggingFace processor and model onto `self.device`."""
        if self._processor is not None and self._model is not None:
            return

        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        # Never probe CUDA unless explicitly requested by the caller.
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"Device '{self.device}' was explicitly requested, but CUDA is not available."
            )

        self._processor = AutoImageProcessor.from_pretrained(self.model_name)
        model = AutoModelForDepthEstimation.from_pretrained(self.model_name)
        model.to(self.device)
        model.eval()
        self._model = model

    def _predict_raw(self, image_rgb: FloatImage) -> FloatMap:
        """Run neural forward pass and bicubic-resize prediction to input `(H, W)`."""
        self._ensure_loaded()

        import torch
        import torch.nn.functional as F

        h, w = image_rgb.shape[:2]
        uint8_rgb = np.round(image_rgb * 255.0).astype(np.uint8)
        pil_image = Image.fromarray(uint8_rgb, mode="RGB")

        inputs = self._processor(images=pil_image, return_tensors="pt")
        inputs = {
            k: v.to(self.device) if hasattr(v, "to") else v
            for k, v in inputs.items()
        }

        with torch.inference_mode():
            outputs = self._model(**inputs)

        predicted = outputs.predicted_depth
        if predicted.ndim == 2:
            predicted = predicted.unsqueeze(0).unsqueeze(0)
        elif predicted.ndim == 3:
            predicted = predicted.unsqueeze(1)
        elif predicted.ndim != 4:
            raise ValueError(f"Unexpected predicted_depth shape: {tuple(predicted.shape)}")

        resized = F.interpolate(
            predicted.float(),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        )
        raw_np = resized.squeeze(0).squeeze(0).detach().cpu().numpy()
        return np.ascontiguousarray(raw_np, dtype=np.float32)

    def estimate(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
    ) -> DepthResult:
        """Estimate normalized disparity `[0.0, 1.0]` (`1.0` = closest) for `image_rgb`."""
        rgb = validate_rgb_image(image_rgb)
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()

        key = self._cache.make_key(rgb, self.model_name, cache_key=cache_key)
        cached = self._cache.get(key)
        if cached is not None and cached.shape == (h, w):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return DepthResult(
                raw_depth=cached,
                model_name=self.model_name,
                device=self.device,
                inference_ms=elapsed_ms,
                from_cache=True,
            )

        raw_pred = self._predict_raw(rgb)
        normalized = normalize_depth(raw_pred)
        self._cache.put(key, normalized)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DepthResult(
            raw_depth=normalized,
            model_name=self.model_name,
            device=self.device,
            inference_ms=elapsed_ms,
            from_cache=False,
        )


class MockDepthEstimator:
    """Zero-dependency deterministic synthetic depth estimator for offline tests & CI."""

    _VALID_MODES: tuple[str, ...] = ("gradient", "radial", "edge")

    def __init__(self, mode: Literal["gradient", "radial", "edge"] = "radial") -> None:
        if mode not in self._VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose one of: {self._VALID_MODES}")
        self.mode: Literal["gradient", "radial", "edge"] = mode
        self.model_name: str = f"mock-depth-{mode}"
        self.device: str = DEFAULT_DEVICE

    def estimate(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
    ) -> DepthResult:
        """Generate a deterministic `[0.0, 1.0]` disparity map matching input `(H, W)`."""
        _ = cache_key
        rgb = validate_rgb_image(image_rgb)
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()

        if self.mode == "gradient":
            if w == 1:
                depth = np.full((h, 1), 0.5, dtype=np.float32)
            else:
                ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)
                depth = np.broadcast_to(ramp[None, :], (h, w)).copy()
        elif self.mode == "radial":
            yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
            xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            dist = np.sqrt(xx * xx + yy * yy) / np.sqrt(2.0, dtype=np.float32)
            depth = np.clip(1.0 - dist, 0.0, 1.0).astype(np.float32, copy=False)
        else:  # "edge"
            luma = (
                0.299 * rgb[..., 0]
                + 0.587 * rgb[..., 1]
                + 0.114 * rgb[..., 2]
            ).astype(np.float32)
            gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
            grad_mag = np.sqrt(gx * gx + gy * gy)
            blurred_grad = cv2.GaussianBlur(grad_mag, (0, 0), sigmaX=3.0)
            combined = 0.65 * luma + 0.35 * blurred_grad
            depth = normalize_depth(combined)

        depth = np.ascontiguousarray(np.clip(depth, 0.0, 1.0), dtype=np.float32)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DepthResult(
            raw_depth=depth,
            model_name=self.model_name,
            device=self.device,
            inference_ms=elapsed_ms,
            from_cache=False,
        )
