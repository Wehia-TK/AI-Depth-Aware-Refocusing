"""Offline unit tests for TKT-01: AI Monocular Depth Estimation & Caching Module."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from refocus.config import DEFAULT_DEVICE, SUPPORTED_DEPTH_MODELS
from refocus.depth import (
    DepthAnythingV2Estimator,
    DepthCache,
    MockDepthEstimator,
    normalize_depth,
)
from refocus.interfaces import DepthEstimator
from refocus.types import DepthResult, FloatImage, FloatMap


class _FakeProcessor:
    """Minimal stand-in for HuggingFace AutoImageProcessor."""

    def __init__(self) -> None:
        self.calls: int = 0

    def __call__(self, *, images: Any, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        self.calls += 1
        arr = np.asarray(images, dtype=np.float32) / 255.0
        # Return (1, 3, H, W) tensor
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
        return {"pixel_values": tensor}


class _FakeDepthModel:
    """Minimal stand-in for HuggingFace AutoModelForDepthEstimation.

    Emits a lower-resolution disparity map whose center has higher disparity
    (closer foreground) than the border (farther background), verifying both
    bicubic upsampling and foreground-near normalization.
    """

    def __init__(self, out_hw: tuple[int, int] = (32, 40)) -> None:
        self.out_hw = out_hw
        self.forward_calls: int = 0
        self.device_moved_to: str | None = None
        self.eval_called: bool = False

    def to(self, device: str) -> _FakeDepthModel:
        self.device_moved_to = device
        return self

    def eval(self) -> _FakeDepthModel:
        self.eval_called = True
        return self

    def __call__(self, **inputs: torch.Tensor) -> SimpleNamespace:
        self.forward_calls += 1
        assert "pixel_values" in inputs
        oh, ow = self.out_hw
        yy = torch.linspace(-1.0, 1.0, oh, dtype=torch.float32)[:, None]
        xx = torch.linspace(-1.0, 1.0, ow, dtype=torch.float32)[None, :]
        # Higher raw disparity in the center (foreground = near)
        disparity = 10.0 - 4.0 * torch.sqrt(xx * xx + yy * yy)
        return SimpleNamespace(predicted_depth=disparity.unsqueeze(0))


# ---------------------------------------------------------------------------
# Protocol conformance & configuration defaults
# ---------------------------------------------------------------------------


def test_protocol_conformance() -> None:
    assert isinstance(DepthAnythingV2Estimator(use_disk_cache=False), DepthEstimator)
    assert isinstance(MockDepthEstimator(), DepthEstimator)


def test_depth_anything_defaults_and_lazy_loading() -> None:
    est = DepthAnythingV2Estimator(use_disk_cache=False)
    assert est.device == DEFAULT_DEVICE == "cpu"
    assert est.model_name == SUPPORTED_DEPTH_MODELS["v2-small"]
    assert est._processor is None
    assert est._model is None

    est_base = DepthAnythingV2Estimator(model_key="v2-base", use_disk_cache=False)
    assert est_base.model_name == SUPPORTED_DEPTH_MODELS["v2-base"]

    est_full_id = DepthAnythingV2Estimator(
        model_key=SUPPORTED_DEPTH_MODELS["v2-large"],
        use_disk_cache=False,
    )
    assert est_full_id.model_name == SUPPORTED_DEPTH_MODELS["v2-large"]

    with pytest.raises(ValueError, match="Unsupported model_key"):
        DepthAnythingV2Estimator(model_key="v2-nonexistent", use_disk_cache=False)


# ---------------------------------------------------------------------------
# Normalization helper
# ---------------------------------------------------------------------------


def test_normalize_depth_ordering_and_outlier_robustness() -> None:
    raw = np.linspace(10.0, 50.0, 100 * 100, dtype=np.float32).reshape(100, 100)
    raw[0, 0] = -1000.0  # extreme low outlier
    raw[-1, -1] = 1000.0  # extreme high outlier

    norm = normalize_depth(raw)
    assert norm.shape == (100, 100)
    assert norm.dtype == np.float32
    assert np.all(np.isfinite(norm))
    assert float(norm.min()) >= 0.0
    assert float(norm.max()) <= 1.0
    # Higher raw disparity remains nearer (higher normalized disparity)
    assert float(norm[-2, -2]) > float(norm[1, 1])
    # Percentile clipping prevents outliers from compressing the midrange
    assert float(norm[50, 50]) == pytest.approx(0.5, abs=0.05)


def test_normalize_depth_constant_and_nonfinite() -> None:
    const = np.full((16, 20), 42.0, dtype=np.float32)
    norm_const = normalize_depth(const)
    assert norm_const.shape == (16, 20)
    assert norm_const.dtype == np.float32
    assert np.all(np.isfinite(norm_const))
    assert np.all((norm_const >= 0.0) & (norm_const <= 1.0))

    with_nan = np.linspace(0.0, 10.0, 16 * 20, dtype=np.float32).reshape(16, 20)
    with_nan[0, 0] = np.nan
    with_nan[0, 1] = np.inf
    with_nan[0, 2] = -np.inf
    norm_nan = normalize_depth(with_nan)
    assert np.all(np.isfinite(norm_nan))
    assert np.all((norm_nan >= 0.0) & (norm_nan <= 1.0))

    with pytest.raises(ValueError, match="2D"):
        normalize_depth(np.zeros((4, 4, 3), dtype=np.float32))


# ---------------------------------------------------------------------------
# MockDepthEstimator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["gradient", "radial", "edge"])
def test_mock_depth_estimator_modes(
    mode: str,
    synthetic_step_scene: tuple[FloatImage, FloatMap],
) -> None:
    img, _ = synthetic_step_scene
    est = MockDepthEstimator(mode=mode)  # type: ignore[arg-type]

    res1 = est.estimate(img)
    res2 = est.estimate(img)

    assert isinstance(res1, DepthResult)
    assert res1.raw_depth.shape == img.shape[:2]
    assert res1.raw_depth.dtype == np.float32
    assert res1.raw_depth.flags["C_CONTIGUOUS"]
    assert np.all(np.isfinite(res1.raw_depth))
    assert float(res1.raw_depth.min()) >= 0.0
    assert float(res1.raw_depth.max()) <= 1.0
    assert res1.device == "cpu"
    assert res1.from_cache is False
    assert res1.inference_ms >= 0.0
    np.testing.assert_array_equal(res1.raw_depth, res2.raw_depth)

    if mode == "radial":
        h, w = img.shape[:2]
        assert float(res1.raw_depth[h // 2, w // 2]) > float(res1.raw_depth[0, 0])
    elif mode == "gradient":
        assert float(res1.raw_depth[0, -1]) > float(res1.raw_depth[0, 0])


def test_mock_depth_estimator_invalid_mode() -> None:
    with pytest.raises(ValueError, match="Unsupported mode"):
        MockDepthEstimator(mode="invalid")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# DepthCache
# ---------------------------------------------------------------------------


def test_depth_cache_keys_and_lru_eviction(
    synthetic_step_scene: tuple[FloatImage, FloatMap],
) -> None:
    img, depth = synthetic_step_scene
    cache = DepthCache(cache_dir=None, max_memory_items=2)

    k1 = cache.make_key(img, "model-a")
    k1_repeat = cache.make_key(img.copy(), "model-a")
    k2 = cache.make_key(img, "model-b")
    assert k1 == k1_repeat
    assert k1 != k2

    # Explicit key with filesystem-hostile characters is safely hashed
    k_explicit = cache.make_key(img, "model-a", cache_key="../scenes/a:b c")
    assert "/" not in k_explicit and ":" not in k_explicit and " " not in k_explicit

    cache.put("a", depth)
    cache.put("b", depth * 0.5)
    assert len(cache) == 2

    # Touch "a" so "b" becomes least-recently-used
    hit_a = cache.get("a")
    assert hit_a is not None
    np.testing.assert_array_equal(hit_a, depth)

    # Mutating returned copy must not corrupt cached entry
    hit_a[:] = 0.0
    np.testing.assert_array_equal(cache.get("a"), depth)

    # Inserting "c" should evict "b", keeping "a" and "c"
    cache.put("c", depth * 0.25)
    assert len(cache) == 2
    assert "a" in cache
    assert "c" in cache
    assert "b" not in cache


def test_depth_cache_disk_persistence_and_corruption_guard(
    tmp_path: Path,
    synthetic_step_scene: tuple[FloatImage, FloatMap],
) -> None:
    _, depth = synthetic_step_scene
    cache_dir = tmp_path / "depth_cache"

    writer = DepthCache(cache_dir=cache_dir, max_memory_items=4)
    writer.put("scene_01", depth)
    npy_path = writer.disk_path("scene_01")
    assert npy_path is not None and npy_path.is_file()

    # Fresh cache instance loads from disk
    reader = DepthCache(cache_dir=cache_dir, max_memory_items=4)
    loaded = reader.get("scene_01")
    assert loaded is not None
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, depth)

    # Corrupted .npy file is treated gracefully as a cache miss
    corrupt_path = cache_dir / "corrupt_key.npy"
    corrupt_path.write_bytes(b"not a valid npy file")
    assert reader.get("corrupt_key") is None

    # clear(include_disk=True) removes disk entries
    reader.clear(include_disk=True)
    assert not npy_path.exists()


# ---------------------------------------------------------------------------
# DepthAnythingV2Estimator offline end-to-end with mocked model + caching
# ---------------------------------------------------------------------------


def test_depth_anything_offline_inference_and_cache_hits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_step_scene: tuple[FloatImage, FloatMap],
) -> None:
    img, _ = synthetic_step_scene
    h, w = img.shape[:2]
    cache_dir = tmp_path / "model_cache"

    # Guard: CPU default must NEVER probe torch.cuda.is_available()
    def _forbid_cuda_probe() -> bool:
        raise AssertionError("CUDA must not be probed when device='cpu'")

    monkeypatch.setattr(torch.cuda, "is_available", _forbid_cuda_probe)

    fake_processor = _FakeProcessor()
    fake_model = _FakeDepthModel(out_hw=(32, 40))

    est = DepthAnythingV2Estimator(
        model_key="v2-small",
        device="cpu",
        cache_dir=cache_dir,
        use_disk_cache=True,
    )
    est._processor = fake_processor
    est._model = fake_model

    # 1. First call: cache miss -> runs forward pass
    res1 = est.estimate(img)
    assert res1.from_cache is False
    assert res1.device == "cpu"
    assert res1.model_name == SUPPORTED_DEPTH_MODELS["v2-small"]
    assert res1.raw_depth.shape == (h, w)
    assert res1.raw_depth.dtype == np.float32
    assert np.all(np.isfinite(res1.raw_depth))
    assert float(res1.raw_depth.min()) >= 0.0
    assert float(res1.raw_depth.max()) <= 1.0
    # Center is closer (higher disparity) than corners
    assert float(res1.raw_depth[h // 2, w // 2]) > float(res1.raw_depth[0, 0])
    assert fake_model.forward_calls == 1
    assert fake_processor.calls == 1

    # 2. Second call with identical image: memory cache hit -> skips forward pass
    res2 = est.estimate(img)
    assert res2.from_cache is True
    np.testing.assert_array_equal(res2.raw_depth, res1.raw_depth)
    assert fake_model.forward_calls == 1
    assert fake_processor.calls == 1

    # 3. Fresh estimator pointing to same disk cache_dir: disk cache hit -> 0 forward calls
    fresh_processor = _FakeProcessor()
    fresh_model = _FakeDepthModel(out_hw=(32, 40))
    est2 = DepthAnythingV2Estimator(
        model_key="v2-small",
        device="cpu",
        cache_dir=cache_dir,
        use_disk_cache=True,
    )
    est2._processor = fresh_processor
    est2._model = fresh_model

    res3 = est2.estimate(img)
    assert res3.from_cache is True
    np.testing.assert_array_equal(res3.raw_depth, res1.raw_depth)
    assert fresh_model.forward_calls == 0
    assert fresh_processor.calls == 0


def test_depth_anything_explicit_cache_key_and_no_disk_cache(
    tmp_path: Path,
    synthetic_step_scene: tuple[FloatImage, FloatMap],
) -> None:
    img, _ = synthetic_step_scene
    cache_dir = tmp_path / "unused_disk_cache"

    fake_processor = _FakeProcessor()
    fake_model = _FakeDepthModel(out_hw=(24, 32))

    est = DepthAnythingV2Estimator(
        model_key="v2-small",
        device="cpu",
        cache_dir=cache_dir,
        use_disk_cache=False,
    )
    est._processor = fake_processor
    est._model = fake_model

    res1 = est.estimate(img, cache_key="custom-scene-key")
    res2 = est.estimate(img, cache_key="custom-scene-key")

    assert res1.from_cache is False
    assert res2.from_cache is True
    np.testing.assert_array_equal(res1.raw_depth, res2.raw_depth)
    assert fake_model.forward_calls == 1
    assert not cache_dir.exists()


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("RUN_SLOW_HF_TESTS"),
    reason="Set RUN_SLOW_HF_TESTS=1 to download and run real HuggingFace Depth Anything V2 weights.",
)
def test_depth_anything_v2_real_model_download(
    tmp_path: Path,
    synthetic_step_scene: tuple[FloatImage, FloatMap],
) -> None:
    img, _ = synthetic_step_scene
    est = DepthAnythingV2Estimator(
        model_key="v2-small",
        device="cpu",
        cache_dir=tmp_path / "hf_cache",
        use_disk_cache=True,
    )
    res = est.estimate(img)
    assert res.raw_depth.shape == img.shape[:2]
    assert res.raw_depth.dtype == np.float32
    assert np.all(np.isfinite(res.raw_depth))
    assert float(res.raw_depth.min()) >= 0.0
    assert float(res.raw_depth.max()) <= 1.0
