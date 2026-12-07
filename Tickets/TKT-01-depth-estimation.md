# TKT-01: AI Monocular Depth Estimation & Caching Module

- **Wave:** 1 (Parallel)
- **GitFlow Branch:** `feature/tkt-01-depth-estimation` (branched from `develop`)
- **Commit Scope:** `depth` (e.g., `feat(depth): add Depth Anything V2 estimator with disk cache`)
- **Dependencies:** Wave 0 contracts only (`refocus/types.py`, `refocus/interfaces.py`, `refocus/config.py`, `refocus/io_utils.py`)

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `Source_Code/refocus/depth/__init__.py`
  - `Source_Code/refocus/depth/estimator.py`
  - `Source_Code/refocus/depth/cache.py`
  - `Source_Code/tests/test_depth.py`
- **Read-Only:** `Source_Code/refocus/types.py`, `interfaces.py`, `config.py`, `io_utils.py`, `tests/conftest.py`
- **Forbidden:** Do NOT edit `Source_Code/refocus/__init__.py`, `requirements.txt`, or any other module.

## Objective
Implement monocular relative inverse-depth (disparity) estimation backed by HuggingFace **Depth Anything V2** (`depth-anything/Depth-Anything-V2-Small-hf` default, with `v2-base` option via `SUPPORTED_DEPTH_MODELS`), **defaulting strictly to CPU (`DEFAULT_DEVICE = "cpu"`)** so broken/absent GPUs never cause driver errors, with robust percentile-clipped normalization to `[0.0, 1.0]` (`1.0` = closest foreground, `0.0` = farthest background), and an in-memory + disk `.npy` cache so interactive refocusing never re-runs neural inference on the same image.

## Required Exports (`refocus.depth`)
1. `DepthAnythingV2Estimator(model_key: str = "v2-small", device: str = DEFAULT_DEVICE, cache_dir: Path | None = CACHE_DIR, use_disk_cache: bool = True)` implementing `DepthEstimator` protocol:
   - Lazy-loads `AutoImageProcessor` and `AutoModelForDepthEstimation` on first `.estimate(...)` call so importing the class is instant and offline tests work cleanly.
   - Defaults to `"cpu"` (`DEFAULT_DEVICE`); never probes CUDA unless `device == "cuda"` is explicitly requested.
   - Converts float32 RGB `[0, 1]` to PIL `Image`, runs `torch.inference_mode()` on CPU, bicubic-resizes prediction back to exact input `(H, W)`.
   - Normalizes raw disparity using robust min/max (e.g., 1st–99th percentile or min-max with `eps=1e-6`, guarding constant arrays) into `float32` `[0.0, 1.0]` where higher = nearer.
   - Measures wall-clock `inference_ms` and sets `from_cache=True` on cache hits.
2. `MockDepthEstimator(mode: Literal["gradient", "radial", "edge"] = "radial")` implementing `DepthEstimator` protocol:
   - Zero neural/network dependencies; generates deterministic synthetic disparity maps matching input `(H, W)` for fast offline tests and CI.
3. `DepthCache(cache_dir: Path | None, max_memory_items: int = 16)`:
   - Content-hashed key (`sha256` of image bytes + shape + model_name) when `cache_key is None`, or explicit `cache_key` + `model_name`.
   - Stores float32 `.npy` files under `cache_dir` and LRU entries in memory.

## Acceptance Criteria
- [ ] `isinstance(DepthAnythingV2Estimator(), DepthEstimator)` and `isinstance(MockDepthEstimator(), DepthEstimator)` evaluate `True`.
- [ ] Output `DepthResult.raw_depth` has exact shape `(H, W)`, `dtype == np.float32`, finite values in `[0.0, 1.0]`, and `1.0` represents nearer foreground.
- [ ] Cache hit returns identical array with `from_cache == True` and skips model forward pass (verified via mock/spy in `test_depth.py`).
- [ ] Offline unit tests in `Source_Code/tests/test_depth.py` pass without internet access (mark any real HuggingFace download test with `@pytest.mark.slow`).
- [ ] All commits follow Conventional Commits and branch merges into `develop` via `--no-ff`.
