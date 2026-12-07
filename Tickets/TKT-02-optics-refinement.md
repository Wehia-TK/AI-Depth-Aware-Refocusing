# TKT-02: Edge-Preserving Depth Refinement & Thin-Lens CoC Optics Engine

- **Wave:** 1 (Parallel)
- **GitFlow Branch:** `feature/tkt-02-optics-refinement` (branched from `develop`)
- **Commit Scope:** `optics` (e.g., `feat(optics): implement fast RGB-guided filter and signed CoC engine`)
- **Dependencies:** Wave 0 contracts only (`refocus/types.py`, `refocus/interfaces.py`, `refocus/io_utils.py`)

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `Source_Code/refocus/optics/__init__.py`
  - `Source_Code/refocus/optics/refinement.py`
  - `Source_Code/refocus/optics/coc.py`
  - `Source_Code/tests/test_optics.py`
- **Read-Only:** `Source_Code/refocus/types.py`, `interfaces.py`, `config.py`, `io_utils.py`, `tests/conftest.py`
- **Forbidden:** Do NOT edit `Source_Code/refocus/__init__.py` or other modules.

## Objective
Implement the core optical and edge-alignment components of the individual technical contribution:
1. **RGB-Guided Depth Refinement (`GuidedDepthRefiner`)** using He et al.'s fast $O(N)$ color-guided filter (box filters via `cv2.boxFilter` and per-pixel $3 \times 3$ covariance inversion in vectorized NumPy) so coarse neural depth boundaries snap tightly to true RGB silhouettes without halos.
2. **Signed Disparity-Linear Thin-Lens CoC Engine (`ThinLensCoCEngine`)** mapping normalized disparity $d(x) \in [0, 1]$ and `FocusParams` into signed pixel blur radii $c(x) \in [-r_{\max}, +r_{\max}]$:
   $$\Delta(x) = d(x) - d_f, \qquad \tilde{\Delta}(x) = \text{sign}(\Delta(x)) \cdot \max(0, |\Delta(x)| - \tau)$$
   $$c(x) = \text{clip}\!\left(\alpha \cdot r_{\max} \cdot \frac{\tilde{\Delta}(x)}{\max(1 - \tau, \epsilon)},\; -r_{\max},\; +r_{\max}\right)$$
   where $\tau = \text{focal\_range}$, $\alpha = \text{aperture}$, $r_{\max} = \text{max\_blur\_radius}$.
3. **Optical Helpers**:
   - `sample_focus_depth(depth_map: FloatMap, x: int, y: int, patch_radius: int = 3) -> float`: robust median disparity in a small neighborhood around clicked pixel `(x, y)` (clamped to bounds) so single-pixel noise doesn't destabilize focus.
   - `f_stop_to_aperture(f_stop: float, baseline_f_stop: float = 2.8) -> float`: maps photographic f-numbers (e.g., `f/1.4` -> `2.0`, `f/2.8` -> `1.0`, `f/5.6` -> `0.5`, `f/16` -> `0.175`) cleanly to `FocusParams.aperture`.
   - `detect_depth_discontinuities(depth_map: FloatMap, threshold: float = 0.08, band_width: int = 5) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]`: returns `(edge_mask, boundary_band_mask)` using Sobel/gradient magnitude and morphological dilation (used later by `TKT-07` boundary metrics and optional visualization).

## Required Exports (`refocus.optics`)
- `GuidedDepthRefiner` (implements `DepthRefiner` protocol)
- `ThinLensCoCEngine` (implements `CoCEngine` protocol)
- `sample_focus_depth`, `f_stop_to_aperture`, `detect_depth_discontinuities`

## Acceptance Criteria
- [ ] `GuidedDepthRefiner.refine(rgb, blurred_depth)` measurably sharpens a blurred/misaligned step depth map back onto the crisp RGB foreground rectangle in `synthetic_step_scene` (MAE along boundary band decreases substantially vs unrefined blurred depth).
- [ ] `GuidedDepthRefiner` runs in < 50 ms on a 720p image on CPU using vectorized OpenCV/NumPy (no Python pixel loops).
- [ ] `ThinLensCoCEngine.compute_coc` outputs exact `float32` shape `(H, W)`, returns `0.0` inside `|d - d_f| <= focal_range`, positive values for foreground (`d > d_f + focal_range`), negative values for background (`d < d_f - focal_range`), and strictly respects `[-max_blur_radius, +max_blur_radius]`.
- [ ] `Source_Code/tests/test_optics.py` covers all exports, edge cases (`aperture=0`, `focal_range=0`, out-of-bounds click clamping, constant depth map), and passes cleanly.
