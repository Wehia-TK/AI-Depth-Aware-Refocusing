# TKT-03: Baseline Blur Renderers (Uniform Blur & Naive Depth Blur)

- **Wave:** 1 (Parallel)
- **GitFlow Branch:** `feature/tkt-03-baseline-renderers` (branched from `develop`)
- **Commit Scope:** `baselines` (e.g., `feat(baselines): implement uniform and naive depth blur renderers`)
- **Dependencies:** Wave 0 contracts only (`refocus/types.py`, `refocus/interfaces.py`, `refocus/io_utils.py`)

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `Source_Code/refocus/renderers/baselines.py`
  - `Source_Code/tests/test_baselines.py`
- **Read-Only:** `Source_Code/refocus/types.py`, `interfaces.py`, `config.py`, `io_utils.py`, `tests/conftest.py`
- **Forbidden:** Do NOT edit `Source_Code/refocus/renderers/__init__.py`, `kernels.py`, `occlusion_bokeh.py`, or `registry.py`.

## Objective
Implement the two required baseline renderers against which our proposed occlusion-aware renderer will be evaluated in `TKT-07` and `TKT-09`:

1. **`UniformBlurRenderer` (`name = "uniform"`)**:
   - Explicitly required by Topic 07 evaluation criteria (*"comparison with uniform blur"*).
   - Computes an equivalent global blur radius from the scene's mean out-of-focus `|coc_map|` (or `0.5 * aperture * max_blur_radius` when CoC is near zero, and exact pass-through when `aperture == 0` or `max(|coc_map|) < 0.25`) and applies a spatially uniform Gaussian blur (`cv2.GaussianBlur`) across the entire photograph.
   - Demonstrates why depth-unaware uniform blur destroys sharpness inside the intended focal plane.
2. **`NaiveDepthBlurRenderer` (`name = "naive_depth"`)**:
   - Standard depth-dependent blur *without* occlusion matting or foreground/background separation: builds a multi-scale Gaussian pyramid/stack of blurred full-RGB images across blur radii $[0, r_{\max}]$ and linearly interpolates each pixel's RGB value based solely on `|coc_map[y, x]|`.
   - Serves as the crucial **depth-aware but boundary-unaware baseline**: it keeps the focal plane sharp, yet visibly exhibits foreground-into-background color bleeding and halo artifacts across sharp depth discontinuities (directly proving the value of `TKT-04`).

## Required Exports (`refocus.renderers.baselines`)
- `UniformBlurRenderer` (implements `RefocusRenderer`, `name = "uniform"`)
- `NaiveDepthBlurRenderer` (implements `RefocusRenderer`, `name = "naive_depth"`)

## Acceptance Criteria
- [ ] Both classes satisfy `isinstance(renderer, RefocusRenderer)` and return valid `RefocusResult` objects with `float32` RGB in `[0, 1]`, measured `render_ms`, and `metadata` recording effective sigma/levels.
- [ ] When `coc_map` is all zeros (or `aperture == 0`), both renderers return the input image unchanged (PSNR > 60 dB / exact equality).
- [ ] On `synthetic_step_scene` focused on the foreground (`d=0.90`), `UniformBlurRenderer` measurably blurs the foreground while `NaiveDepthBlurRenderer` preserves the interior of the foreground but shows measurable background-edge color bleeding right outside the foreground box.
- [ ] `Source_Code/tests/test_baselines.py` passes completely and runs in < 2 seconds on CPU.
