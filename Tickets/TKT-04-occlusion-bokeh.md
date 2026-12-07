# TKT-04: Boundary-Preserving Occlusion-Aware Bokeh Renderer (Core Technical Contribution)

- **Wave:** 1 (Parallel)
- **GitFlow Branch:** `feature/tkt-04-occlusion-bokeh` (branched from `develop`)
- **Commit Scope:** `bokeh` (e.g., `feat(bokeh): add aperture kernels and occlusion-aware layered bokeh renderer`)
- **Dependencies:** Wave 0 contracts only (`refocus/types.py`, `refocus/interfaces.py`, `refocus/io_utils.py`)

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `Source_Code/refocus/renderers/kernels.py`
  - `Source_Code/refocus/renderers/occlusion_bokeh.py`
  - `Source_Code/tests/test_occlusion_bokeh.py`
- **Read-Only:** `Source_Code/refocus/types.py`, `interfaces.py`, `config.py`, `io_utils.py`, `tests/conftest.py`
- **Forbidden:** Do NOT edit `Source_Code/refocus/renderers/__init__.py`, `baselines.py`, or `registry.py`.

## Objective
Implement the flagship individual technical contribution for Topic 07: physically-plausible, boundary-preserving bokeh rendering that eliminates foreground/background color bleeding halos across depth discontinuities.

### Part A — Aperture PSF Kernel Bank (`kernels.py`)
- `make_bokeh_kernel(radius: float, shape: BokehShape = "disk") -> NDArray[np.float32]`:
  - `"disk"`: anti-aliased circular pillbox PSF (smooth sub-pixel boundary transition) normalized to sum `1.0`.
  - `"hexagon"`: 6-blade polygonal camera aperture PSF with anti-aliased edges, normalized to sum `1.0`.
  - `"gaussian"`: normalized isotropic 2D Gaussian PSF with $\sigma = \max(\text{radius} / 2.0, 10^{-3})$.
- `apply_highlight_boost(image_rgb: FloatImage, boost: float) -> tuple[FloatImage, float]` & inverse tone mapping:
  - Optional linear/gamma highlight expansion ($I_{\text{hdr}} = I^{\gamma}$ or selective highlight power boost for bright specular pixels $> 0.85$) prior to bokeh convolution, then inverse compression afterwards, creating crisp circular/hexagonal specular bokeh balls without blowing out midtones.
- Fast FFT-based or spatial convolution helper (`convolve_psf(img_or_rgba, kernel)`) automatically switching between `cv2.filter2D` (small radii $\le 7$) and `scipy.signal.fftconvolve` / `np.fft.rfft2` (large radii $> 7$) for speed and exact energy conservation.

### Part B — Occlusion-Aware Layered Depth-of-Field Compositor (`occlusion_bokeh.py`)
- **`OcclusionLayeredBokehRenderer` (`name = "occlusion_layered"`)**:
  - Decomposes the scene into `N = params.num_layers` depth strata ordered **back-to-front** (disparity `0.0 -> 1.0`) with soft depth membership weights (or cumulative visibility matting) around each layer's representative signed CoC radius.
  - **Key Anti-Bleeding Mechanism**:
    1. **Background strata ($d < d_f$):** Premultiply each layer's RGB by its binary/soft layer mask $M_k$ and blur BOTH premultiplied RGB ($I \cdot M_k$) and alpha ($M_k$) with the layer's aperture PSF $K(r_k)$, normalizing by blurred alpha ($\tilde{I}_k = (K_k * (I M_k)) / (K_k * M_k + \epsilon)$) so foreground colors NEVER enter background layers!
    2. **In-focus layer ($|c| \approx 0$):** Composite cleanly on top of the blurred background using sharp visibility alpha, preventing blurred background colors from leaking onto sharp foreground silhouettes.
    3. **Foreground strata ($d > d_f$):** Blur premultiplied foreground color and alpha ($K_k * (I M_k)$, $K_k * M_k$) and alpha-composite **over** the sharp focal/background result (`out = fg_blur_rgb + (1 - fg_blur_alpha) * out`), accurately reproducing translucent foreground out-of-focus edges!
  - Handles edge cases gracefully (zero-radius passthrough, sparse empty layers, extreme apertures).

### Part C — Vectorized Depth-Aware Gather Bokeh Renderer (`occlusion_bokeh.py`)
- **`GatherBokehRenderer(use_torch: bool = True)` (`name = "gather_bokeh"`)**:
  - Real-time/interactive per-pixel depth-gated bokeh sampling using a concentric Vogel-spiral / Fibonacci disk sampling pattern (e.g., 32–48 samples per pixel) vectorized in PyTorch (CUDA if available, CPU fallback) or NumPy.
  - Each neighbor sample $q$ around center pixel $p$ receives a depth-occlusion weight $w(p, q)$ that rejects background pixels leaking onto closer sharp foreground pixels (when $d(q) < d(p) - \delta$ and $|c(p)|$ is small) and rejects sharp foreground pixels bleeding into a distant background pixel (when $d(q) > d(p) + \delta$ and $|c(q)| < \text{dist}(p, q)$).
  - Provides fast interactive frame times for the live UI (`TKT-08`) and an interesting quality-vs-speed comparison point against `OcclusionLayeredBokehRenderer` in `TKT-09`!

## Required Exports
- `refocus.renderers.kernels`: `make_bokeh_kernel`, `convolve_psf`
- `refocus.renderers.occlusion_bokeh`: `OcclusionLayeredBokehRenderer`, `GatherBokehRenderer`

## Acceptance Criteria
- [ ] All kernel shapes (`gaussian`, `disk`, `hexagon`) are non-negative, 2D float32, odd-sized, and sum to `1.0` within `1e-5`.
- [ ] Both renderers satisfy `isinstance(..., RefocusRenderer)` and return valid `RefocusResult` objects in `[0, 1]`.
- [ ] **Quantitative Anti-Bleeding Proof in Tests**: On `synthetic_step_scene` focused on the foreground (`d=0.90`), `OcclusionLayeredBokehRenderer` preserves crisp foreground edges with near-zero red-channel bleed into the blurred blue-green background and preserves foreground interior sharpness (`PSNR > 35 dB` inside foreground box).
- [ ] On `synthetic_step_scene` focused on the background (`d=0.15`), foreground blurs smoothly OVER the sharp background without harsh black rings.
- [ ] `Source_Code/tests/test_occlusion_bokeh.py` tests both renderers, all three bokeh shapes, highlight boost, zero-CoC passthrough, and passes cleanly on CPU (and GPU if available).
