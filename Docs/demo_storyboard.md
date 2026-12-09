# Topic 07 — Demonstration Video Storyboard & Live Discussion Guide (v2.0)

- **Deliverable:** `Demo.mp4` (repository root)
- **Generator Script:** `Source_Code/tools/record_demo.py`
- **Target Specification:** `1280×720` (720p HD), `30.00 fps`, `112.00 seconds` (`3360 frames`, strictly within the 60–180 s course guideline), H.264 (`yuv420p`, `+faststart`), compact size `< 10 MB` (`< 25 MB` budget).

---

## 1. Exact Regeneration Command

From the repository root (`d:\12th Project - Multimedia`):

```powershell
# Default: generates Demo.mp4 (1280x720, 30 fps, 112s, H.264 via ffmpeg if available)
.\.venv\Scripts\python.exe Source_Code/tools/record_demo.py

# Optional flags:
.\.venv\Scripts\python.exe Source_Code/tools/record_demo.py --output Demo.mp4 --fps 30
.\.venv\Scripts\python.exe Source_Code/tools/record_demo.py --no-ffmpeg  # OpenCV mp4v only
```

> **Performance Note:** On a CPU-only machine (`device="cpu"`), `Depth-Anything-V2-Base-hf` runs once per scene (cached automatically on disk) and keyframes are pre-rendered at 9–11 focus/aperture steps before smooth 30 fps temporal interpolation, completing the entire 112-second video in ~2 minutes.

---

## 2. Scene-by-Scene Storyboard (`Demo.mp4`)

| Act | Timecode | Duration | Scene / Asset | Visual Elements & Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Act 1** | `0:00–0:12` | 12.0 s | Dark-Studio Title Card | Project title (*AI-Assisted Depth-Aware Image Refocusing*), animated virtual iris diaphragm, and 3-stage optical pipeline flow (**Depth Anything V2 Base** → **RGB-Guided Filter & Hybrid Mask R-CNN/SlimSAM Lock** → **Occlusion-Aware Layered Bokeh**). |
| **Act 2A** | `0:12–0:24` | 12.0 s | `real_04_perspective_motorcycle.jpg` | Interactive click-to-focus rack sweep (**Near** handlebars `d=0.88` → **Mid** bike frame `d=0.50` → **Far** workshop wall `d=0.14`) with animated pulsing reticle crosshair, synced **Refined Depth Map (Inferno)** inset, live **Signed CoC Map** (Blue=BG, White=In-Focus, Red=FG), and focal-plane tracker bar. |
| **Act 2B** | `0:24–0:36` | 12.0 s | `real_02_tabletop_coffee.jpg` | Multi-depth tabletop click-to-focus rack sweep (**Near** cup rim `d=0.88` → **Mid** saucer `d=0.50` → **Far** background tabletop `d=0.24`), demonstrating curved rim separation and real-time CoC zero-crossing shift. |
| **Act 3A** | `0:36–0:46` | 10.0 s | `syn_02_bokeh_lights` | Programmable thin-lens aperture sweep from **`f/11`** (deep DoF) to **`f/1.4`** (shallow DoF) with foreground silhouette locked at `d=0.88`, animated 6-blade lens diaphragm diagram, and **2.5× Specular Bokeh Magnifier** showing point lights blooming into luminous bokeh discs. |
| **Act 3B** | `0:46–0:56` | 10.0 s | `syn_02_bokeh_lights` | Side-by-side 3-panel + **3× Specular Highlight Crop** comparison of **Circular Disk PSF**, **6-Blade Hexagonal PSF**, and **Gaussian PSF (Baseline)** at `f/1.4` (`highlight_boost=1.5`). |
| **Act 4A-1** | `0:56–1:02` | 6.0 s | `syn_01_layered_cards` | Animated split-screen wipe + **3× Boundary Loupe** comparing **Uniform Blur** (destroys subject sharpness) vs. **Proposed Occlusion-Aware Layered Bokeh** (razor-sharp foreground `d=0.92`, smoothly blurred background `d=0.12`). |
| **Act 4A-2** | `1:02–1:14` | 12.0 s | `syn_01_layered_cards` | Animated split-screen wipe + **3× Boundary Loupe** anchored on the high-contrast `d=0.92 \| d=0.12` discontinuity (`x=552, y=240`) comparing **Naive Depth Blur** (visible red/white foreground color bleeding halo into blue background) vs. **Proposed Occlusion-Aware Layered Bokeh** (crisp halo-free silhouette). |
| **Act 4B** | `1:14–1:24` | 10.0 s | `real_03_fine_edges_chelsea.jpg` | Split-screen wipe + **3× Depth Edge Loupe** comparing **RGB-Guided Filter OFF (Raw Depth)** vs. **RGB-Guided Filter ON (`r=5, eps=2e-3`)**, showing how He et al.'s guided filter snaps neural depth edges onto fine cat fur and ear silhouettes. |
| **Act 4C** | `1:24–1:36` | 12.0 s | `real_04_perspective_motorcycle.jpg` | Split-screen wipe comparing **Pure Depth-Plane Focus** (blurs angled handlebars, mirror, and taillight) vs. **Hybrid AI Subject Focus Lock (`Mask R-CNN + SlimSAM` + Depth-Gated Hole Punch)** with live **Cyan Subject Mask** preview and **3× Handlebar & Fork Gap Loupe** proving enclosed background gaps remain cleanly blurred. |
| **Act 5** | `1:36–1:52` | 16.0 s | ApertureLab Studio Summary | Overview of the interactive FastAPI + Canvas Web Studio (`Click-to-Focus + AI Subject Lock`, `Split Comparator`, `2×2 Method Grid`, `3× Loupe`, `Optical Maps & Depth Model Switcher`, `PNG Export`), verified CLI commands (`run_app.py`, `run_experiments.py`, `record_demo.py`, `pytest`), and clean closing fade-out. |

---

## 3. Instructor Discussion & Live Q&A Talking Points (Section 09)

Use these concise talking points during the live presentation and instructor Q&A:

1. **Why monocular depth alone is not enough for realistic refocusing (`0:00–0:12`, `1:14–1:24`):**
   - Foundation monocular depth models (Depth Anything V2 Base / Small) output relative disparity maps whose patch boundaries slightly lag behind fine RGB edges (fur, whiskers, handlebars).
   - Applying an edge-preserving **RGB-Guided Filter** (He et al., `radius=5, eps=2e-3`) transfers high-frequency RGB boundaries onto the disparity map in milliseconds on CPU, boosting real-scene in-focus sharpness by **+8.9%** (`0.762 → 0.830`).

2. **How the thin-lens Circle of Confusion (CoC) model works (`0:12–0:46`):**
   - We compute a **signed CoC radius** per pixel: $c(x) = \operatorname{clip}\!\big(\frac{\alpha\, r_{\max}}{1-\tau}\,\operatorname{sign}(d(x)-d_f)\max(0, |d(x)-d_f|-\tau),\; -r_{\max},\; +r_{\max}\big)$.
   - Keeping the sign is critical: $c > 0$ (red in the CoC map) marks out-of-focus **foreground** occluders that must feather translucently *over* the background, $c = 0$ (white) is the sharp **focal plane**, and $c < 0$ (blue) marks out-of-focus **background** that must stay strictly *behind* sharp foreground silhouettes.

3. **Why Naive Depth Blur fails at occlusion boundaries and how Unified Layered Compositing fixes it (`0:56–1:14`):**
   - Naive spatially varying blur convolves full-image pixels across depth cliffs, leaking bright foreground colors into the blurred background (clearly visible in the 3× loupe on `syn_01_layered_cards`).
   - Our **Occlusion-Aware Layered Renderer** decomposes signed CoC into unified tent-weighted strata, composites background + in-focus strata back-to-front with premultiplied alpha, extrapolates smooth disocclusion fill behind blurred foreground edges, and applies additive foreground coverage (`fg_coverage`) so continuous foreground ramps never leak blobs while achieving **43.08 dB PSNR / 0.9894 SSIM** (+8.27 dB over Naive Depth Blur).

4. **Why Hybrid AI Subject Lock + Depth-Gated Hole Punch solves angled 3D subjects (`1:24–1:36`):**
   - A pure thin-lens focal plane slices diagonally through angled objects (blurring motorcycle handlebars/taillight or a leaning person's feet).
   - Our hybrid **Mask R-CNN + SlimSAM** segmenter locks the entire clicked subject (`99.7%` sharpness / `60.91 dB` PSNR on the motorcycle, `+36.66 dB` over pure depth plane) while full-resolution RGB-guided matting and a **depth-gated hole punch** cut out enclosed background gaps (between handlebars, forks, and spokes) so they blur naturally (`96.0%` background blur reduction).

5. **Interactive CPU Performance & Reproducibility (`1:36–1:52`):**
   - Depth estimation runs **once per image** and is cached on disk (`28.3–131.9 ms` cached lookup vs. `1.11–2.76 s` cold `v2-base` or `0.38–1.07 s` cold `v2-small`); half-resolution pre-filtered **Gather Bokeh** renders in `81.9–375.7 ms` and **Occlusion-Aware Layered** in `223.6–885.3 ms` on CPU.
   - The full system is self-contained and reproducible via `Source_Code/run_app.py` (ApertureLab Web Studio), `Source_Code/tools/run_experiments.py` (5-experiment evaluation suite), and `Source_Code/tools/record_demo.py` (`Demo.mp4`).
