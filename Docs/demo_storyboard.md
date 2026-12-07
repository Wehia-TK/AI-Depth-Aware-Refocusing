# Topic 07 — Demonstration Video Storyboard & Live Discussion Guide

- **Deliverable:** `Demo.mp4` (repository root)
- **Generator Script:** `Source_Code/tools/record_demo.py`
- **Target Specification:** `1280×720` (720p HD), `30.00 fps`, `100.00 seconds` (`3000 frames`, strictly within the 60–180 s course guideline), H.264 (`yuv420p`, `+faststart`), compact size `< 6 MB` (`< 25 MB` budget).

---

## 1. Exact Regeneration Command

From the repository root (`d:\12th Project - Multimedia`):

```powershell
# Default: generates Demo.mp4 (1280x720, 30 fps, 100s, H.264 via ffmpeg if available)
.\.venv\Scripts\python.exe Source_Code/tools/record_demo.py

# Optional flags:
.\.venv\Scripts\python.exe Source_Code/tools/record_demo.py --output Demo.mp4 --fps 30
.\.venv\Scripts\python.exe Source_Code/tools/record_demo.py --no-ffmpeg  # OpenCV mp4v only
```

> **Performance Note:** On a CPU-only machine (`device="cpu"`), `Depth-Anything-V2-Small-hf` runs once per scene (cached automatically) and keyframes are pre-rendered at 9–11 focus/aperture steps before smooth 30 fps temporal interpolation, completing the entire 100-second video in ~1.5–2 minutes.

---

## 2. Scene-by-Scene Storyboard (`Demo.mp4`)

| Act | Timecode | Duration | Scene / Asset | Visual Elements & Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Act 1** | `0:00–0:12` | 12.0 s | Dark-Studio Title Card | Project title (*AI-Assisted Depth-Aware Image Refocusing*), animated virtual iris diaphragm, and 3-stage optical pipeline flow (**Depth Anything V2 Small** → **RGB-Guided Refinement & Signed CoC** → **Occlusion-Aware Layered Bokeh**). |
| **Act 2A** | `0:12–0:24` | 12.0 s | `real_04_perspective_motorcycle.jpg` | Interactive click-to-focus rack sweep (**Near** handlebars `d=0.88` → **Mid** bike frame `d=0.50` → **Far** workshop wall `d=0.14`) with animated pulsing reticle crosshair, synced **Refined Depth Map (Inferno)** inset, live **Signed CoC Map** (Blue=BG, White=In-Focus, Red=FG), and focal-plane tracker bar. |
| **Act 2B** | `0:24–0:36` | 12.0 s | `real_02_tabletop_coffee.jpg` | Multi-depth tabletop click-to-focus rack sweep (**Near** cup rim `d=0.88` → **Mid** saucer `d=0.50` → **Far** background tabletop `d=0.24`), demonstrating curved rim separation and real-time CoC zero-crossing shift. |
| **Act 3A** | `0:36–0:46` | 10.0 s | `syn_02_bokeh_lights` | Programmable thin-lens aperture sweep from **`f/11`** (deep DoF) to **`f/1.4`** (shallow DoF) with foreground silhouette locked at `d=0.88`, animated 6-blade lens diaphragm diagram, and **2.5× Specular Bokeh Magnifier** showing point lights blooming into luminous bokeh discs. |
| **Act 3B** | `0:46–0:56` | 10.0 s | `syn_02_bokeh_lights` | Side-by-side 3-panel + **3× Specular Highlight Crop** comparison of **Circular Disk PSF**, **6-Blade Hexagonal PSF**, and **Gaussian PSF (Baseline)** at `f/1.4` (`highlight_boost=1.5`). |
| **Act 4A-1** | `0:56–1:02` | 6.0 s | `syn_01_layered_cards` | Animated split-screen wipe + **3× Boundary Loupe** comparing **Uniform Blur** (destroys subject sharpness) vs. **Proposed Occlusion-Aware Layered Bokeh** (razor-sharp foreground `d=0.92`, smoothly blurred background `d=0.12`). |
| **Act 4A-2** | `1:02–1:14` | 12.0 s | `syn_01_layered_cards` | Animated split-screen wipe + **3× Boundary Loupe** anchored on the high-contrast `d=0.92 \| d=0.12` discontinuity (`x=552, y=240`) comparing **Naive Depth Blur** (visible red/white foreground color bleeding halo into blue background) vs. **Proposed Occlusion-Aware Layered Bokeh** (crisp halo-free silhouette). |
| **Act 4B** | `1:14–1:24` | 10.0 s | `real_03_fine_edges_chelsea.jpg` | Split-screen wipe + **3× Depth Edge Loupe** comparing **RGB-Guided Filter OFF (Raw Depth)** vs. **RGB-Guided Filter ON (`r=8, eps=1e-3`)**, showing how He et al.'s guided filter snaps soft neural depth edges onto fine cat fur and ear silhouettes. |
| **Act 5** | `1:24–1:40` | 16.0 s | ApertureLab Studio Summary | Overview of the interactive FastAPI + Canvas Web Studio (`Click-to-Focus`, `Split Comparator`, `2×2 Method Grid`, `3× Loupe`, `Optical Maps`, `PNG Export`), exact reproducible CLI commands (`server.py`, `run_benchmark.py`, `record_demo.py`, `pytest`), and clean closing fade-out. |

---

## 3. Instructor Discussion & Live Q&A Talking Points (Section 09)

Use these concise talking points during the live presentation and instructor Q&A:

1. **Why monocular depth alone is not enough for realistic refocusing (`0:00–0:12`, `1:14–1:24`):**
   - Foundation monocular depth models (like Depth Anything V2 Small) output smooth relative disparity maps whose boundaries slightly lag behind fine RGB edges (fur, whiskers, hair).
   - Applying an edge-preserving **RGB-Guided Filter** (He et al., `radius=8, eps=1e-3`) transfers high-frequency RGB luminance boundaries onto the disparity map in milliseconds on CPU, preventing foreground objects from getting partially blurred at their silhouettes.

2. **How the thin-lens Circle of Confusion (CoC) model works (`0:12–0:46`):**
   - We compute a **signed CoC radius** per pixel: $r(x) = \operatorname{clip}\!\big(A \cdot \operatorname{deadzone}(d(x) - d_f,\; \tau),\; -R_{\max},\; +R_{\max}\big)$.
   - Keeping the sign is critical: $r > 0$ (red in the CoC map) marks out-of-focus **foreground** occluders that must bleed softly *over* the background, $r = 0$ (white) is the sharp **focal plane**, and $r < 0$ (blue) marks out-of-focus **background** that must stay strictly *behind* sharp foreground silhouettes.

3. **Why Naive Depth Blur fails at occlusion boundaries and how Layered Compositing fixes it (`0:56–1:14`):**
   - Naive per-pixel variable blur gathers colors from neighboring pixels across depth discontinuities regardless of whether those neighbors belong to the foreground or background — creating the bright color-bleeding halo visible in the 3× loupe on `syn_01_layered_cards`.
   - Our **Occlusion-Aware Layered Renderer** partitions the scene into ordered depth layers, blurs each layer's premultiplied color and matte `(color * mask, mask)` with its physical PSF (`disk`, `hexagon`, or `gaussian`), and composites layers **front-to-back** using standard Porter-Duff alpha over. Because background layers are normalized by their own unoccluded alpha and composited *behind* the crisp foreground matte, foreground color never leaks into the background.

4. **Physical Bokeh PSF & Specular Highlight Preservation (`0:36–0:56`):**
   - Standard Gaussian blur produces soft, washed-out highlights that do not resemble real camera optics.
   - Convolving with a normalized **Circular Disk** or **6-Blade Hexagonal** aperture kernel (optionally combined with non-linear specular highlight boosting before blur and inverse tone compression after blur) reproduces crisp bokeh discs and polygonal iris highlights on bright point lights (`syn_02_bokeh_lights`).

5. **Interactive Performance & Reproducibility (`1:24–1:40`):**
   - Depth estimation runs **once per image** and is cached in memory/disk; subsequent click-to-focus, aperture, and bokeh-shape updates only re-run the lightweight NumPy/OpenCV optics + layered renderer (~370–600 ms on CPU at 640px).
   - The full system is self-contained and reproducible via `Source_Code/app/server.py` (ApertureLab Web Studio), `Source_Code/eval/run_benchmark.py` (8-scene quantitative evaluation), and `Source_Code/tools/record_demo.py` (`Demo.mp4`).
