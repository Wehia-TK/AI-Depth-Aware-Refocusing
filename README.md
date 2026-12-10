# AI-Assisted Depth-Aware Image Refocusing (Topic 07 — v2.0.0)

**Student:** Yehia Tarek Khedr  
**Student ID:** 22001797  
**Repository:** https://github.com/YehiaTarekKhedr/AI-Depth-Aware-Refocusing  

**Course:** Multimedia & Virtual Reality — 12th Mini Project (Academic Year 2026–2027)  
**Instructor:** Prof. Omar Fahmy  
**Track:** Track B — Perception-Aware Rendering  

An end-to-end, CPU-reproducible computational photography system for **post-capture image refocusing** from a single RGB photograph. The pipeline estimates monocular scene disparity with **Depth Anything V2** (**Base** high-detail default + switchable **Small** fast mode), aligns depth edges to RGB silhouettes using a fast **$O(N)$ RGB-Guided Filter** (He et al.), optionally locks whole angled 3D subjects via a **Hybrid Mask R-CNN + SlimSAM AI Subject Focus Lock** with full-resolution RGB silhouette matting and a **depth-gated enclosed-gap hole punch** (blurring background visible through handlebars, forks, spokes, and limbs), computes a physically motivated **signed Circle of Confusion (CoC)** map in disparity space, and synthesizes shallow depth-of-field via a **Unified Occlusion-Aware Layered Bokeh Compositor** (with additive foreground coverage and cliff-crossing speckle suppression) and a **Half-Resolution Pre-Filtered Gather Bokeh Renderer** (Jimenez, SIGGRAPH 2014), benchmarked against **Uniform Blur** and **Naive Depth Blur** baselines.

> **Note:** For the mathematical formulation, literature review, and experimental analysis, see [`Paper/Paper.pdf`](Paper/Paper.pdf) (4-page IEEE report compiled from [`Paper/main.tex`](Paper/main.tex) / [`Paper/ieee_paper.html`](Paper/ieee_paper.html)). This `README.md` focuses strictly on **practical installation, execution, reproduction, and attribution**.

---

## 1. Repository Structure

```text
.
├── Assets/                          # 3 synthetic GT scenes + 5 curated real photographs
│   ├── real/                        # Real-world photographs (5 scenes, 486 KB)
│   ├── synthetic/                   # Deterministic multi-plane GT scenes + analytical GT DoF
│   ├── dataset_index.json           # Machine-readable dataset metadata & SHA-256 checksums
│   └── MANIFEST.md                  # Asset provenance, licenses, and verification commands
├── Docs/                            # Architecture plan, demo storyboard & submission checklist
│   ├── MASTER_PLAN.md               # System architecture & shared contracts
│   ├── demo_storyboard.md           # Scene-by-scene Demo.mp4 guide & Q&A talking points
│   └── submission_checklist.md      # Section 05–09 QA checklist & GitFlow release guide
├── Paper/                           # 4-page IEEE two-column scientific report (LaTeX + HTML + PDF)
├── Results/                         # Reproducible quantitative tables & 300-DPI figures
│   ├── tables/                      # metrics_all.csv, summary_by_method.csv, ablation, subject_lock, runtime, LaTeX
│   ├── figures/                     # 9 publication-ready 300-DPI comparison, ablation & subject-lock figures
│   ├── experiment_manifest.json     # Environment, seed, hardware & aggregated metrics manifest
│   └── README.md                    # Summary of generated tables and figures
├── Source_Code/                     # Complete Python package, web studio, CLI, tools & tests
│   ├── refocus/                     # Core library: depth/, optics/ (refinement, coc, subject), renderers/, pipeline.py
│   ├── evaluation/                  # Quantitative metrics, benchmark runner & plotting utilities
│   ├── app/                         # ApertureLab interactive FastAPI + HTML5 Canvas web studio
│   ├── tools/                       # Dataset generators, experiment runner, demo recorder & packager
│   ├── tests/                       # Isolated offline pytest suites (11 test modules, 168 passing tests)
│   ├── cli.py                       # Command-line single-image refocus & multi-method comparator
│   ├── run_app.py                   # Interactive web studio launcher
│   ├── pyproject.toml               # pytest & ruff configuration
│   └── requirements.txt             # Python dependency specifications
├── Demo.mp4                         # 112-second 720p H.264 working system demonstration (6.40 MB)
├── CONTRIBUTING.md                  # GitFlow branching & Conventional Commits workflow
└── README.md                        # This reproducibility guide
```

> **Submission archive layout:** `22001797_AI_Depth_Refocusing.zip` contains exactly the six Section 08 deliverables (`Paper.pdf`, `Source_Code/`, `README.md`, `Assets/`, `Results/`, `Demo.mp4`). In the archive, the report sits at the root as `Paper.pdf`; the report sources (`Paper/main.tex`, `Paper/ieee_paper.html`, `Paper/references.bib`, `Paper/build_pdf.py`), `Docs/`, and `Tickets/` are kept in the [GitHub repository](https://github.com/YehiaTarekKhedr/AI-Depth-Aware-Refocusing) only, so the Section 3.6 rebuild command applies to a repository checkout. To keep the archive under the 20 MB upload limit, `Results/figures/` images larger than 1 MB are stored in the archive as quality-92 JPEG copies (`.jpg`); the full-resolution PNGs are in the repository.

---

## 2. Prerequisites & Verified Environment

- **Operating System:** Windows 10/11 (PowerShell commands shown below; Linux/macOS equivalent using `python3 -m venv .venv` and `source .venv/bin/activate`).
- **Python:** **Python 3.12** (verified on `Python 3.12.6`; `pyproject.toml` supports `>=3.11,<3.14`).
- **Hardware:** **CPU-only — no GPU required.** All experiments, interactive studio rendering, hybrid AI subject lock, and demo generation were verified on CPU (`device="cpu"`).
- **Disk Space:** ~1.2 GB for the Python virtual environment (CPU PyTorch + dependencies) plus cached weights downloaded automatically on first non-mock run (`Depth-Anything-V2-Base-hf` ~390 MB, `Depth-Anything-V2-Small-hf` ~100 MB, TorchVision `Mask R-CNN` ~170 MB, and `Zigeng/SlimSAM-uniform-50` ~35 MB).
- **Optional:** `ffmpeg` on `PATH` for H.264 (`yuv420p`) encoding in `record_demo.py` (gracefully falls back to OpenCV `mp4v` with `--no-ffmpeg`).

### Installation (Windows PowerShell, CPU-Only)

```powershell
# 1. Create and activate a clean Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip
python -m pip install --upgrade pip

# 3. Install CPU-only PyTorch first (avoids downloading multi-GB CUDA wheels)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. Install remaining project dependencies
pip install -r Source_Code/requirements.txt
```

### Verified Dependency Versions

The full experimental suite (`Results/`) and test suite were verified with the following exact package versions in `.venv`:

| Package | Requirement (`requirements.txt`) | Verified Version |
| :--- | :--- | :--- |
| `python` | `>=3.11,<3.14` | `3.12.6` |
| `numpy` | `>=1.26.0,<3.0.0` | `2.5.4` |
| `scipy` | `>=1.12.0` | `1.18.1` |
| `opencv-python` | `>=4.9.0` | `5.1.0` |
| `Pillow` | `>=10.2.0` | `13.0.0` |
| `scikit-image` | `>=0.22.0` | `0.26.0` |
| `torch` | `>=2.2.0` (CPU wheel) | `2.15.0+cpu` |
| `torchvision` | `>=0.17.0` (CPU wheel) | `0.29.2+cpu` |
| `transformers` | `>=4.44.0` | `5.26.0` |
| `fastapi` | `>=0.111.0` | `0.165.2` |
| `uvicorn[standard]` | `>=0.30.0` | `0.55.0` |
| `matplotlib` | `>=3.8.0` | `3.11.2` |
| `pytest` | `>=8.0.0` | `9.2.0` |
| `httpx` | `>=0.27.0` | `0.29.0` |

---

## 3. Exact Execution & Reproduction Commands

All commands below assume the repository root (`d:\12th Project - Multimedia`) as the current working directory.

### 3.1 Launch the Interactive Click-to-Focus Web Studio (`ApertureLab`)

```powershell
# Default: Depth Anything V2 Base (High Detail) + Hybrid AI Subject Lock on CPU
.\.venv\Scripts\python.exe Source_Code/run_app.py

# Fast mode: start directly with Depth Anything V2 Small (~2.5x faster cold depth)
.\.venv\Scripts\python.exe Source_Code/run_app.py --host 127.0.0.1 --port 8000 --model v2-small --device cpu

# Offline smoke-test mode (no HuggingFace model download required)
.\.venv\Scripts\python.exe Source_Code/run_app.py --mock-depth
```

Open `http://127.0.0.1:8000` in any modern browser to upload an image (or select a bundled sample scene), click any object to refocus with **AI Subject Focus Lock**, switch live between **Depth Anything V2 Base (High Detail)** and **Small (Fast)** via the `Depth Model` selector (`POST /api/model`), adjust aperture / bokeh shape / RGB-guided refinement, inspect the split-screen comparator, 2×2 method grid, 3× boundary loupe, and `Maps` views (`Refined Depth`, `Raw Depth`, `Signed CoC`, and cyan `Subject Mask`), and export PNG results.

### 3.2 Run CLI Single-Image Refocusing & Method Comparison

```powershell
# Single-image click-to-focus with Hybrid AI Subject Lock + depth/CoC/subject mask maps
.\.venv\Scripts\python.exe Source_Code/cli.py refocus `
    --input Assets/real/real_04_perspective_motorcycle.jpg `
    --output out/moto_locked.png `
    --focus-point 390 290 --subject-lock --aperture 1.0 --shape disk `
    --method occlusion_layered --save-maps

# Single-image refocus by normalized depth with hexagonal bokeh & specular highlight boost
.\.venv\Scripts\python.exe Source_Code/cli.py refocus `
    --input Assets/real/real_02_tabletop_coffee.jpg `
    --output out/coffee_refocused.png `
    --focus-depth 0.85 --aperture 1.2 --shape hexagon --highlight-boost 1.0 `
    --method occlusion_layered --save-maps

# Compare all 4 renderers on the same image (depth estimated once and reused)
.\.venv\Scripts\python.exe Source_Code/cli.py compare `
    --input Assets/synthetic/syn_01_layered_cards/image.png `
    --output-dir out/compare_cards `
    --focus-depth 0.92 --aperture 1.0 `
    --methods uniform naive_depth occlusion_layered gather_bokeh --save-maps

# Offline CLI smoke test using deterministic mock depth (no model download)
.\.venv\Scripts\python.exe Source_Code/cli.py refocus `
    --input Assets/synthetic/syn_01_layered_cards/image.png `
    --output out/smoke.png --mock-depth
```

### 3.3 Regenerate Synthetic Ground-Truth Scenes & Verify Real Assets

```powershell
# Regenerate all 3 deterministic synthetic multi-plane GT scenes (Assets/synthetic/)
.\.venv\Scripts\python.exe Source_Code/tools/generate_synthetic_scenes.py

# Populate/rebuild real-world photography set, dataset_index.json, and Assets/MANIFEST.md
.\.venv\Scripts\python.exe Source_Code/tools/fetch_real_assets.py

# Offline SHA-256 integrity verification of all bundled assets
.\.venv\Scripts\python.exe Source_Code/tools/fetch_real_assets.py --verify
```

### 3.4 Reproduce All Quantitative Experiments & 300-DPI Figures (`Results/`)

```powershell
# Runs all 5 experiments on CPU (8 scenes x 2 focus presets x 4 methods, guided-filter
# ablation on 5 real scenes, visual figures, median-of-3 CPU runtime scaling for v2-base
# & v2-small, and Hybrid AI Subject Focus Lock evaluation)
.\.venv\Scripts\python.exe Source_Code/tools/run_experiments.py
```

This regenerates every CSV/Markdown/LaTeX table in `Results/tables/`, all 9 300-DPI figures in `Results/figures/`, and `Results/experiment_manifest.json` (~150 s on CPU with cached depth weights).

### 3.5 Regenerate the 112-Second Demonstration Video (`Demo.mp4`)

```powershell
# Default: 1280x720, 30 fps, 112s H.264 (uses ffmpeg if available, else OpenCV mp4v)
.\.venv\Scripts\python.exe Source_Code/tools/record_demo.py --output Demo.mp4 --fps 30

# Force OpenCV mp4v encoding without ffmpeg
.\.venv\Scripts\python.exe Source_Code/tools/record_demo.py --no-ffmpeg
```

### 3.6 Rebuild the 4-Page IEEE Report (`Paper/Paper.pdf`)

```powershell
# Compiles Paper/ieee_paper.html -> Paper/Paper.pdf via headless Chrome/Edge & verifies 3-4 pages
# (Paper/main.tex + Paper/references.bib are kept 100% synced for Overleaf / pdflatex)
.\.venv\Scripts\python.exe Paper/build_pdf.py
```

### 3.7 Run the Automated Test Suite (`pytest`)

```powershell
# Run the full offline unit & integration test suite (168 passed, 1 network test skipped)
.\.venv\Scripts\python.exe -m pytest Source_Code/tests -q
```

### 3.8 Build & Validate the Section 08 Submission Archive

```powershell
# Dry-run compliance check (verifies all 6 top-level deliverables without writing a zip)
.\.venv\Scripts\python.exe Source_Code/tools/package_submission.py `
    --student-id 22001797 --project-title AI_Depth_Refocusing --dry-run

# Assemble and CRC-validate dist/22001797_AI_Depth_Refocusing.zip
.\.venv\Scripts\python.exe Source_Code/tools/package_submission.py `
    --student-id 22001797 --project-title AI_Depth_Refocusing --output-dir dist
```

---

## 4. External Components, Licenses, AI Usage Disclosure & Known Limitations

### 4.1 External Pretrained Models, Libraries & Dataset Licenses

| Component | Source / Author | License | Usage in This Project |
| :--- | :--- | :--- | :--- |
| **Depth Anything V2 Base & Small** (`depth-anything/Depth-Anything-V2-{Base,Small}-hf`) | Depth Anything V2 Authors (Yang et al., NeurIPS 2024) | Apache-2.0 | Pretrained monocular relative disparity estimators wrapped by `DepthAnythingV2Estimator` with SHA-256 disk/memory caching. |
| **Mask R-CNN (`maskrcnn_resnet50_fpn`)** | TorchVision / He et al. (ICCV 2017) | BSD-3-Clause | Pretrained instance detector providing whole-object proposals for Hybrid AI Subject Focus Lock. |
| **SlimSAM (`Zigeng/SlimSAM-uniform-50`)** | Chen et al. (NeurIPS 2024) / SAM (Kirillov et al., ICCV 2023) | Apache-2.0 | Lightweight promptable mask decoder refining clicked/boxed object silhouettes and open-vocabulary non-COCO subjects on CPU. |
| **PyTorch & TorchVision** | PyTorch Foundation / Meta | BSD-3-Clause | CPU tensor execution backend for depth and segmentation inference. |
| **HuggingFace Transformers** | Hugging Face, Inc. | Apache-2.0 | Model loading (`AutoImageProcessor`, `AutoModelForDepthEstimation`, `SamProcessor`, `SamModel`). |
| **OpenCV (`opencv-python`)** | OpenCV Team | Apache-2.0 | Image I/O, batched box filters for RGB-guided filtering, PSF convolution, SIMD `cv2.remap`, and video encoding. |
| **NumPy / SciPy / scikit-image / Matplotlib** | Scientific Python Community | BSD-3-Clause / PSF-compatible | Vectorized optical computations, SSIM/PSNR evaluation, 300-DPI plotting, and bundled real test images. |
| **FastAPI & Uvicorn** | Sebastián Ramírez / Encode | MIT / BSD-3-Clause | REST API and ASGI server for the interactive click-to-focus web studio. |
| **Real Test Images (`Assets/real/`)** | NASA (`astronaut`, `rocket`); Rachel Michetti (`coffee`); Stefan van der Walt (`chelsea`); Daniel Scharstein et al., Middlebury Stereo 2014 (`stereo_motorcycle`) — all via `scikit-image` | Public Domain (NASA) / CC0-1.0 / CC-BY-4.0 | Real-world evaluation & interactive demo scenes (full checksums and citations in [`Assets/MANIFEST.md`](Assets/MANIFEST.md)). |

### 4.2 AI Usage Disclosure (Section 07)

In accordance with the course academic integrity guidelines (Section 07):

- **Pretrained Neural Components:** Monocular disparity estimation uses pretrained **Depth Anything V2** (`Base` and `Small`, Apache-2.0), and optional AI Subject Focus Lock uses frozen pretrained TorchVision **Mask R-CNN** (BSD-3-Clause) and **SlimSAM** (`Zigeng/SlimSAM-uniform-50`, Apache-2.0); no neural network weights were trained from scratch.
- **AI-Assisted Development Disclosure:** AI coding assistants, including Anthropic's **Claude Code**, were used throughout development to generate and refactor source code, draft unit tests, structure the ticket-based workflow, and format documentation and the report. A final AI-assisted review pass (Claude Code) fixed defects in the web server (request concurrency, upload handling), the frontend (stale-response races), image I/O, the CLI, and Subject Lock near-miss clicks; revised the no-reference evaluation metrics so that analytical ground-truth DoF scores ideally (see `Results/README.md`); added the regression tests in `Source_Code/tests/test_review_regressions.py`; and updated the report and README to the regenerated results. The author directed the system design and the choice of methods, reviewed and verified all AI-generated code, ran every experiment on local CPU hardware, and is responsible for all submitted work and reported results.
- **Individual Technical Contributions:** Beyond invoking pretrained perception models, the core technical work implemented in `Source_Code/` comprises:
  1. **Disparity-Linear Signed Thin-Lens CoC Engine** (`Source_Code/refocus/optics/coc.py`): computes signed foreground/background blur radii directly in normalized disparity space with an explicit focal-plane dead-zone and $f$-stop mapping.
  2. **Fast $O(N)$ RGB-Guided Depth-Edge Refiner** (`Source_Code/refocus/optics/refinement.py`): implements an analytical $3\times 3$ covariance RGB-guided filter (He et al.) with batched multi-channel box filters and Fast Guided Filter coefficient subsampling (`+5.0%` in-focus sharpness ratio and `+0.8%` in-focus SSIM on real scenes with `v2-base`, at a small `+12%` boundary-bleeding cost reported in the ablation).
  3. **Hybrid AI Subject-Aware Focus Lock with Depth-Gated Hole Punch** (`Source_Code/refocus/optics/subject.py`): combines Mask R-CNN proposals, SlimSAM pixel-crisp prompt refinement (with open-vocabulary fallback), full-resolution RGB silhouette matting, held-accessory merging, and a depth-gated enclosed-gap hole punch that keeps angled 3D subjects tack-sharp (`99.7%` sharpness / `+36.66 dB` on `motorcycle`; `97.2%` / `+28.88 dB` on `coffee cup`) while still blurring background visible through handlebars, forks, and spokes (`96.0%` background blur reduction).
  4. **Boundary-Preserving Occlusion-Aware Bokeh Renderers** (`Source_Code/refocus/renderers/occlusion_bokeh.py`, `kernels.py`): implements a unified tent-stratified back-to-front layered compositor with additive foreground coverage, smooth disocclusion extrapolation, cliff-crossing anti-speckle guard, and Gaussian/Disk/Hexagon PSFs + specular highlight boost (`43.08 dB / 0.9894 SSIM`, `+8.27 dB` over Naive Depth Blur), alongside a half-resolution pre-filtered 36-sample Vogel-spiral `GatherBokehRenderer` (`139.1 ms` average render time, `2.4×` faster than layered compositing).
  5. **Deterministic Benchmark, Evaluation Harness & Interactive Studio** (`Source_Code/tools/`, `Source_Code/evaluation/`, `Source_Code/app/`): provides analytical synthetic GT DoF references, boundary-bleeding & halo-gradient metrics, live Depth Model switching (`v2-base` / `v2-small`), split-screen comparison, `Subject Mask` inspection, and 3× boundary loupe.
- **Data Authenticity:** Every quantitative result in `Results/tables/` and `Results/figures/` was authentically generated on CPU by executing `Source_Code/tools/run_experiments.py` (logged with commit hash, environment versions, and timestamps in `Results/experiment_manifest.json`).

### 4.3 Known Limitations

1. **Relative Disparity vs. Metric Depth:** Depth Anything V2 predicts affine-invariant relative disparity normalized to `[0, 1]` rather than calibrated metric meters; therefore, simulated `f`-stop values map monotonically to relative aperture scale rather than calibrated physical lens focal lengths.
2. **Single-Layer Depth & Semi-Transparent Occluders:** Monocular depth maps assign a single depth value per pixel and cannot represent multi-layered transparency (e.g., glass windows, reflections, or sub-pixel hair/whiskers over distant backgrounds), which can produce mild matting softness on semi-transparent boundaries.
3. **CPU Latency at High Resolutions:** Cold `v2-base` inference runs in `1.09–2.70 s` (`v2-small`: `0.37–1.09 s`), cached depth lookups run in `27.5–122.2 ms`, and interactive rendering runs in `79.2–316.4 ms` (`gather_bokeh`) or `210.3–838.2 ms` (`occlusion_layered`) across `480×320` to `960×640`; multi-megapixel uploads are automatically clamped via `--max-side` in the studio.
4. **Disocclusion Hallucination & Simplified Thin-Lens Optics:** Normalized Gaussian disocclusion fill smoothly extrapolates occluded backgrounds behind blurred foreground edges without hallucinating unseen textures, and the thin-lens PSF model does not simulate longitudinal chromatic aberration or cat's-eye mechanical vignetting.
