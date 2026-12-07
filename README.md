# AI-Assisted Depth-Aware Image Refocusing (Topic 07)

**Course:** Multimedia & Virtual Reality — 12th Mini Project (Academic Year 2026–2027)  
**Instructor:** Prof. Omar Fahmy  
**Track:** Track B — Perception-Aware Rendering  

An end-to-end, reproducible computational photography prototype for **post-capture image refocusing** from a single RGB photograph. The pipeline estimates monocular scene disparity with **Depth Anything V2 Small**, aligns coarse depth edges to RGB silhouettes using an **$O(N)$ RGB-Guided Filter** (He et al.), computes a physically motivated **signed Circle of Confusion (CoC)** map in disparity space, and synthesizes shallow depth-of-field via an **Occlusion-Aware Layered Bokeh Compositor** and a **Vectorized Depth-Aware Gather Bokeh Renderer**, benchmarked against **Uniform Blur** and **Naive Depth Blur** baselines.

> **Note:** For the mathematical formulation, literature review, and experimental analysis, see `Paper/Paper.pdf` (compiled from `Paper/main.tex`). This `README.md` focuses strictly on **practical installation, execution, reproduction, and attribution**.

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
├── Paper/                           # 3–4 page IEEE two-column scientific report (LaTeX + PDF)
├── Results/                         # Reproducible quantitative tables & 300-DPI figures
│   ├── tables/                      # metrics_all.csv, summary_by_method.csv, ablation, runtime, LaTeX
│   ├── figures/                     # 8 publication-ready 300-DPI comparison & ablation figures
│   ├── experiment_manifest.json     # Environment, seed, hardware & aggregated metrics manifest
│   └── README.md                    # Summary of generated tables and figures
├── Source_Code/                     # Complete Python package, web studio, CLI, tools & tests
│   ├── refocus/                     # Core library: depth/, optics/, renderers/, pipeline.py, types.py
│   ├── evaluation/                  # Quantitative metrics, benchmark runner & plotting utilities
│   ├── app/                         # ApertureLab interactive FastAPI + HTML5 Canvas web studio
│   ├── tools/                       # Dataset generators, experiment runner, demo recorder & packager
│   ├── tests/                       # Isolated offline pytest suites (9 test modules)
│   ├── cli.py                       # Command-line single-image refocus & multi-method comparator
│   ├── run_app.py                   # Interactive web studio launcher
│   ├── pyproject.toml               # pytest & ruff configuration
│   └── requirements.txt             # Python dependency specifications
├── Demo.mp4                         # 100-second 720p H.264 working system demonstration
├── CONTRIBUTING.md                  # GitFlow branching & Conventional Commits workflow
└── README.md                        # This reproducibility guide
```

---

## 2. Prerequisites & Verified Environment

- **Operating System:** Windows 10/11 (PowerShell commands shown below; Linux/macOS equivalent using `python3 -m venv .venv` and `source .venv/bin/activate`).
- **Python:** **Python 3.12** (verified on `Python 3.12.6`; `pyproject.toml` supports `>=3.11,<3.14`).
- **Hardware:** **CPU-only — no GPU required.** All experiments, interactive studio rendering, and demo generation were verified on CPU (`device="cpu"`).
- **Disk Space:** ~1.2 GB total for the Python virtual environment (CPU PyTorch + dependencies) plus ~100 MB for the cached HuggingFace `depth-anything/Depth-Anything-V2-Small-hf` weights (downloaded automatically on first non-mock run).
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
# Launch with Depth Anything V2 Small on CPU (opens at http://127.0.0.1:8000)
.\.venv\Scripts\python.exe Source_Code/run_app.py --host 127.0.0.1 --port 8000 --model v2-small --device cpu

# Offline smoke-test mode (no HuggingFace model download required)
.\.venv\Scripts\python.exe Source_Code/run_app.py --mock-depth
```

Open `http://127.0.0.1:8000` in any modern browser to upload an image (or select a bundled sample scene), click anywhere on the canvas to refocus, adjust aperture / bokeh shape / RGB-guided refinement, inspect the split-screen comparator, 2×2 method grid, 3× boundary loupe, and optical depth/CoC maps, and export PNG results.

### 3.2 Run CLI Single-Image Refocusing & Method Comparison

```powershell
# Single-image refocus with Occlusion-Aware Layered Bokeh + depth/CoC maps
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
# Runs all 4 experiments on CPU (8 scenes x 2 focus presets x 4 methods, guided-filter
# ablation on 5 real scenes, qualitative grids, and 3-resolution CPU runtime profiling)
.\.venv\Scripts\python.exe Source_Code/tools/run_experiments.py
```

This regenerates every CSV/Markdown/LaTeX table in `Results/tables/`, all 8 300-DPI figures in `Results/figures/`, and `Results/experiment_manifest.json` (~71 s total on CPU with cached depth weights).

### 3.5 Regenerate the 100-Second Demonstration Video (`Demo.mp4`)

```powershell
# Default: 1280x720, 30 fps, 100s H.264 (uses ffmpeg if available, else OpenCV mp4v)
.\.venv\Scripts\python.exe Source_Code/tools/record_demo.py --output Demo.mp4 --fps 30

# Force OpenCV mp4v encoding without ffmpeg
.\.venv\Scripts\python.exe Source_Code/tools/record_demo.py --no-ffmpeg
```

### 3.6 Run the Automated Test Suite (`pytest`)

```powershell
# Run the full offline unit & integration test suite (no GPU or network required)
.\.venv\Scripts\python.exe -m pytest Source_Code/tests
```

### 3.7 Build & Validate the Section 08 Submission Archive

```powershell
# Dry-run compliance check (verifies all 6 top-level deliverables without writing a zip)
.\.venv\Scripts\python.exe Source_Code/tools/package_submission.py `
    --student-id <YOUR_STUDENT_ID> --project-title AI_Depth_Refocusing --dry-run

# Assemble and CRC-validate dist/<YOUR_STUDENT_ID>_AI_Depth_Refocusing.zip
.\.venv\Scripts\python.exe Source_Code/tools/package_submission.py `
    --student-id <YOUR_STUDENT_ID> --project-title AI_Depth_Refocusing --output-dir dist
```

---

## 4. External Components, Licenses, AI Usage Disclosure & Known Limitations

### 4.1 External Pretrained Models, Libraries & Dataset Licenses

| Component | Source / Author | License | Usage in This Project |
| :--- | :--- | :--- | :--- |
| **Depth Anything V2 Small** (`depth-anything/Depth-Anything-V2-Small-hf`) | ByteDance / Depth Anything V2 Authors (Yang et al., 2024) | Apache-2.0 | Pretrained monocular relative disparity estimator wrapped by `DepthAnythingV2Estimator` with disk/memory caching. |
| **PyTorch & TorchVision** | PyTorch Foundation / Meta | BSD-3-Clause | CPU tensor execution backend for Depth Anything V2 inference. |
| **HuggingFace Transformers** | Hugging Face, Inc. | Apache-2.0 | Model loading (`AutoImageProcessor`, `AutoModelForDepthEstimation`). |
| **OpenCV (`opencv-python`)** | OpenCV Team | Apache-2.0 | Image I/O, box-filter primitives for RGB-guided filtering, PSF convolution, and video frame encoding. |
| **NumPy / SciPy / scikit-image / Matplotlib** | Scientific Python Community | BSD-3-Clause / PSF-compatible | Vectorized optical computations, SSIM/PSNR evaluation, figure plotting, and bundled real test images. |
| **FastAPI & Uvicorn** | Sebastián Ramírez / Encode | MIT / BSD-3-Clause | REST API and ASGI server for the interactive click-to-focus web studio. |
| **Real Test Images (`Assets/real/`)** | NASA (`astronaut`, `rocket`); Rachel Michetti (`coffee`); Stefan van der Walt (`chelsea`); Daniel Scharstein et al., Middlebury Stereo 2014 (`stereo_motorcycle`) — all via `scikit-image` | Public Domain (NASA) / CC0-1.0 / CC-BY-4.0 | Real-world evaluation & interactive demo scenes (full checksums and citations in [`Assets/MANIFEST.md`](Assets/MANIFEST.md)). |

### 4.2 AI Usage Disclosure (Section 07)

In accordance with the course academic integrity guidelines (Section 07):

- **Pretrained Neural Component:** Monocular disparity estimation uses the pretrained **Depth Anything V2 Small** model (`depth-anything/Depth-Anything-V2-Small-hf`, Apache-2.0) strictly as an input depth-estimation module; no depth network weights were trained from scratch.
- **AI-Assisted Development Disclosure:** AI coding assistants were used to accelerate boilerplate scaffolding, test-case drafting, documentation formatting, and workflow structuring. All algorithmic design choices, optical equations, implementation logic, test verification, and experimental validation were reviewed, executed, and verified directly in this repository.
- **Individual Technical Contributions:** Beyond invoking a pretrained depth estimator, the core technical work implemented in `Source_Code/` comprises:
  1. **Disparity-Linear Signed Thin-Lens CoC Engine** (`Source_Code/refocus/optics/coc.py`): computes signed foreground/background blur radii directly in normalized disparity space with an explicit focal-plane dead-zone.
  2. **RGB-Guided Depth-Edge Refiner** (`Source_Code/refocus/optics/guided_filter.py`): implements a fast $O(N)$ RGB-guided filter (He et al.) to align soft neural depth discontinuities to crisp RGB silhouettes, quantitatively verified via controlled ablation (`−29.5%` halo gradient error on real photos).
  3. **Boundary-Preserving Occlusion-Aware Bokeh Renderers** (`Source_Code/refocus/renderers/occlusion_bokeh.py`, `kernels.py`): implements both a front-to-back premultiplied-alpha layered compositor with customizable Gaussian, Circular Disk, and Hexagonal aperture PSFs + specular highlight boost, and a vectorized depth-gated gather bokeh renderer, compared against Uniform and Naive Depth Blur baselines (`+6.65 dB` full-reference GT PSNR over Naive Depth Blur).
  4. **Deterministic Synthetic Ground-Truth Benchmark, Evaluation Harness & Interactive Studio** (`Source_Code/tools/generate_synthetic_scenes.py`, `Source_Code/evaluation/`, `Source_Code/app/`): provides analytical ground-truth DoF references, boundary-bleeding & halo-gradient metrics, and a real-time click-to-focus web studio with split-screen and 3× boundary loupe inspection.
- **Data Authenticity:** Every quantitative result in `Results/tables/` and `Results/figures/` was authentically generated on CPU by executing `Source_Code/tools/run_experiments.py` (logged with commit hash, environment versions, and timestamps in `Results/experiment_manifest.json`).

### 4.3 Known Limitations

1. **Relative Disparity vs. Metric Depth:** Depth Anything V2 predicts affine-invariant relative disparity normalized to `[0, 1]` rather than calibrated metric meters; therefore, simulated `f`-stop values map monotonically to relative aperture scale rather than calibrated physical lens focal lengths.
2. **Single-Layer Depth & Semi-Transparent Occluders:** Monocular depth maps assign a single depth value per pixel and cannot represent multi-layered transparency (e.g., glass windows, reflections, or sub-pixel hair strands over distant backgrounds), which can produce mild matting softness on semi-transparent boundaries.
3. **CPU Latency at High Resolutions:** Depth estimation is cached per image (`10.7–34.5 ms` cached lookup vs. `~1.19 s` steady-state cold inference), and layered rendering runs at `240.6 ms` (`480×320`) and `559.1 ms` (`720×480`) on CPU; multi-megapixel images (>1 MP) are automatically capped via `--max-side` in the interactive studio to preserve responsiveness.
4. **Simplified Thin-Lens Optics:** The renderer models signed CoC, polygonal aperture PSFs, and specular highlight blooming, but does not model lens-specific optical aberrations such as longitudinal chromatic aberration, cat's-eye mechanical vignetting, or depth-dependent bokeh swirl.
