# Master Project Plan — Topic 07: AI-Assisted Depth-Aware Refocusing

**Course:** Multimedia & Virtual Reality — 12th Mini Project (Academic Year 2026–2027)  
**Instructor:** Prof. Omar Fahmy  
**Track:** Track B — Perception-Aware Rendering  
**Submission Deadline:** Thursday, December 10, 2026  

---

## 1. Technical Problem Statement & Objectives

Conventional smartphone and single-lens photographs have a fixed focal plane and deep depth of field (DoF) determined at capture time. Post-capture refocusing requires reconstructing dense scene depth from a single RGB image and synthesizing optically plausible, depth-dependent blur. However, naive monocular refocusing suffers from two major perceptual failure modes:

1. **Depth-Edge Misalignment:** Pretrained monocular depth networks (e.g., Depth Anything V2) output smooth or slightly misaligned object silhouettes, causing blur transitions to spill across true foreground/background boundaries.
2. **Color Bleeding & Boundary Halos:** Standard per-pixel or uniform Gaussian blurs mix sharp foreground colors into blurred backgrounds (foreground-to-background bleeding) and leak blurred background pixels onto sharp foreground silhouettes (background-to-foreground haloing).

### Project Objectives & Individual Technical Contribution
Rather than merely invoking a pretrained depth model or applying an off-the-shelf blur filter, this project delivers a complete, reproducible research prototype with four clear individual technical contributions:

1. **Disparity-Linear Thin-Lens CoC Model:** Formulates a signed Circle of Confusion (CoC) map directly in normalized inverse-depth (disparity) space, $c(x) = \text{clip}\!\left(\alpha \cdot r_{\max} \cdot \text{deadzone}(d(x) - d_f,\; \tau),\; -r_{\max},\; +r_{\max}\right)$, preserving foreground ($c > 0$) vs. background ($c < 0$) ordering.
2. **RGB-Guided Depth-Edge Refinement:** Implements a fast $O(N)$ RGB-guided image filter (He et al.) to snap coarse neural depth edges onto sharp RGB silhouettes before blur synthesis, verified through a controlled ablation study.
3. **Boundary-Preserving Occlusion-Aware Bokeh Rendering:** Implements both:
   - An **Occlusion-Aware Layered Depth-of-Field Compositor** (back-to-front matting with visibility/alpha normalization and customizable Gaussian, Circular Disk, and Hexagonal aperture PSF kernels + specular highlight boost), and
   - A **Vectorized Depth-Aware Gather Bokeh Renderer** (CPU-optimized NumPy/PyTorch) that weights neighbor samples by depth-occlusion gating for fast interactive refocusing without requiring a GPU.
4. **Systematic Evaluation & Interactive Refocusing Studio:** Compares **Uniform Blur**, **Naive Depth Blur**, **Occlusion-Aware Layered Bokeh**, and **Gather Bokeh** across synthetic ground-truth scenes and real-world photographs using quantitative boundary-artifact, focus-sharpness, and latency metrics, paired with a real-time click-to-focus web studio featuring split-screen inspection and boundary-zoom loupe.

---

## 2. System Architecture

```mermaid
flowchart LR
    RGB["Input RGB Image\n(H, W, 3) float32 [0,1]"] --> EST["TKT-01: Depth Estimator\nDepth Anything V2 + Cache"]
    EST --> RAW["Raw Disparity\n(H, W) [0,1], 1=near"]
    RGB --> REF["TKT-02: RGB-Guided\nDepth Refiner"]
    RAW --> REF
    REF --> DEPTH["Refined Disparity"]
    DEPTH --> COC["TKT-02: Signed Thin-Lens\nCoC Engine"]
    PARAMS["User FocusParams\n(x,y), d_focus, aperture, shape"] --> COC
    COC --> R1["TKT-03: Uniform Blur\n(Baseline 1)"]
    COC --> R2["TKT-03: Naive Depth Blur\n(Baseline 2)"]
    COC --> R3["TKT-04: Occlusion Layered\nBokeh (Proposed)"]
    COC --> R4["TKT-04: Gather Bokeh\n(Interactive GPU/CPU)"]
    R1 & R2 & R3 & R4 --> PIPE["TKT-06: RefocusPipeline\n& CLI"]
    PIPE --> UI["TKT-08: Interactive\nFastAPI + Canvas Studio"]
    PIPE --> EVAL["TKT-07/09: Evaluation\nMetrics & Results/"]
    EVAL --> PAPER["TKT-11: IEEE Paper\n(3-4 pages)"]
    UI --> DEMO["TKT-10: Demo.mp4\n(1-3 min)"]
```

---

## 3. Shared Data Contracts (Wave 0 — Frozen on `develop`)

All agents must treat the following files as **read-only immutable contracts**:
- `Source_Code/refocus/types.py` — `FocusParams`, `DepthResult`, `RefocusResult`, `MetricReport`, `BokehShape`, `RendererMethod`
- `Source_Code/refocus/interfaces.py` — `DepthEstimator`, `DepthRefiner`, `CoCEngine`, `RefocusRenderer`, `RefocusPipelineProtocol`
- `Source_Code/refocus/config.py` — repo paths, model registry, canonical renderer names
- `Source_Code/refocus/io_utils.py` — `load_image_rgb`, `save_image_rgb`, `validate_rgb_image`, `validate_depth_map`, `depth_to_colormap`, `coc_to_colormap`
- `Source_Code/tests/conftest.py` — shared offline fixtures (`synthetic_step_scene`, `synthetic_ramp_scene`, `sample_depth_result`, `default_focus_params`)

### Canonical Exported Symbols Across Wave Boundaries
To ensure Wave 2 and Wave 3 agents integrate seamlessly without inspecting intermediate code:
- **TKT-01 (`refocus.depth`)**: `DepthAnythingV2Estimator`, `MockDepthEstimator`
- **TKT-02 (`refocus.optics`)**: `GuidedDepthRefiner`, `ThinLensCoCEngine`, `detect_depth_discontinuities`, `sample_focus_depth`, `f_stop_to_aperture`
- **TKT-03 (`refocus.renderers.baselines`)**: `UniformBlurRenderer`, `NaiveDepthBlurRenderer`
- **TKT-04 (`refocus.renderers.kernels`, `refocus.renderers.occlusion_bokeh`)**: `make_bokeh_kernel`, `OcclusionLayeredBokehRenderer`, `GatherBokehRenderer`
- **TKT-06 (`refocus.renderers.registry`, `refocus.pipeline`)**: `get_renderer`, `list_renderers`, `RefocusPipeline`
- **TKT-07 (`evaluation.metrics`, `evaluation.benchmark`, `evaluation.plotting`)**: `evaluate_refocus`, `run_benchmark_suite`, `save_metrics_csv`, `generate_all_figures`
- **TKT-08 (`app.server`)**: `create_app`

---

## 4. Parallel Multi-Agent Execution Waves

```mermaid
flowchart TD
    W0["Wave 0 (Done): Repo Init, GitFlow, Hooks, Wave-0 Contracts"]
    W0 --> T1["TKT-01: Depth Estimation"]
    W0 --> T2["TKT-02: Optics & Guided Filter"]
    W0 --> T3["TKT-03: Baseline Renderers"]
    W0 --> T4["TKT-04: Occlusion & Gather Bokeh"]
    W0 --> T5["TKT-05: Assets & Synthetic GT"]

    T1 & T2 & T3 & T4 --> T6["TKT-06: Unified Pipeline & CLI"]
    T2 & T3 & T4 & T5 --> T7["TKT-07: Evaluation Metrics Harness"]
    W0 --> T8["TKT-08: Interactive Web Studio"]

    T5 & T6 & T7 --> T9["TKT-09: Full Experiments & Results/"]
    T6 & T8 --> T10["TKT-10: Demo Capture & Demo.mp4"]

    T9 --> T11["TKT-11: IEEE 3-4 Page Paper"]
    T6 & T7 & T8 & T9 & T10 & T11 --> T12["TKT-12: README, Packager & Release v1.0.0"]
```

### Conflict-Avoidance Guarantees
1. **Disjoint Write Paths**: No two tickets in the same wave ever touch the same file or directory.
2. **Pre-created Package Markers**: `Source_Code/refocus/__init__.py`, `Source_Code/refocus/renderers/__init__.py`, and `Source_Code/tools/__init__.py` are already committed on `develop` and must NOT be modified by parallel feature tickets.
3. **One Branch per Ticket**: Every agent creates `feature/tkt-XX-<slug>` from `develop`, works only inside its owned paths, passes its own `pytest` file, and merges back with `git merge --no-ff`.
4. **Optional Git Worktrees**: Multiple agents can run simultaneously on disk using `git worktree add ../wt-tkt-XX -b feature/tkt-XX-<slug> develop`.

---

## 5. Course Submission Compliance Matrix

| Guideline Requirement (Section 05–08) | Delivering Ticket(s) | Target Deliverable |
| :--- | :--- | :--- |
| Working interactive refocusing prototype | TKT-01, TKT-02, TKT-04, TKT-06, TKT-08 | `Source_Code/run_app.py`, `Source_Code/cli.py` |
| Meaningful individual technical contribution | TKT-02, TKT-04 | RGB-guided refinement + signed thin-lens CoC + occlusion-aware bokeh |
| Boundary artifacts, focus quality & uniform-blur comparison | TKT-03, TKT-05, TKT-07, TKT-09 | `Results/` tables, boundary crops, ablation plots |
| Complete source code + dependency files | Wave 0, TKT-01..08 | `Source_Code/` + `Source_Code/requirements.txt` |
| Practical reproducibility `README.md` + AI disclosure | TKT-12 | `README.md` |
| Required datasets/assets + acquisition docs | TKT-05 | `Assets/` + `Assets/MANIFEST.md` |
| 3–4 page IEEE two-column scientific report | TKT-11 | `Paper/Paper.pdf` (+ `main.tex`, `references.bib`) |
| 1–3 minute working demonstration video | TKT-10 | `Demo.mp4` |
| Validated `StudentID_ProjectTitle.zip` archive | TKT-12 | `Source_Code/tools/package_submission.py` |
