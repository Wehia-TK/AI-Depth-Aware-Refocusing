# Final QA & Submission Compliance Checklist (Topic 07 — Release `v2.0.0`)

**Project:** AI-Assisted Depth-Aware Image Refocusing (Topic 07 — Track B: Perception-Aware Rendering)  
**Course:** Multimedia & Virtual Reality — 12th Mini Project (Academic Year 2026–2027)  
**Deadline:** Thursday, December 10, 2026  

---

## 1. Course Guidelines Compliance Verification (Sections 05–09)

### Section 05 — Core Prototype, Algorithms & Reproducible Experiments
- [x] **Depth Estimation (`TKT-01`, v2.0):** `DepthAnythingV2Estimator` supporting both `Depth-Anything-V2-Base-hf` (high-detail default) and `Depth-Anything-V2-Small-hf` (fast switchable mode) on CPU + SHA-256 disk/memory cache + deterministic offline `MockDepthEstimator`.
- [x] **Optics, Edge Refinement & Hybrid AI Subject Lock (`TKT-02`, v2.0):** Disparity-linear signed `ThinLensCoCEngine`, fast batched $O(N)$ `GuidedDepthRefiner` (`r=5, eps=2e-3`), and `HybridSubjectSegmenter` (`Mask R-CNN + SlimSAM` + full-res RGB matting + depth-gated enclosed-gap hole punch).
- [x] **Renderers (`TKT-03`, `TKT-04`, v2.0):** `UniformBlurRenderer`, `NaiveDepthBlurRenderer`, unified `OcclusionLayeredBokehRenderer` (additive foreground coverage, disocclusion fill, cliff-crossing anti-speckle guard, Gaussian/Disk/Hexagon PSFs + highlight boost), and half-resolution pre-filtered `GatherBokehRenderer`.
- [x] **Pipeline & CLI (`TKT-06`, v2.0):** `RefocusPipeline` and `Source_Code/cli.py` (`refocus`, `compare`, `--subject-lock`, `--model-key`, `--save-maps`, `--mock-depth`).
- [x] **Interactive Studio (`TKT-08`, v2.0):** `ApertureLab` FastAPI + HTML5 Canvas studio (`Source_Code/run_app.py`) with click-to-focus, AI Subject Lock toggle, live `v2-base`/`v2-small` Depth Model switcher (`POST /api/model`), split comparator, 2×2 grid, 3× boundary loupe, `Maps → Subject Mask` overlay, and PNG export.
- [x] **Datasets (`TKT-05`):** 3 deterministic synthetic GT scenes (`Assets/synthetic/`) + 5 real photographs (`Assets/real/`) with SHA-256 verification (`Assets/MANIFEST.md`, `Assets/dataset_index.json`).
- [x] **Evaluation & Results (`TKT-07`, `TKT-09`, v2.0):** 7 tables (`Results/tables/`), 9 publication-ready 300-DPI figures (`Results/figures/`), and `Results/experiment_manifest.json` authentically generated on CPU (`120.6 s`).
- [x] **Automated Offline Test Suite:** `.\.venv\Scripts\python.exe -m pytest Source_Code/tests -q` → **147 passed, 1 skipped** (live HF test skipped offline).

### Section 06 — Scientific Report (`Paper.pdf`) & Practical `README.md`
- [x] **IEEE 4-Page Report (`TKT-11`, v2.0):** `Paper/Paper.pdf` compiled cleanly from `Paper/ieee_paper.html` (100% synced with `Paper/main.tex` & 12 verified entries in `Paper/references.bib`), **strictly 4 pages**, visually verified page-by-page with 6 figures, 3 tables, zero overflow, and every number matching `Results/tables/` verbatim.
- [x] **Practical Reproducibility `README.md` (`TKT-12`, v2.0):** Updated repo tree, CPU-only Python 3.12 setup, verified versions, exact commands for studio, CLI (`--subject-lock`), datasets, 5-experiment runner, demo video, PDF builder, pytest, and submission packager.

### Section 07 — Attribution, Licenses & AI Usage Disclosure
- [x] **External Components & Licenses:** Credited Depth Anything V2 Base/Small (Apache-2.0), TorchVision Mask R-CNN (BSD-3-Clause), SlimSAM (Apache-2.0), PyTorch/Transformers/OpenCV/NumPy/SciPy/scikit-image/Matplotlib/FastAPI/Uvicorn, and all 5 real photographs (NASA Public Domain, CC0-1.0, Middlebury CC-BY-4.0).
- [x] **AI Usage Disclosure:** Explicit disclosure in both `README.md` Section 4.2 and `Paper/Paper.pdf` Section V separating frozen pretrained models and AI coding assistance from individual technical contributions and confirming authentic CPU-measured metrics.
- [x] **Known Limitations:** Documented relative disparity scale ambiguity, transparent/reflective surfaces, fine hair/whiskers, CPU latency scaling, and disocclusion extrapolation in both `README.md` Section 4.3 and `Paper/Paper.pdf` Section V.

### Section 08 — Submission Archive (`<StudentID>_<ProjectTitle>.zip`)
- [x] **Automated Packager (`Source_Code/tools/package_submission.py`):** Assembles the exact 6 top-level deliverables (`Paper.pdf`, `Source_Code/`, `README.md`, `Assets/`, `Results/`, `Demo.mp4`), strips `__pycache__/`, `.pytest_cache/`, `.venv/`, `.cache/`, `.mypy_cache/`, and `*.pyc`, inspects `Paper.pdf` page count (3–4 pages), and validates CRC integrity (`zipfile.testzip()`).
- [x] **Packager Dry-Run Compliance Check:** Verified **OVERALL COMPLIANCE: PASS (8 checks, 0 warnings, 0 failures)** across all 6 deliverables.
- [ ] **Final Personalization & Archive Generation (Student Step):** Replace `[Student ID]` and `[University / Faculty Name]` in `Paper/main.tex` and `Paper/ieee_paper.html`, rebuild `Paper/Paper.pdf` via `.\.venv\Scripts\python.exe Paper/build_pdf.py`, and run `package_submission.py --student-id <YOUR_ID> --project-title AI_Depth_Refocusing --output-dir dist`.

### Section 09 — Demonstration Video (`Demo.mp4`) & Live Discussion Readiness
- [x] **Demonstration Video (`TKT-10`, v2.0):** `Demo.mp4` at repo root (`6.40 MB`, `1280×720`, `30.00 fps`, `112.00 s` = `3360 frames`, strictly within 60–180 s and `< 25 MB`), visually verified across sampled frames from Act 1, Act 2A, Act 4C (Hybrid AI Subject Lock), and Act 5 (verified CLI commands).
- [x] **Storyboard & Q&A Guide:** `Docs/demo_storyboard.md` updated to v2.0 with all timecodes and 5 concise technical talking points.

---

## 2. Final `v2.0.0` Verification Commands

```powershell
# 1. Full offline unit & integration test suite (147 passed, 1 skipped)
.\.venv\Scripts\python.exe -m pytest Source_Code/tests -q

# 2. Offline SHA-256 asset integrity check
.\.venv\Scripts\python.exe Source_Code/tools/fetch_real_assets.py --verify

# 3. Section 08 submission compliance dry-run
.\.venv\Scripts\python.exe Source_Code/tools/package_submission.py `
    --student-id <YOUR_STUDENT_ID> --project-title AI_Depth_Refocusing --dry-run

# 4. Final zip assembly (after updating [Student ID] & [University / Faculty Name] in Paper/)
.\.venv\Scripts\python.exe Paper/build_pdf.py
.\.venv\Scripts\python.exe Source_Code/tools/package_submission.py `
    --student-id <YOUR_STUDENT_ID> --project-title AI_Depth_Refocusing --output-dir dist
```
