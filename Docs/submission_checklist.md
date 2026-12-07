# Final QA & Submission Compliance Checklist (Topic 07 — Release `v1.0.0`)

**Project:** AI-Assisted Depth-Aware Image Refocusing (Topic 07 — Track B: Perception-Aware Rendering)  
**Course:** Multimedia & Virtual Reality — 12th Mini Project (Academic Year 2026–2027)  
**Deadline:** Thursday, December 10, 2026  

---

## 1. Course Guidelines Compliance Verification (Sections 05–09)

### Section 05 — Core Prototype, Algorithms & Reproducible Experiments
- [x] **Depth Estimation (`TKT-01`):** `DepthAnythingV2Estimator` (`depth-anything/Depth-Anything-V2-Small-hf`, CPU) + persistent disk/memory cache + deterministic offline `MockDepthEstimator`.
- [x] **Optics & Edge Refinement (`TKT-02`):** Disparity-linear signed `ThinLensCoCEngine` and $O(N)$ `GuidedDepthRefiner` (He et al.) verified via controlled ablation.
- [x] **Renderers (`TKT-03`, `TKT-04`):** `UniformBlurRenderer`, `NaiveDepthBlurRenderer`, `OcclusionLayeredBokehRenderer` (Gaussian / Disk / Hexagon PSFs + highlight boost), and vectorized `GatherBokehRenderer`.
- [x] **Pipeline & CLI (`TKT-06`):** `RefocusPipeline` and `Source_Code/cli.py` (`refocus`, `compare`, `--save-maps`, `--mock-depth`).
- [x] **Interactive Studio (`TKT-08`):** `ApertureLab` FastAPI + HTML5 Canvas studio (`Source_Code/run_app.py`) with click-to-focus, split comparator, 2×2 grid, 3× boundary loupe, and PNG export.
- [x] **Datasets (`TKT-05`):** 3 deterministic synthetic GT scenes (`Assets/synthetic/`) + 5 real photographs (`Assets/real/`) with SHA-256 verification (`Assets/MANIFEST.md`, `Assets/dataset_index.json`).
- [x] **Evaluation & Results (`TKT-07`, `TKT-09`):** 6 tables (`Results/tables/`), 8 300-DPI figures (`Results/figures/`), and `Results/experiment_manifest.json` generated on CPU (`71.1 s`).
- [x] **Automated Offline Test Suite:** `.\.venv\Scripts\python.exe -m pytest Source_Code/tests -q` -> **134 passed, 1 skipped** (network/model test skipped offline) in `7.20 s`.

### Section 06 — Scientific Report (`Paper.pdf`) & Practical `README.md`
- [ ] **IEEE 3–4 Page Report (`TKT-11`):** Verify `Paper/Paper.pdf` is compiled cleanly from `Paper/main.tex`, has **3–4 pages**, no overfull/missing figure references, and all numbers match `Results/tables/`. *(Pending parallel TKT-11 merge into `develop`.)*
- [x] **Practical Reproducibility `README.md` (`TKT-12`):** Verified repo tree, Python 3.12 CPU-only setup, pinned/verified package versions, and exact commands for web studio, CLI, dataset generation, full experiments, demo video, pytest, and submission packager.

### Section 07 — Attribution, Licenses & AI Usage Disclosure
- [x] **External Components & Licenses:** Credited Depth Anything V2 Small (Apache-2.0), PyTorch/TorchVision (BSD-3-Clause), Transformers (Apache-2.0), OpenCV (Apache-2.0), NumPy/SciPy/scikit-image/Matplotlib, FastAPI/Uvicorn, and all 5 real photographs (NASA Public Domain, CC0-1.0, Middlebury CC-BY-4.0).
- [x] **AI Usage Disclosure:** Explicit disclosure in `README.md` Section 4.2 separating pretrained/AI-assisted tooling from individual technical contributions and confirming authentic CPU-measured metrics.
- [x] **Known Limitations:** Documented relative disparity ambiguity, semi-transparent occluders, CPU high-res latency, and simplified thin-lens optics in `README.md` Section 4.3.

### Section 08 — Submission Archive (`<StudentID>_<ProjectTitle>.zip`)
- [x] **Automated Packager (`Source_Code/tools/package_submission.py`):** Assembles the exact 6 top-level deliverables (`Paper.pdf`, `Source_Code/`, `README.md`, `Assets/`, `Results/`, `Demo.mp4`), strips `__pycache__/`, `.pytest_cache/`, `.venv/`, `.cache/`, `.mypy_cache/`, and `*.pyc`, inspects `Paper.pdf` page count (3–4 pages), and validates CRC integrity (`zipfile.testzip()`).
- [x] **Packager Dry-Run & Self-Test:** Verified `Source_Code/` (`46` clean files), `Assets/` (`26` files), `Results/` (`16` files), `README.md` (`15.45 KB`), `Demo.mp4` (`5.75 MB`), and zero cache leakage; synthetic 12/12 full-package self-test passed.
- [ ] **Final Archive Generation & Extraction Check:** After `TKT-11` merges `Paper/Paper.pdf`, run `package_submission.py` (without `--dry-run`), confirm **12/12 PASS**, extract the `.zip` into a clean temp folder, open `Paper.pdf` and `Demo.mp4`, and confirm clean-venv test execution.

### Section 09 — Demonstration Video (`Demo.mp4`) & Live Discussion Readiness
- [x] **Demonstration Video (`TKT-10`):** `Demo.mp4` exists at repo root (`5.75 MB`, 1280×720, 30 fps, `100.0 s`, within 1–3 min guideline).
- [x] **Storyboard & Q&A Guide:** `Docs/demo_storyboard.md` documents timecodes, visual checks, and 5 concise technical talking points.
- [ ] **Live Studio Dry-Run:** Launch `.\.venv\Scripts\python.exe Source_Code/run_app.py --host 127.0.0.1 --port 8000` before the defense and confirm click-to-focus, split-screen, and 3× boundary loupe respond smoothly on `real_04_perspective_motorcycle.jpg` and `syn_01_layered_cards`.

---

## 2. Wave-4 Pre-Release Verification Log

| Check | Command | Observed Result |
| :--- | :--- | :--- |
| Offline unit & integration tests | `.\.venv\Scripts\python.exe -m pytest Source_Code/tests -q` | **PASS** — `134 passed, 1 skipped in 7.20s` (Python `3.12.6`, pytest `9.2.0`) |
| Packager pre-flight dry-run | `.\.venv\Scripts\python.exe Source_Code/tools/package_submission.py --student-id 20260001 --project-title AI_Depth_Refocusing --dry-run` | **6/7 PASS** (`README.md`, `Demo.mp4`, `Source_Code/`, `Assets/`, `Results/`, clean filter); `Paper.pdf` expectedly flagged missing until `TKT-11` merges |
| Packager end-to-end zip self-test | Isolated temp-repo test of `main()` + `verify_zip_archive()` + `inspect_pdf_page_count()` | **12/12 PASS** — CRC `testzip()`, 4-page PDF check, exact 6 top-level entries, zero cache leakage |

---

## 3. GitFlow `release/v1.0.0` Cut & Final Packaging Steps

Execute these steps from the repository root **after** both `feature/tkt-11-ieee-paper` and `feature/tkt-12-docs-packaging` have been merged into `develop`:

```powershell
# 1. Ensure develop has all Wave-4 merges and create the release branch
git checkout develop
git checkout -b release/v1.0.0

# 2. Verify full offline test suite & asset checksums on release/v1.0.0
.\.venv\Scripts\python.exe -m pytest Source_Code/tests
.\.venv\Scripts\python.exe Source_Code/tools/fetch_real_assets.py --verify

# 3. Assemble and validate the final Section 08 submission archive
#    (Replace <YOUR_STUDENT_ID> with your actual student ID)
.\.venv\Scripts\python.exe Source_Code/tools/package_submission.py `
    --student-id <YOUR_STUDENT_ID> `
    --project-title AI_Depth_Refocusing `
    --output-dir dist

# 4. Update this checklist's remaining checkboxes if desired and commit on release/v1.0.0
#    (dist/ is gitignored so the ZIP is not committed to git history)
git status
git add Docs/submission_checklist.md
git commit -m "chore(release): record final v1.0.0 QA and archive verification"

# 5. Merge release/v1.0.0 into main and tag v1.0.0
git checkout main
git merge --no-ff release/v1.0.0 -m "Merge branch 'release/v1.0.0' into main"
git tag -a v1.0.0 -m "Release v1.0.0: Topic 07 AI-Assisted Depth-Aware Refocusing"

# 6. Merge release/v1.0.0 back into develop and remove the release branch
git checkout develop
git merge --no-ff release/v1.0.0 -m "Merge branch 'release/v1.0.0' into develop"
git branch -d release/v1.0.0
```
