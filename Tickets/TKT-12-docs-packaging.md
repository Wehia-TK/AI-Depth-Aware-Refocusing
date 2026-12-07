# TKT-12: Final Documentation, Submission Packager & GitFlow Release v1.0.0

- **Wave:** 4 (Parallel with TKT-11; final release cut after TKT-11 merges)
- **GitFlow Branch:** `feature/tkt-12-docs-packaging` -> then `release/v1.0.0` -> merge to `main` (tag `v1.0.0`) & `develop`
- **Commit Scope:** `release` / `docs` (e.g., `docs(release): finalize reproducibility README and submission packager`)
- **Dependencies:** TKT-06..TKT-11 merged into `develop`

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `README.md`
  - `Source_Code/tools/package_submission.py`
  - `Docs/submission_checklist.md`
- **Read-Only:** All project files across `Paper/`, `Source_Code/`, `Assets/`, `Results/`, `Demo.mp4`
- **Forbidden:** Do NOT edit algorithms, metrics, or paper text (open a `fix(...)` commit on `release/v1.0.0` only if QA discovers a genuine defect).

## Objective
Finalize practical reproducibility documentation (`README.md`) per Section 06–07, build an automated validator & packager (`Source_Code/tools/package_submission.py`) per Section 08, and complete the GitFlow `release/v1.0.0` verification.

## Required Deliverables
1. **Comprehensive `README.md`** (focusing on practical reproducibility rather than repeating the scientific report):
   - Project overview & exact repository tree
   - Prerequisites (Python 3.12, CPU-only execution — no GPU required, disk space) & step-by-step installation commands with exact dependency versions
   - Exact execution commands for:
     - Launching the interactive click-to-focus studio (`python Source_Code/run_app.py`)
     - Running CLI refocusing & method comparison (`python Source_Code/cli.py ...`)
     - Regenerating synthetic scenes & acquiring real assets (`generate_synthetic_scenes.py`, `fetch_real_assets.py`)
     - Reproducing all experimental metrics & figures (`run_experiments.py`)
     - Running the full automated test suite (`pytest Source_Code/tests`)
   - External components, pretrained models (`Depth-Anything-V2-Small-hf`, Apache 2.0), licenses, explicit AI usage disclosure (Section 07), and known limitations.
2. **Submission Packager & Validator (`Source_Code/tools/package_submission.py`)**:
   - Usage: `py -3.12 Source_Code/tools/package_submission.py --student-id <ID> --project-title AI_Depth_Refocusing`
   - Assembles `<StudentID>_<ProjectTitle>.zip` containing the exact Section 08 top-level hierarchy:
     - `Paper.pdf` (copied from `Paper/Paper.pdf`)
     - `Source_Code/` (clean source code & `requirements.txt`, excluding `__pycache__/`, `.pytest_cache/`, `.venv/`, `.cache/`)
     - `README.md`
     - `Assets/`
     - `Results/`
     - `Demo.mp4`
   - Verifies archive integrity (`zipfile.testzip()`), checks all 6 required items exist and are non-empty, checks `Paper.pdf` page count (3–4 pages), and prints a clean pass/fail validation report!
3. **Final QA Checklist (`Docs/submission_checklist.md`)**:
   - End-to-end verification log covering clean-venv test execution, archive extraction verification, live demo dry-run, and GitFlow `v1.0.0` release cut.

## Acceptance Criteria
- [ ] `py -3.12 -m pytest Source_Code/tests` passes 100% of offline tests.
- [ ] `package_submission.py` produces a verified, clean `.zip` archive containing all 6 required deliverables with zero stray cache files.
- [ ] `release/v1.0.0` merges cleanly into `main` (tagged `v1.0.0`) and back into `develop` per GitFlow.
