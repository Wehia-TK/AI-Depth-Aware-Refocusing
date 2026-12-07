# TKT-11: IEEE Two-Column Scientific Report (3–4 Pages)

- **Wave:** 4 (Parallel with TKT-12)
- **GitFlow Branch:** `feature/tkt-11-ieee-paper` (branched from `develop` after Wave 3 merges)
- **Commit Scope:** `paper` (e.g., `docs(paper): write IEEE two-column scientific report and bibliography`)
- **Dependencies:** TKT-09 merged into `develop` (consumes authentic tables & figures from `Results/`)

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `Paper/**` (replaces placeholder `Paper/README.md`)
- **Read-Only:** `Docs/MASTER_PLAN.md`, `Results/**`, `Assets/MANIFEST.md`, `Source_Code/**`
- **Forbidden:** Do NOT modify `Source_Code/*`, `Results/*`, or root `README.md`.

## Objective
Author a rigorous, concise **3–4 page English scientific report** formatted in the **IEEE conference two-column template** covering every mandatory section from Section 05 and Section 07 of the 12th Mini Project Guidelines.

## Mandatory Sections (Course Guidelines Section 05)
1. **Title & Author**: Project title, student name, student ID, department/university placeholder clearly marked for final fill-in if needed.
2. **Abstract & Keywords**: Concise summary of the refocusing boundary-artifact problem, proposed RGB-guided occlusion-aware bokeh approach, key quantitative findings from `Results/`, and 4–5 IEEE keywords.
3. **I. Introduction & Problem Statement**: Motivation for post-capture refocusing, why naive depth blur creates halos/color bleeding, and explicit project objectives.
4. **II. Related Work**: Concise academic review of monocular depth estimation (Depth Anything V2), edge-preserving filtering (Guided Image Filter), and synthetic depth-of-field / bokeh rendering (Wadhwa et al. SIGGRAPH 2018; Peng et al. BokehMe CVPR 2022; classic thin-lens CoC Potmesil & Chakravarty 1981).
5. **III. Methodology & Implementation**:
   - Full system architecture diagram / pipeline explanation
   - Disparity-linear signed CoC equations
   - Fast RGB-guided depth-edge refinement formulation
   - Occlusion-aware layered alpha-normalized bokeh compositor & depth-gated gather bokeh (clearly distinguishing the individual technical contribution from pretrained Depth Anything V2!)
   - Interactive web studio design
6. **IV. Results & Discussion**:
   - Experimental setup (synthetic GT + real photography datasets, RTX 3060 / CPU hardware from `Results/experiment_manifest.json`)
   - Quantitative comparison table (Uniform vs Naive Depth vs Occlusion-Aware Layered vs Gather Bokeh) directly populated from `Results/tables/`
   - Visual comparisons & zoomed boundary-artifact crops from `Results/figures/`
   - Guided-filter ablation findings & interactive runtime latency analysis
7. **V. Limitations, AI Disclosure & Conclusion**:
   - Honest failure cases (transparent/reflective surfaces, thin hair/foliage depth errors, monocular scale ambiguity, occlusion disocclusion behind blurry foregrounds)
   - Explicit disclosure of pretrained models, third-party libraries, and AI coding assistance per Section 07
   - Concrete conclusions & future work (e.g., neural inpainting behind blurred foregrounds, learned scattering shaders)
8. **References**: At least 5–7 verified, authentic IEEE-style citations (`Paper/references.bib`) covering scientific papers, Depth Anything V2, datasets/assets, and core libraries. **Zero fabricated citations or numbers!**

## Build & Output Requirements
- Deliver `Paper/main.tex` (`\documentclass[conference]{IEEEtran}`), `Paper/references.bib`, and `Paper/Paper.pdf` (strictly 3–4 pages including references!).
- Since `pdflatex` is not preinstalled locally, either:
  - Compile via a clean, verifiable IEEE two-column PDF build path (e.g., bundled `tectonic` / MiKTeX / Chromium-headless print-to-PDF from an exact IEEE-two-column HTML/CSS mirror ONLY if no LaTeX compiler is available, while ALWAYS keeping a valid Overleaf-ready `Paper/main.tex` + `Paper/references.bib` in sync!). Document the exact build method in `Paper/README.md`.

## Acceptance Criteria
- [ ] `Paper/main.tex` and `Paper/references.bib` are complete, syntactically valid IEEEtran LaTeX with zero broken figure paths or missing citations.
- [ ] Every quantitative number in the paper exactly matches `Results/tables/*.csv`.
- [ ] Every citation is verified against real publications (exact authors, title, venue, year).
- [ ] `Paper/Paper.pdf` renders cleanly in two-column IEEE format at **3 to 4 pages** (including references) with legible figures and equations.
