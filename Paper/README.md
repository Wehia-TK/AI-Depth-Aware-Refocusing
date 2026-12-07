# Scientific Report (`Paper/`)

Managed by **TKT-11** (`feature/tkt-11-ieee-paper`).

Contains the **4-page IEEE conference two-column scientific report** for Topic 07 (*AI-Assisted Depth-Aware Refocusing: RGB-Guided Occlusion-Aware Bokeh Synthesis from Monocular Images*), synchronized across both Overleaf/LaTeX source and a locally reproducible PDF build.

## Files

| File | Description |
| --- | --- |
| `Paper.pdf` | Final compiled **4-page** two-column IEEE conference report (`~3.9 MB`) with embedded 300-DPI figures from `../Results/figures/` and quantitative tables from `../Results/tables/`. |
| `main.tex` | Complete, Overleaf-ready `\documentclass[conference]{IEEEtran}` LaTeX manuscript (Title/Author, Abstract & Keywords, Sections I–V, TikZ pipeline diagram, `booktabs` tables, figures, Limitations & AI Disclosure, References). |
| `references.bib` | 8 verified, authentic IEEE BibTeX citations (Depth Anything V2, Guided Image Filtering, Fast Guided Filter, Wadhwa et al. SIGGRAPH 2018, BokehMe CVPR 2022, Potmesil & Chakravarty SIGGRAPH 1981, Middlebury Stereo 2014, scikit-image). |
| `ieee_paper.html` | Exact IEEE two-column HTML/CSS mirror of `main.tex` used for local Chromium headless PDF compilation when `pdflatex` is not installed. |
| `build_pdf.py` | Local PDF build & verification script (invokes headless Chrome/Edge `--print-to-pdf` and enforces the 3–4 page limit). |

## Rebuilding `Paper.pdf`

### Option 1: Local Build (No LaTeX Required)
```powershell
.\.venv\Scripts\python.exe Paper/build_pdf.py
```
Requires Google Chrome or Microsoft Edge installed locally (standard on Windows 11). The script renders `Paper/ieee_paper.html` to `Paper/Paper.pdf` and verifies that the output is strictly 3–4 pages.

### Option 2: LaTeX / Overleaf Build
Upload `Paper/main.tex`, `Paper/references.bib`, and `Results/figures/*.png` (preserving the `../Results/figures/` path or placing figures alongside `main.tex` and adjusting `\includegraphics` paths) to Overleaf, or compile locally with TeX Live / MiKTeX:
```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Author Placeholder Reminder
Before final course submission, replace `[Student ID]` and `[University / Faculty Name]` in `Paper/main.tex` and `Paper/ieee_paper.html` and re-run `Paper/build_pdf.py`.
