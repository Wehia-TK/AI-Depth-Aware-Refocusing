# AI-Assisted Depth-Aware Refocusing (Topic 07)

**Course:** Multimedia & Virtual Reality — 12th Mini Project (Academic Year 2026–2027)  
**Instructor:** Prof. Omar Fahmy  
**Track:** Track B — Perception-Aware Rendering  
**Topic:** 07 — AI-Assisted Depth-Aware Refocusing  

> **Status:** Repository initialized and prepped for multi-agent GitFlow execution. See [`Docs/MASTER_PLAN.md`](Docs/MASTER_PLAN.md) and [`Tickets/INDEX.md`](Tickets/INDEX.md) for the full architecture and zero-conflict ticket breakdown. Final reproducibility documentation and AI disclosure will be completed in `TKT-12`.

## Quick Overview

An interactive post-capture refocusing system that estimates monocular scene disparity using **Depth Anything V2**, refines object silhouettes via **RGB-Guided Edge-Preserving Filtering**, computes physically-motivated signed **Circle of Confusion (CoC)** radii, and synthesizes realistic shallow depth-of-field using a **Boundary-Preserving Occlusion-Aware Layered Bokeh** compositor alongside baseline methods (**Uniform Blur** and **Naive Depth Blur**) for quantitative and visual comparison.

## Repository Structure

```text
.
├── .githooks/           # Conventional Commits & GitFlow branch hooks
├── Assets/              # Synthetic GT scenes + curated real photographs (TKT-05)
├── Docs/                # Master architecture plan & checklists
├── Paper/               # IEEE 3–4 page two-column report (TKT-11)
├── Results/             # Quantitative metrics, ablation tables & visual figures (TKT-09)
├── Source_Code/         # Complete Python package, interactive web studio, CLI & tests
│   ├── refocus/         # Core modules (contracts, depth, optics, renderers, pipeline)
│   ├── evaluation/      # Metrics & experiment benchmarking harness (TKT-07)
│   ├── app/             # Interactive click-to-focus web studio (TKT-08)
│   ├── tools/           # Dataset generation, benchmarks, demo capture & packager
│   └── tests/           # Isolated per-module pytest suites
├── Tickets/             # 12 conflict-free agent tickets across 4 parallel waves
├── CONTRIBUTING.md      # GitFlow, Conventional Commits & multi-agent rules
└── README.md            # Project overview & reproducibility instructions
```

## Quick Environment Setup (Python 3.12 Recommended)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Optional CUDA 12.4 GPU acceleration on NVIDIA GPUs:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r Source_Code/requirements.txt
pytest Source_Code/tests
```

## Workflow

All work uses **GitFlow** (`main`, `develop`, `feature/tkt-XX-<slug>`, `release/v1.0.0`) and **Conventional Commits**. See [`CONTRIBUTING.md`](CONTRIBUTING.md).
