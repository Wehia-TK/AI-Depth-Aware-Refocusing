# Multi-Agent Ticket Index — Topic 07 (AI-Assisted Depth-Aware Refocusing)

Each ticket is self-contained, assigned a dedicated GitFlow `feature/*` branch, and restricted to strictly non-overlapping file paths so multiple agents can work concurrently within each wave without merge conflicts.

## Wave 1 — Core Algorithms & Dataset (5 Parallel Agents)

| ID | Ticket File | GitFlow Branch | Scope | Owned Paths (Write) | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **TKT-01** | [TKT-01-depth-estimation.md](TKT-01-depth-estimation.md) | `feature/tkt-01-depth-estimation` | `depth` | `Source_Code/refocus/depth/**`, `Source_Code/tests/test_depth.py` | Ready |
| **TKT-02** | [TKT-02-optics-refinement.md](TKT-02-optics-refinement.md) | `feature/tkt-02-optics-refinement` | `optics` | `Source_Code/refocus/optics/**`, `Source_Code/tests/test_optics.py` | Ready |
| **TKT-03** | [TKT-03-baseline-renderers.md](TKT-03-baseline-renderers.md) | `feature/tkt-03-baseline-renderers` | `baselines` | `Source_Code/refocus/renderers/baselines.py`, `Source_Code/tests/test_baselines.py` | Ready |
| **TKT-04** | [TKT-04-occlusion-bokeh.md](TKT-04-occlusion-bokeh.md) | `feature/tkt-04-occlusion-bokeh` | `bokeh` | `Source_Code/refocus/renderers/kernels.py`, `Source_Code/refocus/renderers/occlusion_bokeh.py`, `Source_Code/tests/test_occlusion_bokeh.py` | Ready |
| **TKT-05** | [TKT-05-assets-synthetic-gt.md](TKT-05-assets-synthetic-gt.md) | `feature/tkt-05-assets-synthetic-gt` | `assets` | `Assets/**`, `Source_Code/tools/generate_synthetic_scenes.py`, `Source_Code/tools/fetch_real_assets.py`, `Source_Code/tests/test_assets.py` | Ready |

## Wave 2 — Integration, Evaluation & Interactive Studio (3 Parallel Agents)

*Start after Wave 1 branches are merged into `develop` (note: TKT-08 can even begin earlier against `RefocusPipelineProtocol`).*

| ID | Ticket File | GitFlow Branch | Scope | Owned Paths (Write) | Depends On |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TKT-06** | [TKT-06-pipeline-cli.md](TKT-06-pipeline-cli.md) | `feature/tkt-06-pipeline-cli` | `pipeline` | `Source_Code/refocus/renderers/registry.py`, `Source_Code/refocus/pipeline.py`, `Source_Code/cli.py`, `Source_Code/tests/test_pipeline.py` | TKT-01..04 |
| **TKT-07** | [TKT-07-evaluation-metrics.md](TKT-07-evaluation-metrics.md) | `feature/tkt-07-evaluation-metrics` | `eval` | `Source_Code/evaluation/**`, `Source_Code/tests/test_evaluation.py` | TKT-02..05 |
| **TKT-08** | [TKT-08-interactive-ui.md](TKT-08-interactive-ui.md) | `feature/tkt-08-interactive-ui` | `ui` | `Source_Code/app/**`, `Source_Code/run_app.py`, `Source_Code/tests/test_app.py` | Wave 0 (`RefocusPipelineProtocol`) |

## Wave 3 — Reproducible Experiments & Video Demo (2 Parallel Agents)

*Start after Wave 2 branches are merged into `develop`.*

| ID | Ticket File | GitFlow Branch | Scope | Owned Paths (Write) | Depends On |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TKT-09** | [TKT-09-experiments-results.md](TKT-09-experiments-results.md) | `feature/tkt-09-experiments-results` | `results` | `Results/**`, `Source_Code/tools/run_experiments.py` | TKT-05..07 |
| **TKT-10** | [TKT-10-demo-video.md](TKT-10-demo-video.md) | `feature/tkt-10-demo-video` | `demo` | `Source_Code/tools/record_demo.py`, `Docs/demo_storyboard.md`, `Demo.mp4` | TKT-06, TKT-08 |

## Wave 4 — IEEE Report, Final Documentation & Release (2 Parallel Agents -> `release/v1.0.0`)

*Start after Wave 3 branches are merged into `develop`.*

| ID | Ticket File | GitFlow Branch | Scope | Owned Paths (Write) | Depends On |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TKT-11** | [TKT-11-ieee-paper.md](TKT-11-ieee-paper.md) | `feature/tkt-11-ieee-paper` | `paper` | `Paper/**` | TKT-09 |
| **TKT-12** | [TKT-12-docs-packaging.md](TKT-12-docs-packaging.md) | `feature/tkt-12-docs-packaging` | `release` | `README.md`, `Source_Code/tools/package_submission.py`, `Docs/submission_checklist.md` | TKT-06..11 |
