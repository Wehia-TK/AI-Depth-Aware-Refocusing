# TKT-09: Reproducible Experiments Execution & Results Generation

- **Wave:** 3 (Parallel with TKT-10)
- **GitFlow Branch:** `feature/tkt-09-experiments-results` (branched from `develop` after Wave 2 merges)
- **Commit Scope:** `results` (e.g., `feat(results): run reproducible benchmark suite and generate IEEE figures`)
- **Dependencies:** TKT-05, TKT-06, TKT-07 merged into `develop`

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `Source_Code/tools/run_experiments.py`
  - `Results/**` (replaces placeholder `Results/README.md`)
- **Read-Only:** `Source_Code/refocus/*`, `Source_Code/evaluation/*`, `Assets/*`
- **Forbidden:** Do NOT edit core algorithms, `Paper/*`, or `README.md`.

## Objective
Create a single deterministic experiment runner (`Source_Code/tools/run_experiments.py`) and execute the full reproducible experimental campaign on the project's GPU/CPU machine, saving all authentic, verified measurements, tables, and high-DPI figures into `Results/` for direct inclusion in the IEEE report (`TKT-11`).

## Required Experimental Suites
1. **Experiment 1 — Method Comparison across Synthetic GT & Real Scenes**:
   - Methods: `uniform`, `naive_depth`, `occlusion_layered` (disk & hexagon), `gather_bokeh`.
   - Focus presets per scene: Near-focus (foreground sharp) AND Far-focus (background sharp), plus Mid-focus where applicable.
   - Outputs: `Results/tables/metrics_all.csv`, `Results/tables/summary_by_method.csv`, `Results/tables/summary_table.md`, `Results/tables/summary_table.tex`.
2. **Experiment 2 — Boundary Artifact & Guided Depth Refinement Ablation**:
   - Controlled comparison on the same images with `use_guided_refinement=False` vs `use_guided_refinement=True` across `naive_depth` and `occlusion_layered`.
   - Outputs: `Results/tables/ablation_guided_filter.csv`, `Results/figures/fig_boundary_crops.png`, `Results/figures/fig_ablation_guided.png`.
3. **Experiment 3 — Focus Sweep & Aperture / Bokeh Shape Demonstration**:
   - Visual grid showing interactive refocusing across Near / Mid / Far focal planes and aperture sweep (`f/1.4`, `f/2.8`, `f/5.6`, `f/11`) plus Gaussian vs Disk vs Hexagon bokeh on specular highlights (`syn_02_bokeh_lights` + real photo).
   - Outputs: `Results/figures/fig_focus_sweep.png`, `Results/figures/fig_bokeh_shapes.png`, `Results/figures/fig_method_comparison_real.png`, `Results/figures/fig_method_comparison_synthetic.png`.
4. **Experiment 4 — CPU Runtime Latency Benchmark**:
   - Measures Depth Anything V2 Small inference time on CPU (cold vs cached) and refocusing render time across 3 resolutions (`480x320`, `720x480`, `960x640`) across all 4 rendering methods (`uniform`, `naive_depth`, `gather_bokeh`, `occlusion_layered`).
   - Outputs: `Results/tables/runtime_benchmark.csv`, `Results/figures/fig_runtime_scaling.png`.
5. **Reproducibility Metadata**:
   - `Results/experiment_manifest.json` recording exact Python version, CPU/RAM/PyTorch info, model ID, parameters, timestamps, and git commit hash.

## Acceptance Criteria
- [ ] Running `py -3.12 Source_Code/tools/run_experiments.py` reproduces every file in `Results/` deterministically without manual intervention.
- [ ] All numbers in CSV/Markdown/LaTeX tables are 100% genuine measured outputs from the actual implementation (zero hardcoded or fabricated numbers).
- [ ] Visual inspection confirms crisp boundary preservation in `occlusion_layered`, visible halo/bleeding in `naive_depth`, and loss of focal sharpness in `uniform`.
- [ ] `Results/README.md` indexes all generated tables and figures with brief technical interpretations.
