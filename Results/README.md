# Reproducible Experimental Results (Topic 07 — TKT-09)

All tables, figures, and metadata in this directory are generated deterministically by running:

```powershell
.\.venv\Scripts\python.exe Source_Code/tools/run_experiments.py
```

Every numerical entry is an authentic, unedited measurement produced on CPU (`device="cpu"`) using the real `depth-anything/Depth-Anything-V2-Small-hf` model (`DepthAnythingV2Estimator`) on the 8-scene Topic 07 benchmark (`3` synthetic ground-truth scenes + `5` real photographs).

---

## 1. Quantitative Tables (`Results/tables/`)

| File | Description |
| --- | --- |
| [metrics_all.csv](tables/metrics_all.csv) | Full per-scene, per-focus (`near`, `far`), per-method evaluation metrics (64 rows = 8 scenes × 2 focal planes × 4 methods), including full-reference PSNR/SSIM on synthetic GT scenes. |
| [summary_by_method.csv](tables/summary_by_method.csv) | Aggregated method-level summary across all 16 scene-focus pairs (means and standard deviations). |
| [summary_table.md](tables/summary_table.md) | GitHub-flavored Markdown tables for Overall, Synthetic-GT-only, and Real-only splits. |
| [summary_table.tex](tables/summary_table.tex) | Publication-ready IEEE `booktabs` LaTeX table (`\label{tab:quantitative_eval}`) ready for inclusion in `Paper/main.tex`. |
| [ablation_guided_filter.csv](tables/ablation_guided_filter.csv) | Controlled RGB-Guided Depth Refinement ablation (`use_guided_refinement=False` vs `True`) across all 5 real photographs (`near` & `far` focus) for `naive_depth` and `occlusion_layered` (40 rows). |
| [runtime_benchmark.csv](tables/runtime_benchmark.csv) | CPU latency profiling across 3 resolutions (`480x320`, `720x480`, `960x640`), reporting cold vs. cached Depth Anything V2 Small inference and all 4 renderers. |

### Key Measured Highlights (Experiment 1 — Overall & Synthetic Full-Reference GT)

| Method | Bleeding (↓) | Halo Grad. (↓) | Sharpness Ratio ($\approx 1$) | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur–Depth $\rho$ (↑) | GT DoF PSNR (dB, ↑) | GT DoF SSIM (↑) | Render (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Uniform Blur** | 0.0499 | 0.1663 | 0.106 | 22.69 | 0.5979 | -0.011 | 24.85 | 0.7675 | 7.9 |
| **Naive Depth Blur** | 0.0217 | 0.0565 | 0.873 | 65.71 | 0.9809 | 0.675 | 34.81 | 0.9591 | 97.5 |
| **Occlusion-Aware Layered (Ours)** | 0.0238 | 0.0453 | 0.880 | 46.09 | 0.9638 | 0.624 | **41.46** | **0.9714** | 330.7 |
| **Gather Bokeh (Fast)** | 0.0240 | **0.0446** | **0.910** | 47.55 | 0.9800 | 0.641 | 40.81 | 0.9650 | 448.0 |

**Technical Interpretation:**
- **Full-Reference Ground-Truth DoF Accuracy:** On the 3 synthetic scenes with analytical ground-truth DoF renders (`gt_dof_near.png` / `gt_dof_far.png`), **Occlusion-Aware Layered (Ours)** achieves the highest fidelity at **41.46 dB PSNR / 0.9714 SSIM**, outperforming Naive Depth Blur (**34.81 dB**, +6.65 dB gain) and Uniform Blur (**24.85 dB**, +16.62 dB gain).
- **Halo & Boundary Artifact Suppression:** Both occlusion-aware renderers cut **Halo Gradient Error** by ~20% relative to Naive Depth Blur (`0.0453` and `0.0446` vs `0.0565`) and by ~73% relative to Uniform Blur (`0.1663`). On synthetic GT scenes with sharp depth jumps, Boundary Bleeding drops from `0.0814` (Uniform) and `0.0314` (Naive) down to `0.0274` (Occlusion-Aware Layered) and `0.0254` (Gather Bokeh).
- **RGB-Guided Depth Refinement Ablation (Experiment 2, 5 Real Scenes):** Enabling RGB-guided depth refinement on `occlusion_layered` reduces **Halo Gradient Error** from `0.0680` to `0.0479` (**−29.5%**), reduces **Boundary Bleeding** from `0.0224` to `0.0215` (**−3.6%**), and improves **In-Focus Sharpness Ratio** from `0.832` to `0.850`.
- **CPU Runtime Scaling (Experiment 4):** Because Depth Anything V2 Small internally resizes inputs to a fixed ViT patch grid, steady-state cold CPU inference stays nearly constant (~`1188–1202 ms` at `720x480` and `960x640`; first-call warmup at `480x320` is `2152.7 ms`), whereas cached depth lookups take only **`10.7–34.5 ms`** (a **35×–200× speedup**), enabling interactive refocusing (`240.6 ms` render at `480x320` and `559.1 ms` at `720x480` for `occlusion_layered`).

---

## 2. Publication-Ready 300-DPI Figures (`Results/figures/`)

| Figure | Description |
| --- | --- |
| [fig_method_comparison_synthetic.png](figures/fig_method_comparison_synthetic.png) | Multi-panel comparison on `syn_01_layered_cards` (Near Focus): Input RGB, Inferno Depth Map, Signed CoC Map, Uniform Blur, Naive Depth Blur, Occlusion-Aware Layered (Ours), and Gather Bokeh. |
| [fig_method_comparison_real.png](figures/fig_method_comparison_real.png) | Multi-panel comparison on `real_02_tabletop_coffee` (Near Focus) using Depth Anything V2 Small on CPU. |
| [fig_boundary_crops.png](figures/fig_boundary_crops.png) | 3.5× zoomed depth-boundary crops on `syn_01_layered_cards` (Near Focus) visually confirming crisp foreground silhouette preservation in `occlusion_layered`, visible foreground-to-background color bleeding in `naive_depth`, and loss of focal sharpness in `uniform`. |
| [fig_focus_sweep.png](figures/fig_focus_sweep.png) | Two-row visual grid on `real_04_perspective_motorcycle`: Near / Mid / Far focal plane sweep (top) and `f/1.4` → `f/11` aperture sweep (bottom). |
| [fig_bokeh_shapes.png](figures/fig_bokeh_shapes.png) | Full-frame and zoomed specular-highlight comparison of Gaussian, Circular Disk, and Hexagonal Blade aperture PSFs on `syn_02_bokeh_lights`. |
| [fig_ablation_guided.png](figures/fig_ablation_guided.png) | Bar chart comparing Raw Depth vs. RGB-Guided Depth across `naive_depth` and `occlusion_layered` on real photographs. |
| [fig_metrics_comparison.png](figures/fig_metrics_comparison.png) | Four-panel quantitative comparison chart (Boundary Bleeding, Halo Gradient Error, In-Focus PSNR, In-Focus Sharpness Ratio). |
| [fig_runtime_scaling.png](figures/fig_runtime_scaling.png) | CPU latency scaling chart comparing cold depth estimation against all 4 renderers across `480x320`, `720x480`, and `960x640`. |

---

## 3. Reproducibility Manifest

- [experiment_manifest.json](experiment_manifest.json) records the exact Python/PyTorch/Transformers/OpenCV/NumPy versions, CPU hardware details, model ID (`depth-anything/Depth-Anything-V2-Small-hf`), random seed (`42`), experiment configuration, git commit hash, timestamps, and full aggregated metric payloads.
