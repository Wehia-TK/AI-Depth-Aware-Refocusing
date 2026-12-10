# Reproducible Experimental Results (Topic 07 — v2.0)

All tables, figures, and metadata in this directory are generated deterministically by running:

```powershell
.\.venv\Scripts\python.exe Source_Code/tools/run_experiments.py
```

Every numerical entry is an authentic, unedited measurement produced on CPU (`device="cpu"`) using the real `depth-anything/Depth-Anything-V2-Base-hf` model (default, with `Depth-Anything-V2-Small-hf` also profiled in the runtime benchmark) and **Hybrid `Mask R-CNN + SlimSAM`** Subject Focus Lock on the 8-scene Topic 07 benchmark (`3` synthetic ground-truth scenes + `5` real photographs).

---

## 1. Quantitative Tables (`Results/tables/`)

| File | Description |
| --- | --- |
| [metrics_all.csv](tables/metrics_all.csv) | Full per-scene, per-focus (`near`, `far`), per-method evaluation metrics (64 rows = 8 scenes × 2 focal planes × 4 methods), including full-reference PSNR/SSIM on synthetic GT scenes. |
| [summary_by_method.csv](tables/summary_by_method.csv) | Aggregated method-level summary across all 16 scene-focus pairs (means and standard deviations). |
| [summary_table.md](tables/summary_table.md) | GitHub-flavored Markdown tables for Overall, Synthetic-GT-only, and Real-only splits. |
| [summary_table.tex](tables/summary_table.tex) | Publication-ready IEEE `booktabs` LaTeX table (`\label{tab:quantitative_eval}`) ready for inclusion in `Paper/main.tex`. |
| [ablation_guided_filter.csv](tables/ablation_guided_filter.csv) | Controlled RGB-Guided Depth Refinement ablation (`use_guided_refinement=False` vs `True`, `r=5, eps=2e-3`) across all 5 real photographs (`near` & `far` focus) for `naive_depth` and `occlusion_layered` (40 rows). |
| [subject_lock_comparison.csv](tables/subject_lock_comparison.csv) | Experiment 5 comparison of Pure Depth-Plane Focus vs. Hybrid AI Subject Focus Lock (`Mask R-CNN + SlimSAM` + Depth-Gated Hole Punch) on `real_04_perspective_motorcycle` and `real_02_tabletop_coffee`. |
| [runtime_benchmark.csv](tables/runtime_benchmark.csv) | Median-of-3 CPU latency profiling across 3 resolutions (`480x320`, `720x480`, `960x640`), reporting cold vs. cached Depth Anything V2 Base & Small inference and all 4 renderers. |

### Key Measured Highlights (Experiment 1 — Overall & Synthetic Full-Reference GT)

| Method | Bleeding (↓) | Halo Grad. (↓) | Sharpness Ratio ($\approx 1$) | Focus PSNR (dB, ↑) | Focus SSIM (↑) | Blur–Depth $\rho$ (↑) | GT DoF PSNR (dB, ↑) | GT DoF SSIM (↑) | Render (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Uniform Blur** | 0.0525 | 0.0513 | 0.115 | 23.22 | 0.6210 | -0.008 | 24.85 | 0.7675 | 7.8 |
| **Naive Depth Blur** | 0.0158 | 0.0123 | 0.934 | **68.06** | **0.9893** | **0.680** | 34.81 | 0.9591 | 93.6 |
| **Occlusion-Aware Layered (Ours)** | **0.0116** | **0.0117** | **0.941** | 59.94 | 0.9840 | 0.631 | **43.08** | **0.9894** | 338.2 |
| **Gather Bokeh (Fast)** | 0.0144 | 0.0151 | 0.933 | 63.95 | 0.9885 | 0.643 | 38.69 | 0.9820 | **139.1** |

**Technical Interpretation:**
- **Full-Reference Ground-Truth DoF Accuracy:** On the 3 synthetic scenes with analytical ground-truth DoF renders (`gt_dof_near.png` / `gt_dof_far.png`), **Occlusion-Aware Layered (Ours)** with unified tent strata + additive foreground coverage achieves **43.08 dB PSNR / 0.9894 SSIM**, outperforming Naive Depth Blur (**34.81 dB / 0.9591 SSIM**, **+8.27 dB** gain) and Uniform Blur (**24.85 dB / 0.7675 SSIM**, **+18.23 dB** gain). Half-resolution pre-filtered **Gather Bokeh (Fast)** achieves **38.69 dB / 0.9820 SSIM** at **139.1 ms** average render time (**2.4× faster** than layered compositing).
- **Synthetic Boundary Fidelity:** On synthetic multi-plane ground truth (`syn_01..03`, exact depth), **Occlusion-Aware Layered (Ours)** cuts **Halo Gradient Error by 46.8%** relative to Naive Depth Blur (`0.0083` vs `0.0156`) and by **89.2%** relative to Uniform Blur (`0.0769`), and cuts Boundary Bleeding from `0.0835` (Uniform) and `0.0301` (Naive) down to `0.0107` (Layered) and `0.0190` (Gather).
- **Occlusion-Aware Metric Definitions:** Every no-reference metric excludes pixels inside a blurred foreground's physical scatter disk (`|p − q| ≤ coc(q)`), and halos/bleeding on the blurred side are scored against a background-only thin-lens disk blur. This was validated by scoring the analytical GT DoF renders themselves: far-focus GT now scores zero bleeding/halo and 100 dB in-focus PSNR (the previous definitions rated GT far-focus at 28.7 dB and worse bleeding than naive blur). On the 5 real photographs, which are scored against the same *estimated* depth, Naive Depth Blur shows lower no-reference bleeding (`0.0072` vs `0.0121`), so the GT-referenced synthetic results remain the decisive accuracy test.
- **RGB-Guided Depth Refinement Ablation (Experiment 2, 5 Real Scenes, `v2-base`, `r=5, eps=2e-3`):** Enabling RGB-guided depth refinement on `occlusion_layered` boosts **In-Focus Sharpness Ratio by +5.0%** (`0.871 → 0.915`) and **In-Focus SSIM** (`0.9677 → 0.9755`), at the cost of slightly higher **Boundary Bleeding** (`0.0108 → 0.0121`) and **Halo Gradient Error** (`0.0130 → 0.0138`): snapping depth edges onto RGB edges moves textured silhouette pixels into the evaluated discontinuity band.
- **Hybrid AI Subject-Aware Focus Lock (Experiment 5):** On angled 3D subjects, Pure Depth-Plane Focus slices thin focal planes across the subject (`34.9%` subject sharpness / `24.25 dB` PSNR on `motorcycle`; `26.2%` sharpness / `27.21 dB` PSNR on `coffee cup`). Enabling **Hybrid Mask R-CNN + SlimSAM Subject Lock with Depth-Gated Hole Punch** raises subject sharpness to **99.7% (`60.91 dB`, +36.66 dB)** on `motorcycle` and **97.2% (`56.09 dB`, +28.88 dB)** on `coffee cup`, while still defocusing the background and enclosed handlebar/fork gaps by **96.0% / 95.9%**.
- **CPU Runtime Scaling (Experiment 4, Median of 3):** Steady-state cold CPU inference for `Depth-Anything-V2-Base` runs in `1086 ms` (`480x320`), `2663 ms` (`720x480`), and `2699 ms` (`960x640`), while `Depth-Anything-V2-Small` (Fast mode) runs **2.4×–2.9× faster** (`370 ms`, `1086 ms`, `1061 ms`). Cached depth lookups + guided filtering execute in **`27.5–122.2 ms`** (**22×–39× faster** than cold `v2-base`), and interactive rendering runs in **`79.2 / 190.7 / 316.4 ms`** for `gather_bokeh` and **`210.3 / 509.2 / 838.2 ms`** for `occlusion_layered` across `480x320`, `720x480`, and `960x640`.

---

## 2. Publication-Ready 300-DPI Figures (`Results/figures/`)

| Figure | Description |
| --- | --- |
| [fig_method_comparison_synthetic.png](figures/fig_method_comparison_synthetic.png) | Multi-panel comparison on `syn_01_layered_cards` (Near Focus): Input RGB, Inferno Depth Map, Signed CoC Map, Uniform Blur, Naive Depth Blur, Occlusion-Aware Layered (Ours), and Gather Bokeh. |
| [fig_method_comparison_real.png](figures/fig_method_comparison_real.png) | Multi-panel comparison on `real_02_tabletop_coffee` (Near Focus) using Depth Anything V2 Base on CPU. |
| [fig_boundary_crops.png](figures/fig_boundary_crops.png) | 3.5× zoomed depth-boundary crops on `syn_01_layered_cards` (Near Focus) visually confirming crisp foreground silhouette preservation in `occlusion_layered`, visible foreground-to-background color bleeding in `naive_depth`, and loss of focal sharpness in `uniform`. |
| [fig_focus_sweep.png](figures/fig_focus_sweep.png) | Two-row visual grid on `real_04_perspective_motorcycle`: Near / Mid / Far focal plane sweep (top) and `f/1.4` → `f/11` aperture sweep (bottom). |
| [fig_bokeh_shapes.png](figures/fig_bokeh_shapes.png) | Full-frame and zoomed specular-highlight comparison (`highlight_boost=1.4`) of Gaussian, Circular Disk, and Hexagonal Blade aperture PSFs on `syn_02_bokeh_lights`. |
| [fig_subject_lock.png](figures/fig_subject_lock.png) | Experiment 5 visual proof of Hybrid AI Subject-Aware Focus Lock (`Mask R-CNN + SlimSAM` + Depth-Gated Hole Punch) vs. Pure Depth-Plane Focus on `real_04_perspective_motorcycle` and `real_02_tabletop_coffee`. |
| [fig_ablation_guided.png](figures/fig_ablation_guided.png) | Three-panel bar chart comparing Raw Depth vs. RGB-Guided Depth (`Boundary Bleeding`, `Halo Gradient Error`, and `In-Focus Sharpness`) across `naive_depth` and `occlusion_layered` on real photographs. |
| [fig_metrics_comparison.png](figures/fig_metrics_comparison.png) | Four-panel quantitative comparison chart (Boundary Bleeding, Halo Gradient Error, In-Focus PSNR, In-Focus Sharpness Ratio). |
| [fig_runtime_scaling.png](figures/fig_runtime_scaling.png) | Dual-panel CPU latency scaling chart comparing interactive refocusing on cached depth (left) and one-time cold `v2-base` vs. `v2-small` inference (right) across `480x320`, `720x480`, and `960x640`. |

---

## 3. Reproducibility Manifest

- [experiment_manifest.json](experiment_manifest.json) records the exact Python/PyTorch/Transformers/OpenCV/NumPy versions, CPU hardware details, model ID (`depth-anything/Depth-Anything-V2-Base-hf`), random seed (`42`), experiment configuration, git commit hash, timestamps, and full aggregated metric payloads.
