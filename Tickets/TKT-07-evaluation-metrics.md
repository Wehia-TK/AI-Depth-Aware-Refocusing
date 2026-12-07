# TKT-07: Quantitative Evaluation Metrics, Ablation Harness & Figure Generators

- **Wave:** 2 (Parallel with TKT-06 and TKT-08)
- **GitFlow Branch:** `feature/tkt-07-evaluation-metrics` (branched from `develop` after Wave 1 merges)
- **Commit Scope:** `eval` (e.g., `feat(eval): implement boundary halo, focus quality metrics and IEEE figure plots`)
- **Dependencies:** TKT-02 (`detect_depth_discontinuities`), TKT-03, TKT-04, TKT-05 merged into `develop` (consumes any `RefocusPipelineProtocol` via dependency injection so it has zero write overlap with TKT-06)

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `Source_Code/evaluation/__init__.py`
  - `Source_Code/evaluation/metrics.py`
  - `Source_Code/evaluation/benchmark.py`
  - `Source_Code/evaluation/plotting.py`
  - `Source_Code/tests/test_evaluation.py`
- **Read-Only:** `Source_Code/refocus/{types,interfaces,config,io_utils}.py`, `refocus/optics/*`, `Assets/*`
- **Forbidden:** Do NOT edit `Source_Code/refocus/pipeline.py`, `Source_Code/app/*`, or write experiment results into `Results/` (that belongs to TKT-09).

## Objective
Build the scientific measurement and plotting library directly aligned with Topic 07's evaluation rubric (*"Boundary artifacts, focus quality, and comparison with uniform blur"*):

1. **Quantitative Metrics (`evaluation/metrics.py`)**:
   - `compute_boundary_bleeding_index(original_rgb, refocused_rgb, depth_map, coc_map, edge_threshold=0.08, band_width=5) -> float`:
     - Uses `detect_depth_discontinuities(depth_map)` to isolate the narrow transition band along foreground/background depth edges.
     - Measures unintended color transfer across the depth discontinuity: on the blurred side adjacent to a sharp foreground object (and on the sharp side adjacent to a blurred background), quantifies chromatic/luminance bleed deviation relative to the expected local side distribution (plus direct MAE against ground-truth DoF inside the boundary band when `gt_dof_rgb` is supplied). Lower = cleaner boundaries!
   - `compute_halo_gradient_error(original_rgb, refocused_rgb, depth_map, coc_map) -> float`:
     - Measures spurious gradient halo / edge-ringing magnitude along the in-focus object silhouette compared to the original sharp silhouette (`|∇I_refocus - ∇I_orig|` on the sharp boundary side). Lower = fewer halo artifacts!
   - `compute_focus_quality(original_rgb, refocused_rgb, coc_map) -> tuple[float, float, float]`:
     - Inside the in-focus mask (`|coc_map| <= 0.5`): computes `(in_focus_sharpness_ratio, in_focus_psnr_db, in_focus_ssim)` where sharpness ratio is `Tenengrad(refocused) / max(Tenengrad(original), eps)` (ideal = `1.0`).
   - `compute_blur_depth_correlation(original_rgb, refocused_rgb, coc_map, grid_size=16) -> float`:
     - Divides image into patches, measures local high-frequency attenuation `1 - sharpness(refocused)/sharpness(original)` vs mean `|coc_map|` per patch, and computes Spearman rank correlation (`scipy.stats.spearmanr`). Higher = stronger depth-dependent blur fidelity!
   - `compute_full_reference_quality(refocused_rgb, gt_dof_rgb) -> tuple[float, float]`:
     - Full-image PSNR (dB) and SSIM (`skimage.metrics`) for synthetic scenes with exact GT DoF.
   - `evaluate_refocus(...) -> MetricReport`: computes all metrics in one standardized call.

2. **Benchmark Runner (`evaluation/benchmark.py`)**:
   - `run_benchmark_suite(pipeline: RefocusPipelineProtocol, dataset_index_path: Path, methods: Sequence[RendererMethod], ...) -> list[MetricReport]`
   - `run_guided_filter_ablation(pipeline: RefocusPipelineProtocol, ...)` comparing `use_guided_refinement=False` vs `True`.
   - `run_runtime_benchmark(pipeline: RefocusPipelineProtocol, resolutions: Sequence[tuple[int, int]])` measuring depth inference vs refocus render time (ms).
   - `save_metrics_csv(reports: Sequence[MetricReport], path: Path)` & `format_markdown_table(reports: Sequence[MetricReport]) -> str` (plus IEEE LaTeX table exporter!).

3. **Publication-Ready Plotting (`evaluation/plotting.py`)**:
   - 300-DPI Matplotlib figures suitable for IEEE two-column layout (`Paper/main.tex`):
     - `generate_comparison_figure(...)`: Input, Depth Map, Signed CoC Map, Uniform Blur, Naive Depth Blur, Occlusion-Aware Layered Bokeh, Gather Bokeh.
     - `generate_boundary_crop_figure(...)`: Side-by-side 3x zoomed crops centered automatically on the strongest depth discontinuity (with colored ROI box on the full image!) clearly showing halo elimination.
     - `generate_focus_sweep_figure(...)`: Same photograph refocused at Near, Mid, and Far focal planes + aperture sweep (`f/1.4`, `f/2.8`, `f/5.6`).
     - `generate_ablation_and_metrics_charts(...)`: Bar/line charts for Boundary Bleeding Index, In-Focus PSNR, Guided Filter Ablation, and Resolution Runtime scaling.

## Acceptance Criteria
- [ ] All metric functions return finite floats and handle degenerate masks (e.g. uniform depth or zero blur) safely without `NaN` or division-by-zero errors.
- [ ] Unit tests in `Source_Code/tests/test_evaluation.py` prove metric discriminability on `synthetic_step_scene`:
  - `UniformBlurRenderer` scores significantly worse on `in_focus_psnr_db` and `in_focus_sharpness_ratio` than `OcclusionLayeredBokehRenderer`.
  - `NaiveDepthBlurRenderer` scores significantly worse on `boundary_bleeding_index` / `halo_gradient_error` than `OcclusionLayeredBokehRenderer`.
- [ ] Plotting helpers render crisp PNGs to `tmp_path` cleanly in headless Agg backend (`matplotlib.use("Agg")`).
