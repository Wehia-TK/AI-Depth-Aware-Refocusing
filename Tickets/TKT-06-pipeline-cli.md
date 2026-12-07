# TKT-06: Unified Refocus Pipeline, Renderer Registry & CLI

- **Wave:** 2 (Parallel with TKT-07 and TKT-08)
- **GitFlow Branch:** `feature/tkt-06-pipeline-cli` (branched from `develop` after Wave 1 merges)
- **Commit Scope:** `pipeline` (e.g., `feat(pipeline): wire unified RefocusPipeline, renderer registry, and CLI`)
- **Dependencies:** TKT-01, TKT-02, TKT-03, TKT-04 merged into `develop`

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `Source_Code/refocus/renderers/registry.py`
  - `Source_Code/refocus/pipeline.py`
  - `Source_Code/cli.py`
  - `Source_Code/tests/test_pipeline.py`
- **Read-Only:** `Source_Code/refocus/{types,interfaces,config,io_utils}.py`, `refocus/depth/*`, `refocus/optics/*`, `refocus/renderers/{baselines,kernels,occlusion_bokeh}.py`
- **Forbidden:** Do NOT edit `Source_Code/evaluation/*`, `Source_Code/app/*`, `Assets/*`, or `Results/*`.

## Objective
Connect all Wave 1 modules into a clean, ergonomic, well-tested `RefocusPipeline` facade (implementing `RefocusPipelineProtocol`) and a complete command-line interface (`Source_Code/cli.py`) for single-image refocusing, method comparisons, and batch processing.

## Required Components
1. **Renderer Registry (`Source_Code/refocus/renderers/registry.py`)**:
   - `get_renderer(method: RendererMethod) -> RefocusRenderer`: returns concrete renderer instance for `"uniform"`, `"naive_depth"`, `"occlusion_layered"`, `"gather_bokeh"` (raises `ValueError` for unknown names).
   - `list_renderers() -> list[str]`: returns canonical ordered list of registered methods.
2. **Unified Pipeline (`Source_Code/refocus/pipeline.py`)**:
   - `RefocusPipeline(depth_estimator=None, depth_refiner=None, coc_engine=None, model_key="v2-small", device="auto")` implementing `RefocusPipelineProtocol`:
     - Defaults to `DepthAnythingV2Estimator`, `GuidedDepthRefiner`, and `ThinLensCoCEngine`.
     - `estimate_depth(image_rgb, *, cache_key=None, refine=True, guided_radius=8, guided_eps=1e-3) -> DepthResult`
     - `refocus(image_rgb, params, *, depth_result=None, cache_key=None) -> RefocusResult`:
       - If `params.focus_point is not None`, resolves `focus_depth = sample_focus_depth(active_depth, x, y)`.
       - Selects raw vs refined depth strictly according to `params.use_guided_refinement` (essential for the guided-filter ablation study!).
       - Computes `coc_map` via `CoCEngine` and dispatches to the requested `RefocusRenderer`.
     - `compare_methods(image_rgb, params, methods, *, depth_result=None) -> dict[str, RefocusResult]`: estimates depth once and renders all requested methods cleanly.
     - `available_methods() -> list[str]`
3. **Command-Line Interface (`Source_Code/cli.py`)**:
   - `python Source_Code/cli.py refocus --input <img.jpg> --output <out.png> [--focus-depth 0.8 | --focus-point 320 240] [--aperture 1.2] [--max-blur 24] [--shape disk] [--method occlusion_layered] [--no-guided-refinement] [--save-maps]`
   - `python Source_Code/cli.py compare --input <img.jpg> --output-dir <dir> [--focus-depth 0.85] [--methods uniform naive_depth occlusion_layered gather_bokeh]`
   - Supports `--mock-depth` flag for fast CI/smoke testing without model downloads.

## Acceptance Criteria
- [ ] `isinstance(RefocusPipeline(depth_estimator=MockDepthEstimator()), RefocusPipelineProtocol)` is `True`.
- [ ] `refocus()` correctly respects `focus_point`, `use_guided_refinement=False` vs `True`, and all 4 renderer methods.
- [ ] CLI `refocus` and `compare` subcommands execute cleanly end-to-end with `--mock-depth` and write valid PNG outputs (plus optional depth/CoC visualizations).
- [ ] `Source_Code/tests/test_pipeline.py` tests registry lookup, pipeline orchestration, focus-point sampling, guided-refinement toggle, `compare_methods`, and CLI invocations.
