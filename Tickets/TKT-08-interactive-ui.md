# TKT-08: Interactive Web Refocusing Studio (FastAPI + HTML5 Canvas)

- **Wave:** 2 (Parallel with TKT-06 and TKT-07)
- **GitFlow Branch:** `feature/tkt-08-interactive-ui` (branched from `develop`)
- **Commit Scope:** `ui` (e.g., `feat(ui): build FastAPI backend and interactive click-to-refocus canvas studio`)
- **Dependencies:** Wave 0 contracts (`RefocusPipelineProtocol`, `FocusParams`, `io_utils`) — accepts injected pipeline in `create_app(pipeline=...)` and lazily imports `RefocusPipeline` at runtime in `run_app.py`.

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `Source_Code/app/__init__.py`
  - `Source_Code/app/server.py`
  - `Source_Code/app/static/index.html`
  - `Source_Code/app/static/styles.css`
  - `Source_Code/app/static/app.js`
  - `Source_Code/run_app.py`
  - `Source_Code/tests/test_app.py`
- **Read-Only:** `Source_Code/refocus/{types,interfaces,config,io_utils}.py`, `Assets/*`
- **Forbidden:** Do NOT edit `Source_Code/refocus/*` or `Source_Code/evaluation/*`.

## Objective
Deliver a polished, responsive, zero-build-step interactive refocusing web application (`python Source_Code/run_app.py`) tailored for live instructor demonstration (Section 09) and `Demo.mp4` recording (TKT-10).

## Required Features
### 1. FastAPI Backend (`Source_Code/app/server.py`)
- `create_app(pipeline: RefocusPipelineProtocol | None = None, assets_dir: Path = ASSETS_DIR) -> FastAPI`
- Endpoints:
  - `GET /` -> serves `index.html` and static assets (`/static/*`)
  - `GET /api/health` -> returns status, device, model name, and available renderer methods
  - `GET /api/samples` -> lists sample images discovered under `Assets/real/` and `Assets/synthetic/*/image.png`
  - `POST /api/session/upload` (multipart file upload) & `POST /api/session/sample` (`{sample_id}`) -> loads image (clamped to `DEFAULT_MAX_IMAGE_SIDE`), runs depth estimation ONCE (cached in session store), returns `{session_id, width, height, depth_ms, model_name, device, original_b64, raw_depth_b64, refined_depth_b64}`
  - `POST /api/refocus` -> accepts `{session_id, focus_depth, focus_x, focus_y, aperture, max_blur_radius, focal_range, bokeh_shape, num_layers, highlight_boost, use_guided_refinement, method}` -> runs refocusing using cached depth and returns `{image_b64, coc_b64, resolved_focus_depth, render_ms, method}`
  - `POST /api/compare` -> renders up to 4 methods (`uniform`, `naive_depth`, `occlusion_layered`, `gather_bokeh`) at current settings for instant side-by-side comparison!

### 2. Interactive Frontend (`Source_Code/app/static/`)
Modern, dark-themed computational photography studio (pure HTML5/CSS/JS — zero Node build step required):
- **Click-to-Focus Canvas**: click anywhere on the photo to lock focus onto that object; displays animated reticle crosshair + live pixel coordinates & sampled disparity value.
- **Real-Time Optical Controls**:
  - Focal Depth slider (`0.00` Far — `1.00` Near) synced with canvas click
  - Aperture / f-stop slider (`f/1.2` to `f/16`) + Max Blur Radius slider + Focal Range (DoF thickness) slider
  - Renderer selector (`Occlusion-Aware Layered`, `Gather Bokeh`, `Naive Depth Blur`, `Uniform Blur`)
  - Bokeh Aperture Shape (`Circular Disk`, `Hexagonal`, `Gaussian`) + Specular Highlight Boost slider
  - **RGB-Guided Depth Refinement toggle** (for live edge-refinement ablation demo!)
- **Inspection & Comparison Modes**:
  - **Single View** (Refocused result)
  - **Split-Screen Curtain** (draggable vertical divider comparing Original or Uniform Blur vs Active Refocus)
  - **2x2 Method Comparison Grid** (Uniform vs Naive Depth vs Occlusion-Aware vs Gather)
  - **Optical Maps Overlay** (Refined Depth Map / Raw Depth Map / Signed CoC Heatmap)
  - **Interactive 3x Boundary Magnifier Loupe** (hover toggle to zoom into depth boundaries and inspect halo suppression live!)
- **Live Telemetry Bar**: Depth latency (ms), Refocus latency (ms), Active Device (CUDA/CPU), Image Resolution, and **Download Refocused PNG** button.

### 3. Launcher (`Source_Code/run_app.py`)
- CLI flags: `--host 127.0.0.1`, `--port 8000`, `--model v2-small`, `--device auto`, `--mock-depth` (for offline testing).

## Acceptance Criteria
- [ ] `Source_Code/tests/test_app.py` uses FastAPI `TestClient` with a lightweight mock `RefocusPipelineProtocol` to test `/api/health`, `/api/samples`, `/api/session/upload`, `/api/refocus` (both click coordinates and slider depth), `/api/compare`, and error handling (404 unknown session, 422 invalid params) cleanly offline.
- [ ] UI renders cleanly with zero console errors and debounced slider requests so dragging feels smooth and responsive.
