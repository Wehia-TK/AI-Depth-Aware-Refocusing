# TKT-10: Interactive Demonstration Video Script, Recorder & Demo.mp4

- **Wave:** 3 (Parallel with TKT-09)
- **GitFlow Branch:** `feature/tkt-10-demo-video` (branched from `develop` after Wave 2 merges)
- **Commit Scope:** `demo` (e.g., `feat(demo): add automated demo video recorder, storyboard, and Demo.mp4`)
- **Dependencies:** TKT-06, TKT-08 merged into `develop`

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `Source_Code/tools/record_demo.py`
  - `Docs/demo_storyboard.md`
  - `Demo.mp4` (root submission file — target 1080p or 720p H.264 MP4, 1.5–2.5 min, < 25 MB)
- **Read-Only:** `Source_Code/refocus/*`, `Source_Code/app/*`, `Assets/*`
- **Forbidden:** Do NOT edit `Results/*`, `Paper/*`, or `Source_Code/app/*`.

## Objective
Produce the required **1–3 minute `Demo.mp4`** (Section 08 of course guidelines) plus a reproducible Python video generation/recording script (`Source_Code/tools/record_demo.py`) and storyboard (`Docs/demo_storyboard.md`) demonstrating the working system and key visual results clearly.

## Required Demo Storyboard (Target: ~2 minutes, 30 fps, 1280x720)
1. **0:00–0:15 — Title & System Overview**: Project title (Topic 07 — AI-Assisted Depth-Aware Refocusing), pipeline flow (Input -> Depth Anything V2 -> RGB-Guided Filter -> Signed CoC -> Occlusion-Aware Bokeh).
2. **0:15–0:40 — Interactive Click-to-Focus Rack Focus**: Smooth animated rack-focus sweep and point-click demonstration on a real multi-depth photograph (near -> mid -> far focus with live reticle crosshair, depth readout, and CoC heatmap inset).
3. **0:40–1:05 — Aperture & Bokeh Shape Control**: Real-time aperture opening (`f/11` -> `f/1.4`) and circular disk vs hexagonal vs Gaussian bokeh showcase on `syn_02_bokeh_lights` and real scenes.
4. **1:05–1:40 — Boundary Artifact & Baseline Comparison**: Animated split-screen wipe + 3x zoomed boundary loupe comparing **Uniform Blur** vs **Naive Depth Blur** (highlighting color bleeding halo) vs **Proposed Occlusion-Aware Bokeh** (clean sharp edge), plus Guided Filter ON/OFF toggle.
5. **1:40–2:00 — Interactive Studio UI Showcase & Summary**: Live walkthrough/capture of the FastAPI + Canvas web studio with telemetry readout and key quantitative findings.

## Acceptance Criteria
- [ ] `Source_Code/tools/record_demo.py` cleanly generates a crisp 1280x720 30 fps MP4 using OpenCV (`cv2.VideoWriter`) / ffmpeg with clean typography overlays, reticle animations, split-screen wipes, and zoomed boundary insets (and optionally supports screen-capture composition of the live web UI).
- [ ] `Demo.mp4` duration is strictly between 60 and 180 seconds, plays cleanly in standard media players, and stays compact enough for zip submission (< 30 MB).
- [ ] `Docs/demo_storyboard.md` documents scene timings, talking points for the live instructor discussion (Section 09), and exact regeneration command.
