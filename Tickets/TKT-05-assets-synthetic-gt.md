# TKT-05: Curated Test Dataset & Synthetic Ground-Truth Scene Generator

- **Wave:** 1 (Parallel)
- **GitFlow Branch:** `feature/tkt-05-assets-synthetic-gt` (branched from `develop`)
- **Commit Scope:** `assets` (e.g., `feat(assets): add synthetic ground-truth scenes and real asset manifest`)
- **Dependencies:** Wave 0 contracts only (`refocus/config.py`, `refocus/io_utils.py`)

## File Ownership (Conflict-Free Boundary)
- **Owned Paths (Write ONLY here):**
  - `Assets/**` (replaces placeholder `Assets/README.md`)
  - `Source_Code/tools/generate_synthetic_scenes.py`
  - `Source_Code/tools/fetch_real_assets.py`
  - `Source_Code/tests/test_assets.py`
- **Read-Only:** `Source_Code/refocus/config.py`, `io_utils.py`
- **Forbidden:** Do NOT edit `Source_Code/tools/__init__.py` or core `refocus/` modules.

## Objective
Build a reproducible, zero-copyright-risk test suite in `Assets/` combining:
1. **Deterministic Synthetic Multi-Plane Ground-Truth Scenes** (generated via `Source_Code/tools/generate_synthetic_scenes.py`) where BOTH exact ground-truth depth maps AND exact reference physically-composited DoF renders (`gt_dof_near.png`, `gt_dof_far.png`) are mathematically known — enabling objective full-reference PSNR/SSIM and boundary-bleeding evaluation!
2. **Real-World Diverse Photography Set** (in `Assets/real/` + reproducible acquisition script `Source_Code/tools/fetch_real_assets.py` using CC0/Public-Domain/Wikimedia-Commons/Unsplash-open-license or skimage sample images with documented attribution and licenses).

## Required Scenes
### A. Synthetic Ground-Truth Scenes (`Assets/synthetic/`, 640x480 or 768x512, deterministic seed)
Generate at least **3 rich synthetic scenes**:
1. `syn_01_layered_cards`: 3 crisp textured depth planes (near `d=0.92`, mid `d=0.52`, far `d=0.12`) with high-frequency stripes, checkerboard, geometric shapes, and strong color contrast across boundaries (ultimate stress test for foreground/background bleeding!).
2. `syn_02_bokeh_lights`: Dark foreground silhouette (`d=0.88`) against a night-like background (`d=0.10`) containing bright circular point-light specular highlights (tests circular/hexagonal bokeh shape and highlight boost!).
3. `syn_03_depth_ramp`: Continuous depth corridor/ramp (`d` from `0.05` to `0.95`) with vertical texture markers plus an overlapping sharp foreground pillar (`d=0.90`) (tests smooth focus roll-off AND sharp occlusion simultaneously!).

For EACH synthetic scene, save:
- `image.png` (sharp all-in-focus RGB input)
- `gt_depth.npy` (`float32`, `(H, W)`, `[0, 1]`, `1=near`)
- `gt_depth_vis.png` (Inferno colormap preview)
- `gt_dof_near.png` & `gt_dof_far.png` (exact per-plane analytically blurred & back-to-front alpha-composited reference DoF renders computed from the known separate scene layers before flattening — true ground-truth occlusion!)
- `metadata.json` (scene description, `near_focus_depth`, `far_focus_depth`, `mid_focus_depth`, reference `max_blur_radius`, `aperture`, `focal_range`)

### B. Real-World Scenes (`Assets/real/`, 4–5 diverse photographs, resized cleanly to max side 1024px)
Cover diverse visual challenges:
- Portrait / foreground subject with clear background separation
- Multi-depth tabletop / objects at near, mid, and far distances
- Street / architectural perspective with continuous depth gradient
- Fine edges / foliage or high-contrast silhouette
Document exact source URL, author, license, and SHA256 checksum for every real image in `Assets/MANIFEST.md` and `Assets/dataset_index.json`. If offline during generation, `fetch_real_assets.py` must handle graceful download + verification, and we should include CC0/public-domain assets directly in `Assets/real/` if small (< 2 MB total) so `Assets/` works out of the box!

## Acceptance Criteria
- [ ] Running `py -3.12 Source_Code/tools/generate_synthetic_scenes.py` deterministically regenerates all 3 synthetic scenes with `image.png`, `gt_depth.npy`, `gt_dof_near.png`, `gt_dof_far.png`, and `metadata.json`.
- [ ] `Assets/dataset_index.json` lists all synthetic and real scenes with standardized fields (`scene_id`, `category`, `image_path`, `gt_depth_path`, `focus_presets`, `license`).
- [ ] `Assets/MANIFEST.md` documents every asset's origin, license, resolution, and reproduction command.
- [ ] `Source_Code/tests/test_assets.py` validates synthetic generation, file existence, shapes, depth ranges `[0, 1]`, and JSON schema, and passes offline.
