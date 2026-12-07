# Assets Directory

Curated test dataset for **Topic 07: Monocular Depth-Based Computational Refocusing** (managed by **TKT-05**).

## Structure

- `synthetic/` — 3 deterministic multi-plane ground-truth scenes (`640×480`) with exact `gt_depth.npy`, `gt_depth_vis.png`, analytically composited `gt_dof_near.png` & `gt_dof_far.png`, and `metadata.json`:
  - `syn_01_layered_cards` — 3 high-contrast textured planes (`d = 0.92, 0.52, 0.12`) for occlusion & boundary-bleeding evaluation.
  - `syn_02_bokeh_lights` — Dark foreground silhouette (`d = 0.88`) against twilight point-light speculars (`d = 0.10`) for bokeh shape & highlight evaluation.
  - `syn_03_depth_ramp` — Continuous depth corridor (`d ∈ [0.05, 0.95]`) overlapped by a sharp foreground pillar (`d = 0.90`).
- `real/` — 5 diverse open-license real-world photographs (~486 KB total) spanning portrait, tabletop, fine fur/whisker edges, cluttered workshop perspective, and high-contrast outdoor silhouette.
- [`dataset_index.json`](dataset_index.json) — Machine-readable index consumed by evaluation (`TKT-07`) and the interactive studio (`TKT-08`).
- [`MANIFEST.md`](MANIFEST.md) — Full attribution, licenses, resolutions, SHA-256 checksums, and reproduction commands.

## Regeneration & Verification

```powershell
py -3.12 Source_Code/tools/generate_synthetic_scenes.py
py -3.12 Source_Code/tools/fetch_real_assets.py
py -3.12 Source_Code/tools/fetch_real_assets.py --verify
```
