# Dataset Manifest (Topic 07 — Monocular Depth-Based Computational Refocusing)

Managed by **TKT-05** (`feature/tkt-05-assets-synthetic-gt`).
Machine-readable index: [`Assets/dataset_index.json`](dataset_index.json).

## Reproduction Commands

```powershell
# 1. Regenerate deterministic synthetic ground-truth scenes (Assets/synthetic/)
py -3.12 Source_Code/tools/generate_synthetic_scenes.py

# 2. Populate/verify real-world test photographs and rebuild index + manifest
py -3.12 Source_Code/tools/fetch_real_assets.py

# 3. Verify checksums & file integrity offline
py -3.12 Source_Code/tools/fetch_real_assets.py --verify
```

## 1. Synthetic Multi-Plane Ground-Truth Scenes (`Assets/synthetic/`)

Each scene includes `image.png`, `gt_depth.npy` (`float32`, `[0, 1]`, `1=near`),
`gt_depth_vis.png` (Inferno colormap), analytically composited `gt_dof_near.png` &
`gt_dof_far.png`, and `metadata.json`.

| Scene ID | Resolution | Focus Presets (near / mid / far) | Ref Blur (`R_max`, `A`, `δ`) | License | Description |
| --- | --- | --- | --- | --- | --- |
| `syn_01_layered_cards` | 640×480 | `0.92` / `0.52` / `0.12` | `20.0, 1.0, 0.05` | CC0-1.0 (Generated) | Three crisp textured depth planes (near=0.92, mid=0.52, far=0.12) with high-frequency stripes, checkerboards, and strong color contrast across boundaries. |
| `syn_02_bokeh_lights` | 640×480 | `0.88` / `0.48` / `0.10` | `22.0, 1.0, 0.05` | CC0-1.0 (Generated) | Dark foreground architectural silhouette (d=0.88) over a twilight night background (d=0.10) with 28 bright circular point-light specular highlights. |
| `syn_03_depth_ramp` | 640×480 | `0.90` / `0.50` / `0.15` | `20.0, 1.0, 0.05` | CC0-1.0 (Generated) | Continuous horizontal depth ramp (d from 0.05 to 0.95) with vertical texture markers and an overlapping sharp foreground terracotta pillar (d=0.90). |

## 2. Real-World Diverse Photography Set (`Assets/real/`, 486.4 KB total)

| Scene ID | File | Resolution | Size | Author | License | SHA-256 (first 16 hex) |
| --- | --- | --- | --- | --- | --- | --- |
| `real_01_portrait_astronaut` | `real_01_portrait_astronaut.jpg` | 512×512 | 97.0 KB | NASA (via scikit-image) | Public Domain (NASA) | `011901a3f9084e22…` |
| `real_02_tabletop_coffee` | `real_02_tabletop_coffee.jpg` | 600×400 | 102.3 KB | Rachel Michetti (via scikit-image) | CC0 1.0 Universal (Public Domain) | `80e2b46bbd310f21…` |
| `real_03_fine_edges_chelsea` | `real_03_fine_edges_chelsea.jpg` | 451×300 | 49.0 KB | Stefan van der Walt (via scikit-image) | CC0 1.0 Universal (Public Domain) | `e8605ae62ddd946b…` |
| `real_04_perspective_motorcycle` | `real_04_perspective_motorcycle.jpg` | 741×500 | 166.0 KB | Daniel Scharstein et al., Middlebury Stereo 2014 (via scikit-image) | CC-BY-4.0 | `756f5fd6423e1875…` |
| `real_05_silhouette_rocket` | `real_05_silhouette_rocket.jpg` | 640×427 | 72.3 KB | NASA (via scikit-image) | Public Domain (NASA) | `2d3d62a61bf417fd…` |

### Real-World Scene Details & Full SHA-256 Checksums

- **`real_01_portrait_astronaut`** — *Portrait / foreground subject with clear background separation*
  - Source: https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut
  - Author / License: NASA (via scikit-image) — **Public Domain (NASA)**
  - SHA-256: `011901a3f9084e22497e2b27642b44a39e8965c4c2febc5ddf2c3ccf298c8787`
- **`real_02_tabletop_coffee`** — *Multi-depth tabletop / objects at near, mid, and far distances*
  - Source: https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee
  - Author / License: Rachel Michetti (via scikit-image) — **CC0 1.0 Universal (Public Domain)**
  - SHA-256: `80e2b46bbd310f215a6381ceac2ef7a403c23874ec48b3637cd74177e31ed4ea`
- **`real_03_fine_edges_chelsea`** — *Fine edges / fur and whiskers high-frequency silhouette*
  - Source: https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea
  - Author / License: Stefan van der Walt (via scikit-image) — **CC0 1.0 Universal (Public Domain)**
  - SHA-256: `e8605ae62ddd946bef56bba73435937edcab675f8ef20cdcee29fdbf2d94045f`
- **`real_04_perspective_motorcycle`** — *Continuous perspective depth gradient & cluttered multi-object occlusions*
  - Source: https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.stereo_motorcycle
  - Author / License: Daniel Scharstein et al., Middlebury Stereo 2014 (via scikit-image) — **CC-BY-4.0**
  - SHA-256: `756f5fd6423e187549704729857b05c9c22d23ecd13c0582547fe146822d73ab`
- **`real_05_silhouette_rocket`** — *High-contrast architectural / outdoor silhouette against sky*
  - Source: https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.rocket
  - Author / License: NASA (via scikit-image) — **Public Domain (NASA)**
  - SHA-256: `2d3d62a61bf417fd93253df812c357b86fdfcd50d74b4280ae252455fe7064db`
