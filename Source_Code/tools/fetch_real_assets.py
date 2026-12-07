"""Populate & verify curated real-world test photographs and build dataset index/manifest (TKT-05).

Uses verified open-license real-world photographs bundled with ``scikit-image``
(Public Domain / CC0 / CC-BY-4.0) so acquisition is 100% deterministic, offline-safe,
and zero-copyright-risk, while keeping ``Assets/real/`` compact (< 2 MB total).

Also rebuilds ``Assets/dataset_index.json`` and ``Assets/MANIFEST.md`` to match the
exact files on disk (both synthetic and real scenes).

Usage:
    py -3.12 Source_Code/tools/fetch_real_assets.py
    py -3.12 Source_Code/tools/fetch_real_assets.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import skimage.data as skdata

# Ensure Source_Code is importable when executed directly as a script
_THIS_FILE = Path(__file__).resolve()
_SOURCE_DIR = _THIS_FILE.parent.parent
if str(_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(_SOURCE_DIR))

from refocus.config import ASSETS_DIR, REPO_ROOT

MAX_REAL_SIDE: int = 1024
JPEG_QUALITY: int = 95


@dataclass(frozen=True)
class RealAssetSpec:
    """Declarative specification for one curated real-world test photograph."""

    scene_id: str
    filename: str
    skimage_loader: str
    challenge: str
    description: str
    author: str
    license: str
    source_url: str
    focus_presets: dict[str, float]


REAL_ASSET_SPECS: tuple[RealAssetSpec, ...] = (
    RealAssetSpec(
        scene_id="real_01_portrait_astronaut",
        filename="real_01_portrait_astronaut.jpg",
        skimage_loader="astronaut",
        challenge="Portrait / foreground subject with clear background separation",
        description=(
            "Portrait of NASA astronaut Eileen Collins in foreground against a recessed "
            "space-shuttle backdrop; tests foreground portrait isolation and halo suppression."
        ),
        author="NASA (via scikit-image)",
        license="Public Domain (NASA)",
        source_url="https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut",
        focus_presets={"near": 0.85, "mid": 0.50, "far": 0.15},
    ),
    RealAssetSpec(
        scene_id="real_02_tabletop_coffee",
        filename="real_02_tabletop_coffee.jpg",
        skimage_loader="coffee",
        challenge="Multi-depth tabletop / objects at near, mid, and far distances",
        description=(
            "Close-up tabletop photograph of a coffee cup on a saucer with recessed table "
            "and background; tests multi-depth tabletop transitions and curved rim edges."
        ),
        author="Rachel Michetti (via scikit-image)",
        license="CC0 1.0 Universal (Public Domain)",
        source_url="https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee",
        focus_presets={"near": 0.88, "mid": 0.52, "far": 0.12},
    ),
    RealAssetSpec(
        scene_id="real_03_fine_edges_chelsea",
        filename="real_03_fine_edges_chelsea.jpg",
        skimage_loader="chelsea",
        challenge="Fine edges / fur and whiskers high-frequency silhouette",
        description=(
            "Close-up cat portrait featuring delicate whiskers and fine fur edges against a "
            "softer background; stress-tests guided depth refinement on thin structures."
        ),
        author="Stefan van der Walt (via scikit-image)",
        license="CC0 1.0 Universal (Public Domain)",
        source_url="https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea",
        focus_presets={"near": 0.86, "mid": 0.50, "far": 0.14},
    ),
    RealAssetSpec(
        scene_id="real_04_perspective_motorcycle",
        filename="real_04_perspective_motorcycle.jpg",
        skimage_loader="stereo_motorcycle",
        challenge="Continuous perspective depth gradient & cluttered multi-object occlusions",
        description=(
            "Middlebury 2014 indoor workshop motorcycle scene spanning near handlebars/wheel "
            "to mid-ground frame and far cluttered shelves; tests complex occlusion boundaries."
        ),
        author="Daniel Scharstein et al., Middlebury Stereo 2014 (via scikit-image)",
        license="CC-BY-4.0",
        source_url="https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.stereo_motorcycle",
        focus_presets={"near": 0.85, "mid": 0.48, "far": 0.12},
    ),
    RealAssetSpec(
        scene_id="real_05_silhouette_rocket",
        filename="real_05_silhouette_rocket.jpg",
        skimage_loader="rocket",
        challenge="High-contrast architectural / outdoor silhouette against sky",
        description=(
            "Outdoor rocket launch photograph with sharp structural silhouette, bright exhaust "
            "plume highlights, and distant sky; tests high-contrast edges and specular bokeh."
        ),
        author="NASA (via scikit-image)",
        license="Public Domain (NASA)",
        source_url="https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.rocket",
        focus_presets={"near": 0.82, "mid": 0.48, "far": 0.10},
    ),
)


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_skimage_rgb(loader_name: str) -> np.ndarray:
    """Load an RGB uint8 image from ``skimage.data``."""
    fn = getattr(skdata, loader_name, None)
    if fn is None:
        raise ValueError(f"Unknown skimage.data loader: {loader_name}")
    data = fn()
    if loader_name == "stereo_motorcycle":
        # Returns (left_rgb, right_rgb, disp)
        img = data[0]
    else:
        img = data
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[..., :3], dtype=np.uint8)


def _resize_max_side(rgb_u8: np.ndarray, max_side: int = MAX_REAL_SIDE) -> np.ndarray:
    """Cleanly downscale an RGB uint8 image if its longest side exceeds ``max_side``."""
    h, w = rgb_u8.shape[:2]
    if max(h, w) <= max_side:
        return rgb_u8
    scale = max_side / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb_u8, (new_w, new_h), interpolation=cv2.INTER_AREA)


def populate_real_assets(
    real_dir: Path | None = None,
    *,
    max_side: int = MAX_REAL_SIDE,
    overwrite: bool = True,
) -> list[dict[str, Any]]:
    """Save curated real photographs to ``Assets/real/`` and return their index records."""
    target_dir = Path(real_dir) if real_dir is not None else (ASSETS_DIR / "real")
    target_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    for spec in REAL_ASSET_SPECS:
        out_path = target_dir / spec.filename
        if overwrite or not out_path.exists():
            rgb = _resize_max_side(_load_skimage_rgb(spec.skimage_loader), max_side=max_side)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            ok = cv2.imwrite(str(out_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise OSError(f"Failed to write real asset to: {out_path}")
            h, w = rgb.shape[:2]
        else:
            bgr = cv2.imread(str(out_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Unreadable real asset: {out_path}")
            h, w = bgr.shape[:2]

        digest = sha256_file(out_path)
        size_bytes = out_path.stat().st_size
        records.append(
            {
                "scene_id": spec.scene_id,
                "category": "real",
                "challenge": spec.challenge,
                "description": spec.description,
                "image_path": _to_repo_posix(out_path),
                "gt_depth_path": None,
                "resolution": [int(w), int(h)],
                "file_size_bytes": int(size_bytes),
                "focus_presets": dict(spec.focus_presets),
                "author": spec.author,
                "license": spec.license,
                "source_url": spec.source_url,
                "sha256": digest,
            }
        )
    return records


def _to_repo_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def collect_synthetic_records(synthetic_dir: Path) -> list[dict[str, Any]]:
    """Scan ``Assets/synthetic/*/metadata.json`` and construct standardized index entries."""
    records: list[dict[str, Any]] = []
    if not synthetic_dir.exists():
        return records

    for scene_dir in sorted(p for p in synthetic_dir.iterdir() if p.is_dir()):
        meta_path = scene_dir / "metadata.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        scene_id = str(meta["scene_id"])
        img_path = scene_dir / "image.png"
        gt_depth_path = scene_dir / "gt_depth.npy"
        gt_depth_vis_path = scene_dir / "gt_depth_vis.png"
        gt_dof_near_path = scene_dir / "gt_dof_near.png"
        gt_dof_far_path = scene_dir / "gt_dof_far.png"

        records.append(
            {
                "scene_id": scene_id,
                "category": "synthetic",
                "description": str(meta["description"]),
                "image_path": _to_repo_posix(img_path),
                "gt_depth_path": _to_repo_posix(gt_depth_path),
                "gt_depth_vis_path": _to_repo_posix(gt_depth_vis_path),
                "gt_dof_near_path": _to_repo_posix(gt_dof_near_path),
                "gt_dof_far_path": _to_repo_posix(gt_dof_far_path),
                "metadata_path": _to_repo_posix(meta_path),
                "resolution": [int(meta["width"]), int(meta["height"])],
                "focus_presets": {
                    "near": float(meta["near_focus_depth"]),
                    "mid": float(meta["mid_focus_depth"]),
                    "far": float(meta["far_focus_depth"]),
                },
                "reference_optics": {
                    "max_blur_radius": float(meta["max_blur_radius"]),
                    "aperture": float(meta["aperture"]),
                    "focal_range": float(meta["focal_range"]),
                    "bokeh_shape": str(meta.get("bokeh_shape", "disk")),
                },
                "license": "CC0-1.0 (Generated)",
            }
        )
    return records


def build_dataset_index(
    assets_dir: Path | None = None,
    real_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble and write ``Assets/dataset_index.json`` from disk state."""
    base = Path(assets_dir) if assets_dir is not None else ASSETS_DIR
    syn_records = collect_synthetic_records(base / "synthetic")
    if real_records is None:
        real_records = populate_real_assets(base / "real", overwrite=False)

    index_obj: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_by": "TKT-05",
        "counts": {
            "synthetic": len(syn_records),
            "real": len(real_records),
            "total": len(syn_records) + len(real_records),
        },
        "scenes": syn_records + real_records,
    }
    index_path = base / "dataset_index.json"
    index_path.write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")
    return index_obj


def write_manifest(index_obj: dict[str, Any], assets_dir: Path | None = None) -> Path:
    """Render ``Assets/MANIFEST.md`` from the verified dataset index."""
    base = Path(assets_dir) if assets_dir is not None else ASSETS_DIR
    syn_scenes = [s for s in index_obj["scenes"] if s["category"] == "synthetic"]
    real_scenes = [s for s in index_obj["scenes"] if s["category"] == "real"]
    total_real_kb = sum(int(s.get("file_size_bytes", 0)) for s in real_scenes) / 1024.0

    lines: list[str] = [
        "# Dataset Manifest (Topic 07 — Monocular Depth-Based Computational Refocusing)",
        "",
        "Managed by **TKT-05** (`feature/tkt-05-assets-synthetic-gt`).",
        "Machine-readable index: [`Assets/dataset_index.json`](dataset_index.json).",
        "",
        "## Reproduction Commands",
        "",
        "```powershell",
        "# 1. Regenerate deterministic synthetic ground-truth scenes (Assets/synthetic/)",
        "py -3.12 Source_Code/tools/generate_synthetic_scenes.py",
        "",
        "# 2. Populate/verify real-world test photographs and rebuild index + manifest",
        "py -3.12 Source_Code/tools/fetch_real_assets.py",
        "",
        "# 3. Verify checksums & file integrity offline",
        "py -3.12 Source_Code/tools/fetch_real_assets.py --verify",
        "```",
        "",
        "## 1. Synthetic Multi-Plane Ground-Truth Scenes (`Assets/synthetic/`)",
        "",
        "Each scene includes `image.png`, `gt_depth.npy` (`float32`, `[0, 1]`, `1=near`),",
        "`gt_depth_vis.png` (Inferno colormap), analytically composited `gt_dof_near.png` &",
        "`gt_dof_far.png`, and `metadata.json`.",
        "",
        "| Scene ID | Resolution | Focus Presets (near / mid / far) | Ref Blur (`R_max`, `A`, `δ`) | License | Description |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for s in syn_scenes:
        w, h = s["resolution"]
        fp = s["focus_presets"]
        opt = s.get("reference_optics", {})
        opt_str = (
            f"{opt.get('max_blur_radius', '-')}, {opt.get('aperture', '-')}, {opt.get('focal_range', '-')}"
        )
        lines.append(
            f"| `{s['scene_id']}` | {w}×{h} | `{fp['near']:.2f}` / `{fp['mid']:.2f}` / `{fp['far']:.2f}` "
            f"| `{opt_str}` | {s['license']} | {s['description']} |"
        )

    lines.extend(
        [
            "",
            f"## 2. Real-World Diverse Photography Set (`Assets/real/`, {total_real_kb:.1f} KB total)",
            "",
            "| Scene ID | File | Resolution | Size | Author | License | SHA-256 (first 16 hex) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in real_scenes:
        w, h = r["resolution"]
        kb = int(r.get("file_size_bytes", 0)) / 1024.0
        fname = Path(r["image_path"]).name
        sha_short = str(r["sha256"])[:16]
        lines.append(
            f"| `{r['scene_id']}` | `{fname}` | {w}×{h} | {kb:.1f} KB | {r['author']} "
            f"| {r['license']} | `{sha_short}…` |"
        )

    lines.extend(
        [
            "",
            "### Real-World Scene Details & Full SHA-256 Checksums",
            "",
        ]
    )
    for r in real_scenes:
        lines.append(f"- **`{r['scene_id']}`** — *{r['challenge']}*")
        lines.append(f"  - Source: {r['source_url']}")
        lines.append(f"  - Author / License: {r['author']} — **{r['license']}**")
        lines.append(f"  - SHA-256: `{r['sha256']}`")

    manifest_path = base / "MANIFEST.md"
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_path


def verify_assets(assets_dir: Path | None = None) -> list[str]:
    """Verify every file and SHA-256 checksum listed in ``Assets/dataset_index.json``."""
    base = Path(assets_dir) if assets_dir is not None else ASSETS_DIR
    index_path = base / "dataset_index.json"
    if not index_path.exists():
        return [f"Missing dataset index: {index_path}"]

    errors: list[str] = []
    data = json.loads(index_path.read_text(encoding="utf-8"))
    for entry in data.get("scenes", []):
        img_path = REPO_ROOT / entry["image_path"]
        if not img_path.exists():
            errors.append(f"Missing image: {entry['image_path']}")
            continue
        if entry["category"] == "real":
            expected_sha = entry.get("sha256")
            actual_sha = sha256_file(img_path)
            if expected_sha and actual_sha != expected_sha:
                errors.append(
                    f"SHA-256 mismatch for {entry['scene_id']}: expected {expected_sha}, got {actual_sha}"
                )
        elif entry["category"] == "synthetic":
            for key in ("gt_depth_path", "gt_depth_vis_path", "gt_dof_near_path", "gt_dof_far_path", "metadata_path"):
                rel = entry.get(key)
                if not rel or not (REPO_ROOT / rel).exists():
                    errors.append(f"Missing synthetic artifact {key} for {entry['scene_id']}: {rel}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch/verify real test assets and build dataset manifest.")
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=ASSETS_DIR,
        help="Root Assets directory (default: Assets/).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify existing files and SHA-256 checksums without rewriting.",
    )
    args = parser.parse_args(argv)

    if args.verify:
        errors = verify_assets(args.assets_dir)
        if errors:
            for err in errors:
                print(f"[FAIL] {err}", file=sys.stderr)
            return 1
        print("[OK] All assets and SHA-256 checksums verified.")
        return 0

    real_records = populate_real_assets(args.assets_dir / "real", overwrite=True)
    for rec in real_records:
        print(
            f"[OK] Saved {rec['scene_id']} ({rec['resolution'][0]}x{rec['resolution'][1]}, "
            f"{rec['file_size_bytes'] / 1024.0:.1f} KB, sha256={rec['sha256'][:12]}...)"
        )

    index_obj = build_dataset_index(args.assets_dir, real_records=real_records)
    manifest_path = write_manifest(index_obj, args.assets_dir)
    print(
        f"[OK] Wrote {_to_repo_posix(args.assets_dir / 'dataset_index.json')} "
        f"({index_obj['counts']['synthetic']} synthetic, {index_obj['counts']['real']} real) "
        f"and {_to_repo_posix(manifest_path)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
