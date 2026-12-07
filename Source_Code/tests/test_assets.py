"""Offline validation tests for TKT-05 curated dataset & synthetic ground-truth generator."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from refocus.config import ASSETS_DIR, REPO_ROOT
from refocus.io_utils import load_image_rgb
from tools.fetch_real_assets import REAL_ASSET_SPECS, sha256_file, verify_assets
from tools.generate_synthetic_scenes import generate_all_synthetic_scenes

EXPECTED_SYNTHETIC_IDS = (
    "syn_01_layered_cards",
    "syn_02_bokeh_lights",
    "syn_03_depth_ramp",
)

REQUIRED_SYNTHETIC_FILES = (
    "image.png",
    "gt_depth.npy",
    "gt_depth_vis.png",
    "gt_dof_near.png",
    "gt_dof_far.png",
    "metadata.json",
)


def _laplacian_var(img_rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    gray = cv2.cvtColor((np.clip(img_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
    vals = lap[mask] if mask is not None else lap
    return float(np.var(vals))


@pytest.mark.parametrize("scene_id", EXPECTED_SYNTHETIC_IDS)
def test_synthetic_scene_files_and_shapes(scene_id: str) -> None:
    scene_dir = ASSETS_DIR / "synthetic" / scene_id
    assert scene_dir.is_dir(), f"Missing synthetic scene directory: {scene_dir}"

    for fname in REQUIRED_SYNTHETIC_FILES:
        assert (scene_dir / fname).is_file(), f"Missing {fname} in {scene_dir}"

    img = load_image_rgb(scene_dir / "image.png")
    vis = load_image_rgb(scene_dir / "gt_depth_vis.png")
    dof_near = load_image_rgb(scene_dir / "gt_dof_near.png")
    dof_far = load_image_rgb(scene_dir / "gt_dof_far.png")
    depth = np.load(scene_dir / "gt_depth.npy")
    meta = json.loads((scene_dir / "metadata.json").read_text(encoding="utf-8"))

    h, w, c = img.shape
    assert c == 3
    assert vis.shape == (h, w, 3)
    assert dof_near.shape == (h, w, 3)
    assert dof_far.shape == (h, w, 3)

    assert depth.dtype == np.float32
    assert depth.shape == (h, w)
    assert np.isfinite(depth).all()
    assert float(depth.min()) >= 0.0
    assert float(depth.max()) <= 1.0

    for key in (
        "scene_id",
        "description",
        "near_focus_depth",
        "mid_focus_depth",
        "far_focus_depth",
        "max_blur_radius",
        "aperture",
        "focal_range",
    ):
        assert key in meta, f"Missing metadata field {key} for {scene_id}"
    assert meta["scene_id"] == scene_id
    assert meta["width"] == w and meta["height"] == h
    assert 0.0 <= meta["far_focus_depth"] < meta["mid_focus_depth"] < meta["near_focus_depth"] <= 1.0


def test_synthetic_scene_specific_depth_and_dof_physics() -> None:
    # 1. syn_01_layered_cards: exact 3 depth planes & sharp-foreground / blurred-background physics
    s1 = ASSETS_DIR / "synthetic" / "syn_01_layered_cards"
    img1 = load_image_rgb(s1 / "image.png")
    d1 = np.load(s1 / "gt_depth.npy")
    near1 = load_image_rgb(s1 / "gt_dof_near.png")
    far1 = load_image_rgb(s1 / "gt_dof_far.png")

    unique_planes = sorted(round(float(v), 2) for v in np.unique(d1))
    assert unique_planes == [0.12, 0.52, 0.92]

    near_mask = d1 > 0.85
    far_mask = d1 < 0.20
    # Interior of sharp near card under near focus must match input almost identically (no bg bleeding)
    near_interior = cv2.erode(near_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    mae_near_in_focus = float(np.mean(np.abs(near1[near_interior] - img1[near_interior])))
    assert mae_near_in_focus < 0.01

    # Far background under near focus must be substantially softer than all-in-focus input
    far_interior = cv2.erode(far_mask.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    assert _laplacian_var(near1, far_interior) < 0.4 * _laplacian_var(img1, far_interior)
    # Near card under far focus must be noticeably softer than near card under near focus
    assert _laplacian_var(far1, near_interior) < 0.4 * _laplacian_var(near1, near_interior)

    # 2. syn_02_bokeh_lights: bright specular point lights exist on far plane
    s2 = ASSETS_DIR / "synthetic" / "syn_02_bokeh_lights"
    img2 = load_image_rgb(s2 / "image.png")
    d2 = np.load(s2 / "gt_depth.npy")
    assert float(img2[d2 < 0.2].max()) >= 0.95
    assert float(d2.max()) == pytest.approx(0.88, abs=1e-2)

    # 3. syn_03_depth_ramp: continuous ramp spanning [0.05, 0.95] + foreground pillar at 0.90
    s3 = ASSETS_DIR / "synthetic" / "syn_03_depth_ramp"
    d3 = np.load(s3 / "gt_depth.npy")
    assert float(d3.min()) == pytest.approx(0.05, abs=1e-2)
    assert float(d3.max()) == pytest.approx(0.95, abs=1e-2)
    assert len(np.unique(np.round(d3, 3))) > 100  # continuous gradient, not just discrete planes


def test_synthetic_generation_is_deterministic(tmp_path: Path) -> None:
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    generate_all_synthetic_scenes(output_dir=out_a, width=160, height=120, seed=42)
    generate_all_synthetic_scenes(output_dir=out_b, width=160, height=120, seed=42)

    for scene_id in EXPECTED_SYNTHETIC_IDS:
        for fname in REQUIRED_SYNTHETIC_FILES:
            bytes_a = (out_a / scene_id / fname).read_bytes()
            bytes_b = (out_b / scene_id / fname).read_bytes()
            assert bytes_a == bytes_b, f"Non-deterministic output for {scene_id}/{fname}"


def test_real_assets_exist_compact_and_verified() -> None:
    real_dir = ASSETS_DIR / "real"
    assert real_dir.is_dir()

    total_bytes = 0
    for spec in REAL_ASSET_SPECS:
        img_path = real_dir / spec.filename
        assert img_path.is_file(), f"Missing real asset: {img_path}"
        total_bytes += img_path.stat().st_size
        rgb = load_image_rgb(img_path)
        h, w, c = rgb.shape
        assert c == 3
        assert max(h, w) <= 1024
        assert min(h, w) >= 256

    # Keep total Assets/real/ compact (< 2 MB)
    assert total_bytes < 2 * 1024 * 1024
    assert verify_assets(ASSETS_DIR) == []


def test_dataset_index_and_manifest_schema() -> None:
    index_path = ASSETS_DIR / "dataset_index.json"
    manifest_path = ASSETS_DIR / "MANIFEST.md"
    assert index_path.is_file()
    assert manifest_path.is_file()

    index_obj = json.loads(index_path.read_text(encoding="utf-8"))
    manifest_text = manifest_path.read_text(encoding="utf-8")

    assert index_obj["schema_version"] == "1.0"
    scenes = index_obj["scenes"]
    assert len(scenes) == len(EXPECTED_SYNTHETIC_IDS) + len(REAL_ASSET_SPECS)

    syn_ids = set()
    real_ids = set()
    required_fields = (
        "scene_id",
        "category",
        "image_path",
        "gt_depth_path",
        "focus_presets",
        "license",
    )

    for entry in scenes:
        for field in required_fields:
            assert field in entry, f"Missing field {field} in {entry.get('scene_id')}"

        scene_id = entry["scene_id"]
        assert scene_id in manifest_text, f"{scene_id} missing from Assets/MANIFEST.md"

        img_file = REPO_ROOT / entry["image_path"]
        assert img_file.is_file(), f"Indexed image missing: {entry['image_path']}"

        fp = entry["focus_presets"]
        assert 0.0 <= fp["far"] < fp["mid"] < fp["near"] <= 1.0

        if entry["category"] == "synthetic":
            syn_ids.add(scene_id)
            assert entry["gt_depth_path"] is not None
            assert (REPO_ROOT / entry["gt_depth_path"]).is_file()
        elif entry["category"] == "real":
            real_ids.add(scene_id)
            assert entry["gt_depth_path"] is None
            assert entry["sha256"] == sha256_file(img_file)
            assert entry["sha256"] in manifest_text
        else:
            pytest.fail(f"Unexpected category: {entry['category']}")

    assert syn_ids == set(EXPECTED_SYNTHETIC_IDS)
    assert real_ids == {s.scene_id for s in REAL_ASSET_SPECS}
