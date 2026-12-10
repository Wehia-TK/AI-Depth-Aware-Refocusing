"""Regression tests for defects found in the v2.0.0 project review.

Each test pins one concrete bug so it cannot silently return:
- Evaluation metrics penalized physically correct foreground bokeh (ground-truth DoF
  renders scored worse than the naive baseline).
- NaN / Inf depth leaked through ``validate_depth_map`` into the CoC map.
- Image I/O failed on non-ASCII Windows paths and mis-scaled uint16 input.
- The CLI crashed with tracebacks on invalid parameters / missing input.
- The web server ran overlapping renders on shared pipeline state, blocked the event loop
  during upload depth inference, and accepted unbounded uploads.
"""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import cli
from app.server import create_app
from evaluation.metrics import (
    compute_boundary_bleeding_index,
    compute_focus_quality,
    compute_foreground_scatter_mask,
    compute_halo_gradient_error,
    evaluate_refocus,
)
from refocus import __version__
from refocus.config import ASSETS_DIR
from refocus.depth import MockDepthEstimator
from refocus.io_utils import load_image_rgb, save_image_rgb, validate_depth_map, validate_rgb_image
from refocus.optics import ThinLensCoCEngine, refine_subject_matte, snap_click_to_subject
from refocus.pipeline import RefocusPipeline
from refocus.renderers.registry import get_renderer
from refocus.types import FocusParams

SYNTHETIC_DIR = ASSETS_DIR / "synthetic"


# --------------------------------------------------------------------------------------
# Evaluation metrics: ground truth must score (near) ideal; correct occlusion must win
# --------------------------------------------------------------------------------------


def test_foreground_scatter_mask_matches_disk_reach() -> None:
    coc = np.zeros((61, 61), dtype=np.float32)
    coc[30, 30] = 10.0  # one blurred foreground point with a 10 px disk
    mask = compute_foreground_scatter_mask(coc, slack_px=0.0)
    yy, xx = np.mgrid[0:61, 0:61]
    dist = np.hypot(yy - 30, xx - 30)
    assert mask[dist <= 9.5].all()
    assert not mask[dist >= 10.5].any()
    # No blurred foreground -> nothing is excused
    assert not compute_foreground_scatter_mask(np.full((8, 8), -5.0, np.float32)).any()


def _load_synthetic(scene: str, preset: str) -> tuple[np.ndarray, ...]:
    meta = json.loads((SYNTHETIC_DIR / scene / "metadata.json").read_text(encoding="utf-8"))
    img = load_image_rgb(SYNTHETIC_DIR / scene / "image.png")
    depth = np.load(SYNTHETIC_DIR / scene / "gt_depth.npy").astype(np.float32)
    params = FocusParams(
        focus_depth=float(meta[f"{preset}_focus_depth"]),
        aperture=float(meta["aperture"]),
        max_blur_radius=float(meta["max_blur_radius"]),
        focal_range=float(meta["focal_range"]),
        bokeh_shape=meta["bokeh_shape"],
    )
    coc = ThinLensCoCEngine().compute_coc(depth, params)
    gt = load_image_rgb(SYNTHETIC_DIR / scene / f"gt_dof_{preset}.png")
    return img, depth, coc, gt, params


@pytest.mark.parametrize("scene", ["syn_01_layered_cards", "syn_02_bokeh_lights", "syn_03_depth_ramp"])
def test_ground_truth_far_focus_scores_ideal(scene: str) -> None:
    """Far focus = blurred foreground over a sharp background: GT must not be penalized."""
    img, depth, coc, gt, _ = _load_synthetic(scene, "far")
    sharp, psnr, ssim = compute_focus_quality(img, gt, coc)
    assert sharp > 0.99
    assert psnr > 60.0
    assert ssim > 0.999
    assert compute_boundary_bleeding_index(img, gt, depth, coc) < 1e-3
    assert compute_halo_gradient_error(img, gt, depth, coc) < 1e-3


def test_occlusion_renderer_beats_naive_on_synthetic_gt_scenes() -> None:
    """With exact GT depth, the occlusion-aware renderer must bleed/halo less than naive blur
    and land close to the analytical ground truth."""
    totals: dict[str, np.ndarray] = {}
    for scene in ("syn_01_layered_cards", "syn_02_bokeh_lights", "syn_03_depth_ramp"):
        for preset in ("near", "far"):
            img, depth, coc, gt, params = _load_synthetic(scene, preset)
            outputs = {"gt": gt}
            for method in ("naive_depth", "occlusion_layered"):
                outputs[method] = get_renderer(method).render(img, depth, coc, params).image_rgb
            for name, out in outputs.items():
                rep = evaluate_refocus(img, out, depth, coc)
                vec = np.array([rep.boundary_bleeding_index, rep.halo_gradient_error])
                totals[name] = totals.get(name, 0.0) + vec
    assert totals["occlusion_layered"][0] < 0.6 * totals["naive_depth"][0]
    assert totals["occlusion_layered"][1] < 0.8 * totals["naive_depth"][1]
    assert abs(totals["occlusion_layered"][0] - totals["gt"][0]) < 0.02 * 6


# --------------------------------------------------------------------------------------
# Subject lock: near-miss clicks on a thin part must not carve out the chosen subject
# --------------------------------------------------------------------------------------


def _thin_part_subject_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A solid subject body (disparity 0.8) with a thin bar that depth misses (0.3)."""
    h, w = 120, 160
    img = np.full((h, w, 3), 0.2, np.float32)
    depth = np.full((h, w), 0.3, np.float32)
    mask = np.zeros((h, w), np.float32)
    mask[50:110, 30:130] = 1.0  # body
    img[50:110, 30:130] = (0.85, 0.15, 0.1)
    depth[50:110, 30:130] = 0.8
    mask[20:50, 100:103] = 0.9  # thin handlebar: in the mask, but depth says background
    img[20:50, 100:103] = (0.9, 0.9, 0.9)
    return img, depth, mask


def test_snap_click_moves_edge_click_onto_subject() -> None:
    _, _, mask = _thin_part_subject_scene()
    assert snap_click_to_subject(mask, 60, 80) == (60, 80)  # already confident: unchanged
    sx, sy = snap_click_to_subject(mask, 105, 30)  # 3 px right of the thin bar
    assert mask[sy, sx] >= 0.5 and abs(sx - 105) <= 4
    assert snap_click_to_subject(mask, 5, 5) == (5, 5)  # nothing nearby: unchanged


def test_thin_part_anchor_does_not_carve_out_subject_body() -> None:
    """Regression: anchoring on a thin part at background disparity used to trigger the
    'closer occluder' branch and remove ~95% of the chosen subject from its own matte."""
    img, depth, mask = _thin_part_subject_scene()
    alpha = refine_subject_matte(img, mask, depth_map=depth, anchor_depth=0.3, radius=4)
    body = np.zeros_like(mask, dtype=bool)
    body[55:105, 35:125] = True
    assert float((alpha[body] > 0.5).mean()) > 0.9


def test_genuinely_occluded_subject_still_uses_click_anchor() -> None:
    """A subject mostly at the clicked depth, crossed by a closer occluder, must keep its
    body and drop the occluder (the behaviour the anchor branch exists for)."""
    h, w = 120, 160
    img = np.full((h, w, 3), 0.2, np.float32)
    depth = np.full((h, w), 0.1, np.float32)
    mask = np.zeros((h, w), np.float32)
    mask[20:110, 40:120] = 1.0
    img[20:110, 40:120] = (0.2, 0.6, 0.9)
    depth[20:110, 40:120] = 0.4  # subject
    img[50:110, 40:120] = (0.9, 0.7, 0.2)
    depth[50:110, 40:120] = 0.9  # closer occluder covering the lower 2/3 inside the mask
    alpha = refine_subject_matte(img, mask, depth_map=depth, anchor_depth=0.4, radius=4)
    assert float((alpha[25:45, 45:115] > 0.5).mean()) > 0.9  # subject kept
    assert float((alpha[60:105, 45:115] > 0.5).mean()) < 0.1  # occluder punched out


# --------------------------------------------------------------------------------------
# Input validation & I/O
# --------------------------------------------------------------------------------------


def test_nan_and_inf_depth_never_reach_coc_or_render() -> None:
    depth = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    depth[3, 3] = np.nan
    depth[10, 10] = np.inf
    depth[20, 20] = -np.inf
    clean = validate_depth_map(depth)
    assert np.isfinite(clean).all() and clean.min() >= 0.0 and clean.max() <= 1.0
    coc = ThinLensCoCEngine().compute_coc(depth, FocusParams(focus_depth=0.5))
    assert np.isfinite(coc).all()
    img = np.random.default_rng(0).random((64, 64, 3)).astype(np.float32)
    out = get_renderer("occlusion_layered").render(img, depth, coc, FocusParams(focus_depth=0.5))
    assert np.isfinite(out.image_rgb).all()


def test_validate_rgb_scales_uint16_and_sanitizes_nan() -> None:
    u16 = np.full((4, 4, 3), 65535 // 2, dtype=np.uint16)
    assert validate_rgb_image(u16).max() == pytest.approx(0.5, abs=1e-3)
    f = np.zeros((4, 4, 3), dtype=np.float32)
    f[0, 0, 0] = np.nan
    assert np.isfinite(validate_rgb_image(f)).all()


def test_image_io_roundtrip_on_non_ascii_path(tmp_path: Path) -> None:
    target = tmp_path / "résumé_写真" / "bokeh ü.png"
    img = np.random.default_rng(1).random((12, 17, 3)).astype(np.float32)
    save_image_rgb(img, target)
    loaded = load_image_rgb(target)
    assert loaded.shape == img.shape
    assert np.abs(loaded - img).max() <= 1.0 / 255.0 + 1e-6
    with pytest.raises(FileNotFoundError):
        load_image_rgb(tmp_path / "missing_файл.png")


def test_gather_metadata_reports_effective_sample_count() -> None:
    img = np.random.default_rng(2).random((200, 240, 3)).astype(np.float32)
    pipe = RefocusPipeline(depth_estimator=MockDepthEstimator("gradient"))
    res = pipe.refocus(img, FocusParams(focus_depth=0.9, aperture=2.0, method="gather_bokeh"))
    assert res.metadata["half_resolution"] is True
    assert res.metadata["num_samples"] >= 36


def test_package_version_matches_release() -> None:
    assert __version__ == "2.0.0"


# --------------------------------------------------------------------------------------
# CLI error handling
# --------------------------------------------------------------------------------------


def _write_png(path: Path) -> Path:
    save_image_rgb(np.full((20, 30, 3), 0.5, np.float32), path)
    return path


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--focus-depth", "1.5"], "focus_depth"),
        (["--aperture", "-1"], "aperture"),
        (["--num-layers", "1"], "num_layers"),
        (["--max-side", "0"], "max-side"),
    ],
)
def test_cli_rejects_invalid_params_with_clean_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    src = _write_png(tmp_path / "in.png")
    with pytest.raises(SystemExit) as exc:
        cli.main(["refocus", "--input", str(src), "--output", str(tmp_path / "o.png"), "--mock-depth", *extra])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_cli_missing_input_is_clean_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["compare", "--input", str(tmp_path / "nope.png"), "--output-dir", str(tmp_path), "--mock-depth"])
    assert exc.value.code == 2
    assert "not found" in capsys.readouterr().err


def test_cli_warns_when_subject_lock_has_no_focus_point(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = _write_png(tmp_path / "in.png")
    rc = cli.main(["refocus", "--input", str(src), "--output", str(tmp_path / "o.png"), "--mock-depth", "--subject-lock"])
    assert rc == 0
    assert "--subject-lock needs --focus-point" in capsys.readouterr().err


# --------------------------------------------------------------------------------------
# Web server robustness
# --------------------------------------------------------------------------------------


def _png_bytes(w: int = 64, h: int = 48) -> bytes:
    arr = (np.random.default_rng(3).random((h, w, 3)) * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


@pytest.fixture()
def real_pipeline_client() -> TestClient:
    pipe = RefocusPipeline(depth_estimator=MockDepthEstimator("radial"))
    return TestClient(create_app(pipeline=pipe, max_image_side=96, max_upload_bytes=200_000))


def test_upload_over_limit_returns_413(real_pipeline_client: TestClient) -> None:
    big = io.BytesIO(b"\x00" * 200_001)
    res = real_pipeline_client.post("/api/session/upload", files={"file": ("big.png", big, "image/png")})
    assert res.status_code == 413


def test_concurrent_refocus_and_model_switch_requests_are_safe(real_pipeline_client: TestClient) -> None:
    """Overlapping slider renders must all succeed and never interleave on shared state."""
    client = real_pipeline_client
    up = client.post("/api/session/upload", files={"file": ("a.png", _png_bytes(), "image/png")})
    assert up.status_code == 200
    sid = up.json()["session_id"]

    app = client.app
    pipeline = app.state.pipeline
    active = {"n": 0, "max": 0}
    guard = threading.Lock()
    original_refocus = pipeline.refocus

    def tracking_refocus(*args, **kwargs):  # type: ignore[no-untyped-def]
        with guard:
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
        try:
            return original_refocus(*args, **kwargs)
        finally:
            with guard:
                active["n"] -= 1

    pipeline.refocus = tracking_refocus  # type: ignore[method-assign]
    errors: list[str] = []

    def worker(i: int) -> None:
        body = {
            "session_id": sid,
            "focus_depth": (i % 10) / 10.0,
            "aperture": 1.5,
            "subject_lock": False,
            "method": ["occlusion_layered", "gather_bokeh", "naive_depth"][i % 3],
        }
        r = client.post("/api/refocus", json=body)
        if r.status_code != 200:
            errors.append(f"{r.status_code}: {r.text[:200]}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors
    assert active["max"] == 1, "pipeline renders overlapped on shared state"
