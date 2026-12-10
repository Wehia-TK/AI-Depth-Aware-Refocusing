"""Offline unit and API integration tests for the Interactive Refocusing Studio (TKT-08)."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.server import create_app
from refocus.config import RENDERER_METHODS
from refocus.interfaces import RefocusPipelineProtocol
from refocus.types import (
    DepthResult,
    FloatImage,
    FloatMap,
    FocusParams,
    RefocusResult,
    RendererMethod,
)


class LightweightMockPipeline:
    """Fast, deterministic offline mock implementing RefocusPipelineProtocol."""

    def __init__(self, device: str = "cpu", model_name: str = "mock-depth-v2") -> None:
        self.device = device
        self.model_name = model_name
        self.estimate_calls = 0
        self.last_params: FocusParams | None = None

    def estimate_depth(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
        refine: bool = True,
        guided_radius: int = 8,
        guided_eps: float = 1e-3,
    ) -> DepthResult:
        self.estimate_calls += 1
        h, w = image_rgb.shape[:2]
        # Horizontal disparity gradient: left = 0.1 (far), right = 0.9 (near)
        x_grad = np.linspace(0.1, 0.9, w, dtype=np.float32)
        raw_depth: FloatMap = np.tile(x_grad[None, :], (h, 1))
        refined_depth: FloatMap | None = (
            np.clip(raw_depth * 0.95 + 0.025, 0.0, 1.0).astype(np.float32)
            if refine
            else None
        )
        return DepthResult(
            raw_depth=raw_depth,
            refined_depth=refined_depth,
            model_name=self.model_name,
            device=self.device,
            inference_ms=4.2,
            from_cache=False,
        )

    def refocus(
        self,
        image_rgb: FloatImage,
        params: FocusParams,
        *,
        depth_result: DepthResult | None = None,
        cache_key: str | None = None,
    ) -> RefocusResult:
        self.last_params = params
        if depth_result is None:
            depth_result = self.estimate_depth(image_rgb, cache_key=cache_key)

        depth_used = (
            depth_result.active_depth
            if params.use_guided_refinement
            else depth_result.raw_depth
        )
        resolved_focus = params.focus_depth
        if params.focus_point is not None:
            fx, fy = params.focus_point
            resolved_focus = float(depth_used[fy, fx])

        resolved_params = replace(params, focus_depth=resolved_focus)
        coc_map = np.clip(
            (depth_used - resolved_focus) * params.aperture * params.max_blur_radius,
            -params.max_blur_radius,
            params.max_blur_radius,
        ).astype(np.float32)

        # Method-dependent deterministic slight tint/scale so tests can distinguish methods
        method_scale = {
            "uniform": 0.85,
            "naive_depth": 0.90,
            "occlusion_layered": 0.98,
            "gather_bokeh": 0.94,
        }.get(params.method, 1.0)
        out_rgb = np.clip(image_rgb * method_scale, 0.0, 1.0).astype(np.float32)

        return RefocusResult(
            image_rgb=out_rgb,
            coc_map=coc_map,
            depth_used=depth_used,
            method=params.method,
            render_ms=2.5,
            params=resolved_params,
            metadata={"resolved_focus_depth": resolved_focus},
        )

    def compare_methods(
        self,
        image_rgb: FloatImage,
        params: FocusParams,
        methods: Sequence[RendererMethod],
        *,
        depth_result: DepthResult | None = None,
    ) -> dict[str, RefocusResult]:
        if depth_result is None:
            depth_result = self.estimate_depth(image_rgb)
        results: dict[str, RefocusResult] = {}
        for m in methods:
            m_params = replace(params, method=m)
            results[m] = self.refocus(image_rgb, m_params, depth_result=depth_result)
        return results

    def available_methods(self) -> list[str]:
        return list(RENDERER_METHODS)


def _make_png_bytes(width: int = 80, height: int = 60) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, : width // 2] = (40, 120, 220)
    img[:, width // 2 :] = (220, 90, 50)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _decode_data_uri_png(data_uri: str) -> np.ndarray:
    assert data_uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(data_uri.split(",", 1)[1])
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None
    return img


@pytest.fixture()
def sample_assets_dir(tmp_path: Path) -> Path:
    real_dir = tmp_path / "real"
    syn_dir = tmp_path / "synthetic" / "syn_01_test"
    real_dir.mkdir(parents=True)
    syn_dir.mkdir(parents=True)

    (real_dir / "real_01_demo.png").write_bytes(_make_png_bytes(64, 48))
    (syn_dir / "image.png").write_bytes(_make_png_bytes(64, 48))
    return tmp_path


@pytest.fixture()
def mock_pipeline() -> LightweightMockPipeline:
    pipe = LightweightMockPipeline()
    assert isinstance(pipe, RefocusPipelineProtocol)
    return pipe


@pytest.fixture()
def client(mock_pipeline: LightweightMockPipeline, sample_assets_dir: Path) -> TestClient:
    app = create_app(
        pipeline=mock_pipeline,
        assets_dir=sample_assets_dir,
        max_image_side=120,
    )
    return TestClient(app)


def test_index_and_static_assets(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "ApertureLab" in res.text
    assert "studioCanvas" in res.text

    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200
    css_res = client.get("/static/styles.css")
    assert css_res.status_code == 200


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["device"] == "cpu"
    assert data["model_name"] == "mock-depth-v2"
    assert data["available_methods"] == list(RENDERER_METHODS)


def test_samples_discovery_and_preview(client: TestClient) -> None:
    res = client.get("/api/samples")
    assert res.status_code == 200
    samples = res.json()["samples"]
    ids = {s["id"] for s in samples}
    assert ids == {"real_01_demo", "syn_01_test"}

    preview = client.get("/api/samples/real_01_demo/preview")
    assert preview.status_code == 200
    assert len(preview.content) > 0

    missing = client.get("/api/samples/does_not_exist/preview")
    assert missing.status_code == 404


def test_session_upload_and_clamping(
    client: TestClient,
    mock_pipeline: LightweightMockPipeline,
) -> None:
    # Upload larger than max_image_side=120 to verify clamping
    png_bytes = _make_png_bytes(width=240, height=120)
    res = client.post(
        "/api/session/upload",
        files={"file": ("test_scene.png", png_bytes, "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["width"] == 120
    assert body["height"] == 60
    assert body["depth_ms"] == pytest.approx(4.2, abs=0.1)
    assert body["model_name"] == "mock-depth-v2"
    assert body["device"] == "cpu"
    assert mock_pipeline.estimate_calls == 1

    orig = _decode_data_uri_png(body["original_b64"])
    raw_d = _decode_data_uri_png(body["raw_depth_b64"])
    ref_d = _decode_data_uri_png(body["refined_depth_b64"])
    assert orig.shape == (60, 120, 3)
    assert raw_d.shape == (60, 120, 3)
    assert ref_d.shape == (60, 120, 3)


def test_session_upload_invalid_bytes_returns_400(client: TestClient) -> None:
    res = client.post(
        "/api/session/upload",
        files={"file": ("corrupt.png", b"not-a-valid-image", "image/png")},
    )
    assert res.status_code == 400


def test_session_sample_and_refocus_slider_and_click(
    client: TestClient,
    mock_pipeline: LightweightMockPipeline,
) -> None:
    sess_res = client.post("/api/session/sample", json={"sample_id": "syn_01_test"})
    assert sess_res.status_code == 200
    session_id = sess_res.json()["session_id"]
    assert mock_pipeline.estimate_calls == 1

    # 1. Refocus via slider depth
    slider_res = client.post(
        "/api/refocus",
        json={
            "session_id": session_id,
            "focus_depth": 0.65,
            "aperture": 1.2,
            "max_blur_radius": 20.0,
            "focal_range": 0.05,
            "bokeh_shape": "hexagon",
            "num_layers": 10,
            "highlight_boost": 0.5,
            "use_guided_refinement": True,
            "method": "occlusion_layered",
        },
    )
    assert slider_res.status_code == 200
    s_data = slider_res.json()
    assert s_data["resolved_focus_depth"] == pytest.approx(0.65, abs=1e-3)
    assert s_data["method"] == "occlusion_layered"
    assert _decode_data_uri_png(s_data["image_b64"]).shape == (48, 64, 3)
    assert _decode_data_uri_png(s_data["coc_b64"]).shape == (48, 64, 3)
    # Depth was cached in session, not re-estimated!
    assert mock_pipeline.estimate_calls == 1

    # 2. Refocus via canvas click coordinates (near right edge -> high disparity ~0.88)
    click_res = client.post(
        "/api/refocus",
        json={
            "session_id": session_id,
            "focus_x": 63,
            "focus_y": 24,
            "use_guided_refinement": False,
            "method": "gather_bokeh",
        },
    )
    assert click_res.status_code == 200
    c_data = click_res.json()
    assert c_data["resolved_focus_depth"] == pytest.approx(0.9, abs=0.02)
    assert c_data["method"] == "gather_bokeh"
    assert mock_pipeline.last_params is not None
    assert mock_pipeline.last_params.use_guided_refinement is False
    assert mock_pipeline.last_params.focus_point == (63, 24)


def test_compare_endpoint_returns_all_four_methods(client: TestClient) -> None:
    sess_res = client.post("/api/session/sample", json={"sample_id": "real_01_demo"})
    session_id = sess_res.json()["session_id"]

    cmp_res = client.post(
        "/api/compare",
        json={
            "session_id": session_id,
            "focus_depth": 0.8,
            "aperture": 1.0,
            "max_blur_radius": 24.0,
            "methods": ["uniform", "naive_depth", "occlusion_layered", "gather_bokeh"],
        },
    )
    assert cmp_res.status_code == 200
    data = cmp_res.json()
    assert data["resolved_focus_depth"] == pytest.approx(0.8, abs=1e-3)
    assert set(data["results"].keys()) == set(RENDERER_METHODS)
    for m in RENDERER_METHODS:
        entry = data["results"][m]
        assert entry["method"] == m
        assert entry["render_ms"] >= 0.0
        assert _decode_data_uri_png(entry["image_b64"]).shape == (48, 64, 3)


def test_error_handling_404_and_422(client: TestClient) -> None:
    # Unknown sample -> 404
    assert client.post("/api/session/sample", json={"sample_id": "nope"}).status_code == 404

    # Unknown session on /api/refocus and /api/compare -> 404
    assert (
        client.post("/api/refocus", json={"session_id": "missing_session"}).status_code == 404
    )
    assert (
        client.post("/api/compare", json={"session_id": "missing_session"}).status_code == 404
    )

    # Create valid session for 422 validation checks
    sid = client.post("/api/session/sample", json={"sample_id": "real_01_demo"}).json()[
        "session_id"
    ]

    # Out-of-range focus_depth -> 422
    assert (
        client.post(
            "/api/refocus", json={"session_id": sid, "focus_depth": 1.5}
        ).status_code
        == 422
    )
    # Invalid method -> 422
    assert (
        client.post(
            "/api/refocus", json={"session_id": sid, "method": "invalid_renderer"}
        ).status_code
        == 422
    )
    # Partial focus coordinates (focus_x without focus_y) -> 422
    assert (
        client.post("/api/refocus", json={"session_id": sid, "focus_x": 10}).status_code
        == 422
    )


def test_switch_model_endpoint_and_subject_mask_payload(
    client: TestClient,
    mock_pipeline: LightweightMockPipeline,
) -> None:
    # Health reports supported models & default model_key
    health = client.get("/api/health").json()
    assert "v2-base" in health["supported_models"]
    assert "v2-small" in health["supported_models"]

    # Create a session first
    sid = client.post("/api/session/sample", json={"sample_id": "real_01_demo"}).json()[
        "session_id"
    ]
    assert mock_pipeline.estimate_calls == 1

    # Switch model to v2-small -> re-estimates active session depth
    sw_res = client.post(
        "/api/model",
        json={"model_key": "v2-small", "session_id": sid},
    )
    assert sw_res.status_code == 200
    sw_data = sw_res.json()
    assert sw_data["status"] == "ok"
    assert sw_data["model_key"] == "v2-small"
    assert "raw_depth_b64" in sw_data
    assert "refined_depth_b64" in sw_data
    assert _decode_data_uri_png(sw_data["refined_depth_b64"]).shape == (48, 64, 3)
    assert mock_pipeline.estimate_calls == 2

    # Invalid model key -> 400
    bad_res = client.post("/api/model", json={"model_key": "nonexistent-model"})
    assert bad_res.status_code == 400

    # Verify subject_mask_b64 is rendered cleanly when metadata contains a subject mask
    orig_refocus = mock_pipeline.refocus

    def _refocus_with_mask(image_rgb, params, **kwargs):
        res = orig_refocus(image_rgb, params, **kwargs)
        mask = np.zeros(image_rgb.shape[:2], dtype=np.float32)
        mask[10:36, 16:48] = 1.0
        res.metadata["subject_locked"] = True
        res.metadata["locked_subject_label"] = "person"
        res.metadata["subject_mask"] = mask
        return res

    mock_pipeline.refocus = _refocus_with_mask  # type: ignore[method-assign]
    r_res = client.post(
        "/api/refocus",
        json={"session_id": sid, "focus_x": 30, "focus_y": 20, "subject_lock": True},
    )
    assert r_res.status_code == 200
    r_data = r_res.json()
    assert r_data["subject_locked"] is True
    assert r_data["locked_subject"] == "person"
    assert r_data["subject_mask_b64"] is not None
    assert _decode_data_uri_png(r_data["subject_mask_b64"]).shape == (48, 64, 3)
