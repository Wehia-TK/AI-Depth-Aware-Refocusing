"""FastAPI backend for the Interactive Web Refocusing Studio (TKT-08).

Provides session-cached monocular depth estimation, real-time refocusing,
side-by-side 4-method comparison, and static asset serving for the zero-build
HTML5 Canvas studio frontend.
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from refocus.config import (
    ASSETS_DIR,
    DEFAULT_DEVICE,
    DEFAULT_MAX_IMAGE_SIDE,
    RENDERER_METHODS,
    SUPPORTED_DEPTH_MODELS,
)
from refocus.interfaces import RefocusPipelineProtocol
from refocus.io_utils import (
    coc_to_colormap,
    depth_to_colormap,
    load_image_rgb,
    validate_rgb_image,
)
from refocus.types import (
    BokehShape,
    DepthResult,
    FloatImage,
    FocusParams,
    RendererMethod,
)

STATIC_DIR: Path = Path(__file__).resolve().parent / "static"
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
MAX_SESSIONS: int = 16
MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024
MAX_UPLOAD_PIXELS: int = 80_000_000


@dataclass
class SampleEntry:
    """Discovered sample image metadata."""

    sample_id: str
    name: str
    category: str
    path: Path
    description: str = ""
    challenge: str = ""
    focus_presets: dict[str, float] | None = None


@dataclass
class SessionState:
    """Cached image, depth, and optional instance segmentation state for an active session."""

    session_id: str
    source_name: str
    image_rgb: FloatImage
    depth_result: DepthResult
    width: int
    height: int
    cache_key: str | None = None
    segmentation_result: Any = None


class SampleSessionRequest(BaseModel):
    """Request body for loading a sample scene into a new session."""

    sample_id: str = Field(..., min_length=1)


class SwitchModelRequest(BaseModel):
    """Request body for switching the active Depth Anything V2 model checkpoint."""

    model_key: str = Field(..., min_length=1)
    session_id: str | None = None


class RefocusRequest(BaseModel):
    """Request body for single-method interactive refocusing."""

    session_id: str = Field(..., min_length=1)
    focus_depth: float = Field(0.5, ge=0.0, le=1.0)
    focus_x: int | None = Field(default=None, ge=0)
    focus_y: int | None = Field(default=None, ge=0)
    aperture: float = Field(1.0, ge=0.0, le=5.0)
    max_blur_radius: float = Field(24.0, ge=0.0, le=80.0)
    focal_range: float = Field(0.025, ge=0.0, le=1.0)
    bokeh_shape: BokehShape = "disk"
    num_layers: int = Field(12, ge=2, le=32)
    highlight_boost: float = Field(0.0, ge=0.0, le=5.0)
    use_guided_refinement: bool = True
    subject_lock: bool = True
    method: RendererMethod = "occlusion_layered"

    @model_validator(mode="after")
    def _validate_focus_point(self) -> RefocusRequest:
        if (self.focus_x is None) != (self.focus_y is None):
            raise ValueError("focus_x and focus_y must both be provided or both be omitted")
        return self


class CompareRequest(BaseModel):
    """Request body for multi-method side-by-side comparison."""

    session_id: str = Field(..., min_length=1)
    focus_depth: float = Field(0.5, ge=0.0, le=1.0)
    focus_x: int | None = Field(default=None, ge=0)
    focus_y: int | None = Field(default=None, ge=0)
    aperture: float = Field(1.0, ge=0.0, le=5.0)
    max_blur_radius: float = Field(24.0, ge=0.0, le=80.0)
    focal_range: float = Field(0.025, ge=0.0, le=1.0)
    bokeh_shape: BokehShape = "disk"
    num_layers: int = Field(12, ge=2, le=32)
    highlight_boost: float = Field(0.0, ge=0.0, le=5.0)
    use_guided_refinement: bool = True
    subject_lock: bool = True
    methods: list[RendererMethod] = Field(
        default_factory=lambda: list(RENDERER_METHODS),  # type: ignore[arg-type]
        min_length=1,
        max_length=4,
    )

    @model_validator(mode="after")
    def _validate_focus_point(self) -> CompareRequest:
        if (self.focus_x is None) != (self.focus_y is None):
            raise ValueError("focus_x and focus_y must both be provided or both be omitted")
        return self


def encode_rgb_png_b64(image_rgb: FloatImage) -> str:
    """Encode a float32 RGB image in [0, 1] as a base64 PNG data URI."""
    rgb = validate_rgb_image(image_rgb)
    uint8_rgb = np.round(rgb * 255.0).astype(np.uint8)
    bgr = cv2.cvtColor(uint8_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG image")
    encoded = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def decode_uploaded_image(raw_bytes: bytes, max_side: int) -> FloatImage:
    """Decode raw uploaded image bytes to float32 RGB in [0, 1], clamped to max_side."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image format.")
    if bgr.shape[0] * bgr.shape[1] > MAX_UPLOAD_PIXELS:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Image too large ({bgr.shape[1]}x{bgr.shape[0]}); "
                f"max {MAX_UPLOAD_PIXELS} pixels."
            ),
        )
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if max_side > 0 and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb.astype(np.float32) / 255.0, dtype=np.float32)


def _format_sample_name(sample_id: str) -> str:
    """Convert snake_case scene_id into a clean display label."""
    parts = sample_id.split("_")
    if len(parts) >= 3 and parts[0] in {"real", "syn"} and parts[1].isdigit():
        parts = parts[2:]
    return " ".join(p.capitalize() for p in parts) or sample_id


def discover_samples(assets_dir: Path) -> dict[str, SampleEntry]:
    """Discover sample images under Assets/real/ and Assets/synthetic/*/image.png."""
    index_meta: dict[str, dict[str, Any]] = {}
    index_path = assets_dir / "dataset_index.json"
    if index_path.is_file():
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
            for scene in data.get("scenes", []):
                sid = scene.get("scene_id")
                if isinstance(sid, str):
                    index_meta[sid] = scene
        except (OSError, json.JSONDecodeError):
            pass

    samples: dict[str, SampleEntry] = {}

    real_dir = assets_dir / "real"
    if real_dir.is_dir():
        for img_path in sorted(real_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                sid = img_path.stem
                meta = index_meta.get(sid, {})
                samples[sid] = SampleEntry(
                    sample_id=sid,
                    name=_format_sample_name(sid),
                    category="real",
                    path=img_path,
                    description=str(meta.get("description", "")),
                    challenge=str(meta.get("challenge", "")),
                    focus_presets=meta.get("focus_presets"),
                )

    syn_dir = assets_dir / "synthetic"
    if syn_dir.is_dir():
        for scene_dir in sorted(syn_dir.iterdir()):
            img_path = scene_dir / "image.png"
            if scene_dir.is_dir() and img_path.is_file():
                sid = scene_dir.name
                meta = index_meta.get(sid, {})
                samples[sid] = SampleEntry(
                    sample_id=sid,
                    name=_format_sample_name(sid),
                    category="synthetic",
                    path=img_path,
                    description=str(meta.get("description", "")),
                    challenge=str(meta.get("challenge", "")),
                    focus_presets=meta.get("focus_presets"),
                )

    return samples


def _sample_patch_depth(depth_map: np.ndarray, x: int, y: int, radius: int = 2) -> float:
    """Sample robust median disparity around (x, y) within depth_map bounds."""
    h, w = depth_map.shape[:2]
    cx = int(np.clip(x, 0, w - 1))
    cy = int(np.clip(y, 0, h - 1))
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    return float(np.median(depth_map[y0:y1, x0:x1]))


def _extract_pipeline_info(pipeline: RefocusPipelineProtocol) -> tuple[str, str]:
    """Best-effort extraction of (device, model_name) from any RefocusPipelineProtocol."""
    estimator = getattr(pipeline, "depth_estimator", None)
    device = str(getattr(estimator, "device", getattr(pipeline, "device", DEFAULT_DEVICE)))
    model_name = str(
        getattr(estimator, "model_name", getattr(pipeline, "model_name", "unknown"))
    )
    return device, model_name


def _create_default_pipeline() -> RefocusPipelineProtocol:
    """Lazily import and construct the default RefocusPipeline on CPU (high-detail v2-base)."""
    from refocus.pipeline import RefocusPipeline

    return RefocusPipeline(model_key="v2-base", device=DEFAULT_DEVICE)


def _render_subject_mask_overlay(image_rgb: FloatImage, mask: np.ndarray) -> FloatImage:
    """Create a clear cyan-highlighted silhouette preview over a dimmed original photo."""
    img = validate_rgb_image(image_rgb)
    alpha = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)[..., None]
    dimmed = img * 0.32
    cyan = np.array([0.12, 0.78, 0.98], dtype=np.float32)
    subject_tint = img * 0.72 + cyan * 0.28
    vis = dimmed * (1.0 - alpha) + subject_tint * alpha
    # Crisp bright outline around 0.5 contour
    bin_u8 = (alpha[..., 0] >= 0.5).astype(np.uint8)
    edge = cv2.morphologyEx(bin_u8, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8)) > 0
    vis[edge] = np.array([0.22, 0.85, 1.0], dtype=np.float32)
    return np.ascontiguousarray(np.clip(vis, 0.0, 1.0), dtype=np.float32)


def create_app(
    pipeline: RefocusPipelineProtocol | None = None,
    assets_dir: Path = ASSETS_DIR,
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create and configure the Interactive Refocusing Studio FastAPI application.

    Args:
        pipeline: Optional injected RefocusPipelineProtocol (e.g., mock in tests).
            When None, lazily instantiates ``RefocusPipeline(device="cpu")``.
        assets_dir: Directory containing ``real/`` and ``synthetic/`` sample assets.
        max_image_side: Maximum width/height in pixels for uploaded or sample images.
        max_upload_bytes: Uploads larger than this are rejected with HTTP 413.
    """
    active_pipeline: RefocusPipelineProtocol = (
        pipeline if pipeline is not None else _create_default_pipeline()
    )
    resolved_assets_dir = Path(assets_dir)
    sessions: OrderedDict[str, SessionState] = OrderedDict()
    estimator_cache: dict[str, Any] = {}
    # Sync endpoints run concurrently in Starlette's threadpool, but the pipeline, its depth
    # caches, the session LRU, and model switching are shared mutable state. Serialize all
    # pipeline work so overlapping slider renders and model switches can never interleave.
    pipeline_lock = threading.RLock()
    if hasattr(active_pipeline, "model_key") and hasattr(active_pipeline, "depth_estimator"):
        estimator_cache[str(active_pipeline.model_key)] = active_pipeline.depth_estimator

    app = FastAPI(
        title="ApertureLab — Interactive Neural Refocusing Studio",
        version="2.0.0",
    )
    app.state.pipeline = active_pipeline
    app.state.sessions = sessions

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _store_session(
        image_rgb: FloatImage,
        source_name: str,
        cache_key: str | None,
        focus_presets: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        depth_result = active_pipeline.estimate_depth(
            image_rgb,
            cache_key=cache_key,
            refine=True,
        )
        session_id = uuid.uuid4().hex
        h, w = image_rgb.shape[:2]
        sessions[session_id] = SessionState(
            session_id=session_id,
            source_name=source_name,
            image_rgb=image_rgb,
            depth_result=depth_result,
            width=w,
            height=h,
            cache_key=cache_key,
        )
        while len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)

        raw_vis = depth_to_colormap(depth_result.raw_depth)
        refined_vis = depth_to_colormap(depth_result.active_depth)

        return {
            "session_id": session_id,
            "source_name": source_name,
            "width": w,
            "height": h,
            "depth_ms": round(float(depth_result.inference_ms), 2),
            "model_name": depth_result.model_name,
            "device": depth_result.device,
            "original_b64": encode_rgb_png_b64(image_rgb),
            "raw_depth_b64": encode_rgb_png_b64(raw_vis),
            "refined_depth_b64": encode_rgb_png_b64(refined_vis),
            "focus_presets": focus_presets,
        }

    def _get_session(session_id: str) -> SessionState:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        sessions.move_to_end(session_id)
        return session

    def _build_focus_params(
        req: RefocusRequest | CompareRequest,
        session: SessionState,
        method: RendererMethod,
    ) -> FocusParams:
        focus_point: tuple[int, int] | None = None
        if req.focus_x is not None and req.focus_y is not None:
            fx = int(np.clip(req.focus_x, 0, session.width - 1))
            fy = int(np.clip(req.focus_y, 0, session.height - 1))
            focus_point = (fx, fy)

        return FocusParams(
            focus_depth=req.focus_depth,
            focus_point=focus_point,
            aperture=req.aperture,
            max_blur_radius=req.max_blur_radius,
            focal_range=req.focal_range,
            bokeh_shape=req.bokeh_shape,
            num_layers=req.num_layers,
            highlight_boost=req.highlight_boost,
            use_guided_refinement=req.use_guided_refinement,
            subject_lock=req.subject_lock,
            method=method,
        )

    def _resolve_focus_depth(
        params: FocusParams,
        depth_used: np.ndarray,
        result_params: FocusParams,
        metadata: dict[str, Any],
    ) -> float:
        if "resolved_focus_depth" in metadata:
            return float(metadata["resolved_focus_depth"])
        if params.focus_point is not None:
            if abs(result_params.focus_depth - params.focus_depth) > 1e-6:
                return float(result_params.focus_depth)
            return _sample_patch_depth(depth_used, params.focus_point[0], params.focus_point[1])
        return float(result_params.focus_depth)

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(str(index_file), media_type="text/html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        device, model_name = _extract_pipeline_info(active_pipeline)
        return {
            "status": "ok",
            "device": device,
            "model_name": model_name,
            "model_key": str(getattr(active_pipeline, "model_key", "v2-base")),
            "available_methods": list(active_pipeline.available_methods()),
            "supported_models": sorted(SUPPORTED_DEPTH_MODELS.keys()),
        }

    @app.post("/api/model")
    def switch_model(req: SwitchModelRequest) -> dict[str, Any]:
        with pipeline_lock:
            return _switch_model_locked(req)

    def _switch_model_locked(req: SwitchModelRequest) -> dict[str, Any]:
        if req.model_key not in SUPPORTED_DEPTH_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported model_key '{req.model_key}'. Choose from {sorted(SUPPORTED_DEPTH_MODELS)}.",
            )
        if hasattr(active_pipeline, "depth_estimator"):
            if req.model_key not in estimator_cache:
                from refocus.depth import DepthAnythingV2Estimator

                dev = str(getattr(active_pipeline, "device", DEFAULT_DEVICE))
                estimator_cache[req.model_key] = DepthAnythingV2Estimator(
                    model_key=req.model_key, device=dev
                )
            active_pipeline.depth_estimator = estimator_cache[req.model_key]
            active_pipeline.model_key = req.model_key
        else:
            active_pipeline.model_key = req.model_key

        device, model_name = _extract_pipeline_info(active_pipeline)
        resp: dict[str, Any] = {
            "status": "ok",
            "model_key": req.model_key,
            "model_name": model_name,
            "device": device,
        }
        if req.session_id and req.session_id in sessions:
            session = _get_session(req.session_id)
            depth_result = active_pipeline.estimate_depth(
                session.image_rgb,
                cache_key=session.cache_key,
                refine=True,
            )
            session.depth_result = depth_result
            raw_vis = depth_to_colormap(depth_result.raw_depth)
            refined_vis = depth_to_colormap(depth_result.active_depth)
            resp["depth_ms"] = round(float(depth_result.inference_ms), 2)
            resp["raw_depth_b64"] = encode_rgb_png_b64(raw_vis)
            resp["refined_depth_b64"] = encode_rgb_png_b64(refined_vis)
        return resp

    @app.get("/api/samples")
    def list_samples() -> dict[str, Any]:
        discovered = discover_samples(resolved_assets_dir)
        items = [
            {
                "id": entry.sample_id,
                "name": entry.name,
                "category": entry.category,
                "description": entry.description,
                "challenge": entry.challenge,
                "focus_presets": entry.focus_presets,
                "preview_url": f"/api/samples/{entry.sample_id}/preview",
            }
            for entry in discovered.values()
        ]
        return {"samples": items}

    @app.get("/api/samples/{sample_id}/preview")
    def sample_preview(sample_id: str) -> FileResponse:
        discovered = discover_samples(resolved_assets_dir)
        entry = discovered.get(sample_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")
        return FileResponse(str(entry.path))

    @app.post("/api/session/upload")
    async def create_session_upload(file: UploadFile = File(...)) -> dict[str, Any]:
        raw_bytes = await file.read(max_upload_bytes + 1)
        if len(raw_bytes) > max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds {max_upload_bytes // (1024 * 1024)} MB limit.",
            )
        digest = hashlib.sha1(raw_bytes).hexdigest()[:16]
        source_name = file.filename or f"upload_{digest[:8]}.png"

        def _decode_and_store() -> dict[str, Any]:
            image_rgb = decode_uploaded_image(raw_bytes, max_side=max_image_side)
            with pipeline_lock:
                return _store_session(
                    image_rgb=image_rgb,
                    source_name=source_name,
                    cache_key=f"upload_{digest}_{max_image_side}",
                )

        # Decoding and depth inference take seconds on CPU: keep them off the event loop.
        return await run_in_threadpool(_decode_and_store)

    @app.post("/api/session/sample")
    def create_session_sample(req: SampleSessionRequest) -> dict[str, Any]:
        discovered = discover_samples(resolved_assets_dir)
        entry = discovered.get(req.sample_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Sample '{req.sample_id}' not found.")
        image_rgb = load_image_rgb(entry.path, max_side=max_image_side)
        with pipeline_lock:
            return _store_session(
                image_rgb=image_rgb,
                source_name=entry.name,
                cache_key=f"sample_{entry.sample_id}_{max_image_side}",
                focus_presets=entry.focus_presets,
            )

    def _ensure_session_segmentation(session: SessionState, params: FocusParams) -> Any:
        if not params.subject_lock or params.focus_point is None:
            return None
        if session.segmentation_result is not None:
            return session.segmentation_result
        segment_fn = getattr(active_pipeline, "segment_subjects", None)
        if callable(segment_fn):
            session.segmentation_result = segment_fn(
                session.image_rgb,
                cache_key=session.cache_key,
            )
            return session.segmentation_result
        return None

    @app.post("/api/refocus")
    def refocus_endpoint(req: RefocusRequest) -> dict[str, Any]:
        with pipeline_lock:
            return _refocus_locked(req)

    def _refocus_locked(req: RefocusRequest) -> dict[str, Any]:
        session = _get_session(req.session_id)
        params = _build_focus_params(req, session, method=req.method)
        seg_result = _ensure_session_segmentation(session, params)

        if seg_result is not None:
            result = active_pipeline.refocus(
                session.image_rgb,
                params,
                depth_result=session.depth_result,
                segmentation_result=seg_result,  # type: ignore[call-arg]
                cache_key=session.cache_key,
            )
        else:
            result = active_pipeline.refocus(
                session.image_rgb,
                params,
                depth_result=session.depth_result,
            )
        resolved_depth = _resolve_focus_depth(
            params=params,
            depth_used=result.depth_used,
            result_params=result.params,
            metadata=result.metadata,
        )
        coc_vis = coc_to_colormap(result.coc_map, max(params.max_blur_radius, 1.0))
        subj_mask = result.metadata.get("subject_mask")
        subject_mask_b64 = (
            encode_rgb_png_b64(_render_subject_mask_overlay(session.image_rgb, subj_mask))
            if isinstance(subj_mask, np.ndarray)
            else None
        )

        return {
            "image_b64": encode_rgb_png_b64(result.image_rgb),
            "coc_b64": encode_rgb_png_b64(coc_vis),
            "subject_mask_b64": subject_mask_b64,
            "resolved_focus_depth": round(float(resolved_depth), 4),
            "render_ms": round(float(result.render_ms), 2),
            "method": result.method,
            "subject_locked": bool(result.metadata.get("subject_locked", False)),
            "locked_subject": result.metadata.get("locked_subject_label"),
        }

    @app.post("/api/compare")
    def compare_endpoint(req: CompareRequest) -> dict[str, Any]:
        with pipeline_lock:
            return _compare_locked(req)

    def _compare_locked(req: CompareRequest) -> dict[str, Any]:
        session = _get_session(req.session_id)
        params = _build_focus_params(req, session, method=req.methods[0])
        seg_result = _ensure_session_segmentation(session, params)

        t0 = time.perf_counter()
        if seg_result is not None:
            results_map = active_pipeline.compare_methods(
                session.image_rgb,
                params,
                req.methods,
                depth_result=session.depth_result,
                segmentation_result=seg_result,  # type: ignore[call-arg]
            )
        else:
            results_map = active_pipeline.compare_methods(
                session.image_rgb,
                params,
                req.methods,
                depth_result=session.depth_result,
            )
        total_ms = (time.perf_counter() - t0) * 1000.0

        resolved_depth = float(params.focus_depth)
        serialized: dict[str, Any] = {}
        for method_name, res in results_map.items():
            resolved_depth = _resolve_focus_depth(
                params=params,
                depth_used=res.depth_used,
                result_params=res.params,
                metadata=res.metadata,
            )
            coc_vis = coc_to_colormap(res.coc_map, max(params.max_blur_radius, 1.0))
            serialized[method_name] = {
                "image_b64": encode_rgb_png_b64(res.image_rgb),
                "coc_b64": encode_rgb_png_b64(coc_vis),
                "render_ms": round(float(res.render_ms), 2),
                "method": res.method,
            }

        return {
            "resolved_focus_depth": round(float(resolved_depth), 4),
            "total_render_ms": round(total_ms, 2),
            "results": serialized,
        }

    return app
