"""AI Subject-Aware Instance Segmentation, Silhouette Matting & Focus Lock.

Solves two fundamental failure modes of pure depth-plane refocusing:
1. Angled or leaning 3D subjects (e.g., a person whose head leans back while feet
   are forward, or a diagonal motorcycle spanning headlight to taillight) span
   multiple depth values and get sliced by a narrow optical focal plane.
2. Thin protruding structures (handlebars, mirrors, brake levers, shoes, hair)
   often drop out of coarse monocular depth predictions.

Pipeline:
- Detects per-object instance masks once per photo via pretrained Mask R-CNN
  (ResNet50-FPN, cached in memory/disk on CPU).
- Selects the exact clicked instance (merging small held accessories like phones
  or books when clicking a person, and disambiguating overlapping instances by
  depth proximity).
- Refines the coarse 28x28 RoI mask to pixel-accurate silhouettes using
  full-resolution RGB-guided alpha matting (`GuidedDepthRefiner(subsample=1)`).
- Unifies the locked subject's effective depth toward its anchor disparity so
  the entire subject stays razor-sharp from head to toe while every other
  person/object at different depths blurs naturally.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import cv2
import numpy as np
from numpy.typing import NDArray

from refocus.config import DEFAULT_DEVICE
from refocus.interfaces import CoCEngine
from refocus.io_utils import validate_depth_map, validate_rgb_image
from refocus.optics.coc import sample_focus_depth
from refocus.optics.refinement import GuidedDepthRefiner
from refocus.types import FloatImage, FloatMap, FocusParams

# Small held or worn accessories that should stay sharp together with a clicked person
_HELD_ACCESSORY_LABELS: frozenset[str] = frozenset(
    {
        "cell phone",
        "book",
        "cup",
        "bottle",
        "wine glass",
        "handbag",
        "backpack",
        "suitcase",
        "tie",
        "umbrella",
        "sports ball",
        "laptop",
        "remote",
        "toothbrush",
        "tennis racket",
        "baseball bat",
        "skateboard",
    }
)


@dataclass(frozen=True)
class SubjectInstance:
    """Single detected object instance with a soft probability mask in [0, 1]."""

    label: str
    score: float
    mask: FloatMap
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class SubjectSegmentationResult:
    """All detected object instances for one image."""

    instances: list[SubjectInstance]
    model_name: str
    inference_ms: float
    from_cache: bool = False


@runtime_checkable
class SubjectSegmenter(Protocol):
    """Protocol for object/person instance segmentation backends."""

    model_name: str

    def segment(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
    ) -> SubjectSegmentationResult: ...


def _make_image_hash(image_rgb: FloatImage) -> str:
    h, w = image_rgb.shape[:2]
    u8 = np.round(image_rgb * 255.0).astype(np.uint8)
    digest = hashlib.sha256(u8.tobytes()).hexdigest()[:16]
    return f"{w}x{h}_{digest}"


class MaskRCNNSubjectSegmenter:
    """Pretrained Torchvision Mask R-CNN (ResNet50-FPN) CPU instance segmenter with LRU cache."""

    model_name: str = "torchvision/maskrcnn_resnet50_fpn"

    def __init__(
        self,
        score_threshold: float = 0.45,
        device: str = DEFAULT_DEVICE,
        max_cache_items: int = 8,
    ) -> None:
        self.score_threshold = float(score_threshold)
        self.device = str(device)
        self._max_cache_items = max(1, int(max_cache_items))
        self._cache: OrderedDict[str, SubjectSegmentationResult] = OrderedDict()
        self._model = None
        self._categories: list[str] = []

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from torchvision.models.detection import (
            MaskRCNN_ResNet50_FPN_Weights,
            maskrcnn_resnet50_fpn,
        )

        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        self._categories = list(weights.meta["categories"])
        model = maskrcnn_resnet50_fpn(weights=weights)
        model.to(torch.device(self.device))
        model.eval()
        self._model = model

    def segment(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
    ) -> SubjectSegmentationResult:
        img = validate_rgb_image(image_rgb)
        key = cache_key or _make_image_hash(img)
        if key in self._cache:
            self._cache.move_to_end(key)
            cached = self._cache[key]
            return SubjectSegmentationResult(
                instances=cached.instances,
                model_name=cached.model_name,
                inference_ms=0.0,
                from_cache=True,
            )

        import torch

        self._ensure_loaded()
        assert self._model is not None

        t0 = time.perf_counter()
        tensor = torch.from_numpy(img).permute(2, 0, 1).to(dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            pred = self._model([tensor])[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        scores = pred["scores"].detach().cpu().numpy()
        labels = pred["labels"].detach().cpu().numpy()
        boxes = pred["boxes"].detach().cpu().numpy()
        masks = pred["masks"].detach().cpu().numpy()  # (N, 1, H, W)

        instances: list[SubjectInstance] = []
        for idx in range(len(scores)):
            sc = float(scores[idx])
            if sc < self.score_threshold:
                continue
            lbl_idx = int(labels[idx])
            lbl = self._categories[lbl_idx] if 0 <= lbl_idx < len(self._categories) else f"class_{lbl_idx}"
            mask_2d = np.ascontiguousarray(np.clip(masks[idx, 0], 0.0, 1.0), dtype=np.float32)
            box = tuple(float(v) for v in boxes[idx].tolist())
            instances.append(
                SubjectInstance(
                    label=lbl,
                    score=sc,
                    mask=mask_2d,
                    bbox=(box[0], box[1], box[2], box[3]),
                )
            )

        result = SubjectSegmentationResult(
            instances=instances,
            model_name=self.model_name,
            inference_ms=elapsed_ms,
            from_cache=False,
        )
        self._cache[key] = result
        while len(self._cache) > self._max_cache_items:
            self._cache.popitem(last=False)
        return result


class MockSubjectSegmenter:
    """Deterministic offline instance segmenter for fast unit tests."""

    model_name: str = "mock-subject-segmenter"

    def __init__(self, instances: list[SubjectInstance] | None = None) -> None:
        self._preset_instances = instances

    def segment(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
    ) -> SubjectSegmentationResult:
        img = validate_rgb_image(image_rgb)
        if self._preset_instances is not None:
            return SubjectSegmentationResult(
                instances=list(self._preset_instances),
                model_name=self.model_name,
                inference_ms=0.2,
                from_cache=False,
            )

        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        y0, y1 = h // 4, (3 * h) // 4
        x0, x1 = w // 4, (3 * w) // 4
        mask[y0:y1, x0:x1] = 1.0
        inst = SubjectInstance(
            label="person",
            score=0.98,
            mask=mask,
            bbox=(float(x0), float(y0), float(x1), float(y1)),
        )
        return SubjectSegmentationResult(
            instances=[inst],
            model_name=self.model_name,
            inference_ms=0.2,
            from_cache=False,
        )


def select_subject_at_point(
    seg_result: SubjectSegmentationResult,
    x: int,
    y: int,
    depth_map: FloatMap | None = None,
    *,
    prob_threshold: float = 0.35,
    search_radius: int = 5,
) -> tuple[FloatMap, str] | None:
    """Select the object instance containing clicked pixel `(x, y)`.

    Disambiguates overlapping instances (e.g., overlapping people or a person holding
    a phone/book) using depth proximity and merges small held accessories with a clicked person.
    """
    if not seg_result.instances:
        return None

    h, w = seg_result.instances[0].mask.shape
    cx = int(np.clip(int(x), 0, w - 1))
    cy = int(np.clip(int(y), 0, h - 1))

    y0 = max(0, cy - search_radius)
    y1 = min(h, cy + search_radius + 1)
    x0 = max(0, cx - search_radius)
    x1 = min(w, cx + search_radius + 1)

    candidates: list[tuple[SubjectInstance, float]] = []
    for inst in seg_result.instances:
        direct_p = float(inst.mask[cy, cx])
        local_p = float(np.max(inst.mask[y0:y1, x0:x1]))
        if direct_p >= prob_threshold:
            candidates.append((inst, direct_p + 1.0))
        elif local_p >= max(prob_threshold, 0.45):
            candidates.append((inst, local_p))

    if not candidates:
        return None

    clicked_depth = sample_focus_depth(depth_map, cx, cy, patch_radius=3) if depth_map is not None else None

    # Prefer person over a small held accessory if user clicked right on their phone/book
    non_accessory = [(inst, p) for inst, p in candidates if inst.label not in _HELD_ACCESSORY_LABELS]
    pool = non_accessory if non_accessory else candidates

    def _rank_key(item: tuple[SubjectInstance, float]) -> tuple[float, float, float]:
        inst, hit_p = item
        area = float(np.sum(inst.mask > 0.5))
        if clicked_depth is not None and depth_map is not None:
            core = inst.mask > 0.5
            if np.any(core):
                inst_depth = float(np.median(depth_map[core]))
                depth_err = abs(inst_depth - clicked_depth)
            else:
                depth_err = 1.0
        else:
            depth_err = 0.0
        # Prefer direct hit, closest matching depth (within tolerance), then smaller specific mask
        direct_penalty = 0.0 if hit_p >= 1.0 else 0.25
        return (direct_penalty + round(depth_err, 2), area, -inst.score)

    chosen, _ = min(pool, key=_rank_key)
    combined_mask = chosen.mask.copy()

    # If the chosen subject is a person, merge small held accessories overlapping them at matching depth
    if chosen.label == "person":
        chosen_bin = chosen.mask > 0.4
        chosen_area = max(float(np.sum(chosen_bin)), 1.0)
        chosen_depth = (
            float(np.median(depth_map[chosen_bin]))
            if (depth_map is not None and np.any(chosen_bin))
            else None
        )
        # Slightly dilate person mask to catch held objects touching fingers
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        person_reach = cv2.dilate(chosen_bin.astype(np.uint8), k, iterations=1) > 0

        for other in seg_result.instances:
            if other is chosen or other.label not in _HELD_ACCESSORY_LABELS:
                continue
            other_bin = other.mask > 0.4
            other_area = float(np.sum(other_bin))
            if other_area <= 0.0 or other_area > 0.45 * chosen_area:
                continue
            overlap_ratio = float(np.sum(other_bin & person_reach)) / other_area
            if overlap_ratio < 0.25:
                continue
            if chosen_depth is not None and depth_map is not None:
                other_depth = float(np.median(depth_map[other_bin]))
                if abs(other_depth - chosen_depth) > 0.18:
                    continue
            combined_mask = np.maximum(combined_mask, other.mask)

    return np.ascontiguousarray(combined_mask, dtype=np.float32), chosen.label


def refine_subject_matte(
    image_rgb: FloatImage,
    raw_mask: FloatMap,
    depth_map: FloatMap | None = None,
    *,
    radius: int = 8,
    eps: float = 1e-4,
) -> FloatMap:
    """Snap a coarse Mask R-CNN probability mask pixel-tight onto RGB object boundaries.

    Uses full-resolution RGB-guided filtering (`subsample=1`) so fine silhouettes
    (hair, hoodie contours, handlebars, mirrors, shoes) are razor-crisp without halos.
    """
    img = validate_rgb_image(image_rgb)
    mask = np.ascontiguousarray(np.clip(np.asarray(raw_mask, dtype=np.float32), 0.0, 1.0))

    # Gently preserve thin protruding parts near probability 0.16..0.60 before RGB edge snapping
    soft_seed = np.clip((mask - np.float32(0.16)) / np.float32(0.46), 0.0, 1.0).astype(np.float32)

    # Full-resolution RGB-guided alpha matting
    matted = GuidedDepthRefiner(subsample=1).refine(img, soft_seed, radius=radius, eps=eps)
    alpha = np.clip((matted - np.float32(0.26)) / np.float32(0.48), 0.0, 1.0).astype(np.float32)

    # Background hole guard: punch out low-confidence enclosed gaps (e.g., between arms or forks)
    # whose depth lies far behind the subject, while keeping high-confidence mask pixels intact.
    if depth_map is not None:
        d = validate_depth_map(depth_map, expected_hw=img.shape[:2])
        core = mask >= 0.70
        if np.any(core):
            d_low = float(np.percentile(d[core], 10))
            far_gap = (mask < 0.55) & (d < d_low - 0.22)
            if np.any(far_gap):
                alpha = np.where(far_gap, np.float32(0.0), alpha).astype(np.float32)

    return np.ascontiguousarray(np.clip(alpha, 0.0, 1.0), dtype=np.float32)


def apply_subject_focus_lock(
    depth_map: FloatMap,
    subject_alpha: FloatMap,
    params: FocusParams,
    coc_engine: CoCEngine,
) -> tuple[FloatMap, FloatMap, float]:
    """Unify effective depth inside the locked subject and compute signed CoC.

    Returns ``(effective_depth, signed_coc, subject_anchor_depth)`` where the
    entire locked subject receives ``CoC = 0.0`` while all other objects retain
    their physical depth-dependent blur relative to ``subject_anchor_depth``.
    """
    d = validate_depth_map(depth_map)
    alpha = np.ascontiguousarray(np.clip(np.asarray(subject_alpha, dtype=np.float32), 0.0, 1.0))

    core = alpha > 0.65
    if np.any(core):
        d_subject = float(np.median(d[core]))
    else:
        d_subject = float(params.focus_depth)

    d_eff = ((np.float32(1.0) - alpha) * d + alpha * np.float32(d_subject)).astype(np.float32)
    locked_params = replace(params, focus_depth=d_subject)
    coc = coc_engine.compute_coc(d_eff, locked_params)

    # Guarantee exact 0.0 CoC across the locked subject core and smooth zero transition on edge
    coc_locked = np.where(
        alpha > np.float32(0.85),
        np.float32(0.0),
        coc * (np.float32(1.0) - alpha),
    ).astype(np.float32)
    return (
        np.ascontiguousarray(d_eff, dtype=np.float32),
        np.ascontiguousarray(coc_locked, dtype=np.float32),
        d_subject,
    )
