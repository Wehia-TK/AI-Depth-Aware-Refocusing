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
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from refocus.config import DEFAULT_DEVICE
from refocus.interfaces import CoCEngine
from refocus.io_utils import validate_depth_map, validate_rgb_image
from refocus.optics.coc import sample_focus_depth
from refocus.optics.refinement import GuidedDepthRefiner
from refocus.types import FloatImage, FloatMap, FocusParams

_LOG = logging.getLogger(__name__)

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


# Background-surface COCO labels that should never swallow a whole scene as a foreground lock
_SURFACE_BACKGROUND_LABELS: frozenset[str] = frozenset({"dining table", "bed", "couch"})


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

    total_px = float(max(h * w, 1))
    candidates: list[tuple[SubjectInstance, float]] = []
    for inst in seg_result.instances:
        area_frac = float(np.sum(inst.mask > 0.45)) / total_px
        # Reject full-frame background surfaces (e.g., dining table covering 97% behind a cup)
        if area_frac > 0.85:
            continue
        if inst.label in _SURFACE_BACKGROUND_LABELS and area_frac > 0.55:
            continue
        direct_p = float(inst.mask[cy, cx])
        local_p = float(np.max(inst.mask[y0:y1, x0:x1]))
        if direct_p >= prob_threshold:
            candidates.append((inst, direct_p + 1.0))
        elif local_p >= max(prob_threshold, 0.45):
            candidates.append((inst, local_p))

    if not candidates:
        return None

    clicked_depth = sample_focus_depth(depth_map, cx, cy, patch_radius=3) if depth_map is not None else None

    # Only prefer a clicked `person` over a held accessory (e.g., phone/book in hand);
    # do NOT let `dining table` or other objects suppress clicking a standalone `cup` or `bottle`.
    person_candidates = [(inst, p) for inst, p in candidates if inst.label == "person"]
    if person_candidates:
        non_accessory = [(inst, p) for inst, p in candidates if inst.label not in _HELD_ACCESSORY_LABELS]
        pool = non_accessory if non_accessory else candidates
    else:
        pool = candidates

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


def snap_click_to_subject(
    subject_mask: FloatMap,
    x: int,
    y: int,
    *,
    confident: float = 0.5,
    radius: int = 16,
) -> tuple[int, int]:
    """Move a click that landed on a subject's soft mask edge onto its nearest confident pixel.

    Subject selection deliberately accepts near-miss clicks (a few pixels off a thin
    handlebar or mirror). Such a click usually sits on *background* at the mask's soft
    boundary, so using it verbatim as the SAM point prompt and depth anchor would anchor
    the lock to the background and carve the chosen subject out of its own matte.
    Clicks already on a confident subject pixel are returned unchanged.
    """
    mask = np.asarray(subject_mask, dtype=np.float32)
    h, w = mask.shape
    cx = int(np.clip(int(x), 0, w - 1))
    cy = int(np.clip(int(y), 0, h - 1))
    if mask[cy, cx] >= confident:
        return cx, cy
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    ys, xs = np.nonzero(mask[y0:y1, x0:x1] >= confident)
    if ys.size == 0:
        return cx, cy
    k = int(np.argmin((ys + y0 - cy) ** 2 + (xs + x0 - cx) ** 2))
    return int(xs[k] + x0), int(ys[k] + y0)


def refine_subject_matte(
    image_rgb: FloatImage,
    raw_mask: FloatMap,
    depth_map: FloatMap | None = None,
    *,
    anchor_depth: float | None = None,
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

    # Depth-gated enclosed-gap & foreground-occluder hole punch:
    # - Punches out distant background visible through handlebars, forks, spokes, arms, or legs.
    # - Punches out closer foreground occluders (e.g., a curved staircase rim crossing in front
    #   of a background person) when anchored to the clicked pixel's disparity.
    if depth_map is not None:
        d = validate_depth_map(depth_map, expected_hw=img.shape[:2])
        core = alpha >= 0.70
        if np.any(core):
            d_core = d[core]
            d_med = float(np.median(d_core))
            if anchor_depth is not None:
                # The anchor is only trustworthy if a real share of the subject actually sits
                # at that depth. A click on a thin part (handlebar, mirror) that monocular depth
                # assigns background disparity would otherwise trigger the occluder branch
                # below and carve the whole chosen subject out of its own matte.
                support = float(np.mean(np.abs(d_core - np.float32(anchor_depth)) <= 0.08))
                if support < 0.15:
                    anchor_depth = None
            if anchor_depth is not None and (d_med - anchor_depth) > 0.08:
                # A closer foreground occluder (e.g., staircase wall) is inflating d_med above the
                # clicked background subject — anchor strictly to anchor_depth to punch out occluder.
                d_ref_back = float(anchor_depth)
                d_ref_front = float(anchor_depth)
                margin_back = 0.20
                margin_front = 0.16
            else:
                # Normal object click: use the object's median body depth as the back-floor anchor
                # so clicking the front lip of an angled 3D object (e.g., coffee cup rim) never
                # slices off its own interior/back rim, while distant background gaps behind
                # handlebars/forks/spokes are still cleanly punched out.
                d_ref_back = min(d_med, float(anchor_depth)) if anchor_depth is not None else d_med
                d_ref_front = max(d_med, float(anchor_depth)) if anchor_depth is not None else d_med
                upper_spread = max(0.0, float(np.percentile(d_core, 80)) - d_med)
                margin = min(0.28, max(0.22, 2.2 * upper_spread))
                margin_back = margin
                margin_front = min(0.24, margin) if anchor_depth is not None else margin

            d_floor = d_ref_back - margin_back
            d_ceil = d_ref_front + margin_front
            transition = 0.08
            keep_back = np.clip(
                (d - np.float32(d_floor - transition)) / np.float32(transition), 0.0, 1.0
            )
            keep_front = np.clip(
                (np.float32(d_ceil + transition) - d) / np.float32(transition), 0.0, 1.0
            )
            depth_keep = (keep_back * keep_front).astype(np.float32)
            # Snap punched hole boundaries crisply onto thin RGB edges (handlebars, spokes, forks)
            depth_keep = GuidedDepthRefiner(subsample=1).refine(
                img, depth_keep, radius=max(3, radius // 2), eps=eps
            )
            depth_keep = np.clip((depth_keep - np.float32(0.20)) / np.float32(0.60), 0.0, 1.0)
            alpha = (alpha * depth_keep).astype(np.float32)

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


class SlimSAMRefiner:
    """Open-vocabulary click/box-prompted SlimSAM silhouette refiner with embedding cache.

    Encodes each image once on CPU and caches the image embedding tensor so
    subsequent point/box mask decodes run in ~100 ms on CPU.
    """

    model_name: str = "Zigeng/SlimSAM-uniform-50"

    def __init__(
        self,
        model_id: str = "Zigeng/SlimSAM-uniform-50",
        device: str = DEFAULT_DEVICE,
        max_cache_items: int = 8,
    ) -> None:
        self.model_id = str(model_id)
        self.model_name = self.model_id
        self.device = str(device)
        self._max_cache_items = max(1, int(max_cache_items))
        self._emb_cache: OrderedDict[str, tuple[object, object, object]] = OrderedDict()
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import SamModel, SamProcessor

        self._processor = SamProcessor.from_pretrained(self.model_id)
        model = SamModel.from_pretrained(self.model_id)
        model.to(torch.device(self.device))
        model.eval()
        self._model = model

    def _get_embeddings(
        self,
        image_rgb: FloatImage,
        cache_key: str | None = None,
    ) -> tuple[object, object, object, object]:
        import torch
        from PIL import Image

        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        key = cache_key or _make_image_hash(image_rgb)
        pil_img = Image.fromarray(np.round(image_rgb * 255.0).astype(np.uint8))

        if key in self._emb_cache:
            self._emb_cache.move_to_end(key)
            emb, orig_sizes, reshaped_sizes = self._emb_cache[key]
            return pil_img, emb, orig_sizes, reshaped_sizes

        inputs = self._processor(pil_img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.inference_mode():
            emb = self._model.get_image_embeddings(pixel_values)
        orig_sizes = inputs["original_sizes"]
        reshaped_sizes = inputs["reshaped_input_sizes"]

        self._emb_cache[key] = (emb, orig_sizes, reshaped_sizes)
        while len(self._emb_cache) > self._max_cache_items:
            self._emb_cache.popitem(last=False)
        return pil_img, emb, orig_sizes, reshaped_sizes

    def refine_box_and_point(
        self,
        image_rgb: FloatImage,
        raw_mrcnn_mask: FloatMap,
        x: int,
        y: int,
        depth_map: FloatMap | None = None,
        *,
        cache_key: str | None = None,
    ) -> FloatMap:
        """Refine a Mask R-CNN whole-object proposal to a crisp 256x256 SlimSAM silhouette."""
        import torch

        img = validate_rgb_image(image_rgb)
        h, w = img.shape[:2]
        raw_m = np.ascontiguousarray(np.clip(raw_mrcnn_mask, 0.0, 1.0), dtype=np.float32)

        ys, xs = np.where(raw_m > 0.35)
        if ys.size < 16:
            return refine_subject_matte(img, raw_m, depth_map=depth_map, radius=6, eps=1e-4)

        box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        # Prompt SAM and anchor depth on the subject itself, even for near-miss edge clicks
        cx, cy = snap_click_to_subject(raw_m, x, y)

        pil_img, emb, orig_sizes, reshaped_sizes = self._get_embeddings(img, cache_key=cache_key)
        assert self._processor is not None and self._model is not None

        inp = self._processor(
            pil_img,
            input_boxes=[[box]],
            input_points=[[[cx, cy]]],
            return_tensors="pt",
        )
        with torch.inference_mode():
            out = self._model(
                image_embeddings=emb,
                input_boxes=inp["input_boxes"].to(self.device),
                input_points=inp["input_points"].to(self.device),
                multimask_output=True,
            )

        logits = self._processor.image_processor.post_process_masks(
            out.pred_masks.cpu(),
            orig_sizes,
            reshaped_sizes,
            binarize=False,
        )[0][0].numpy()
        ious = out.iou_scores[0, 0].detach().cpu().numpy()

        # Pick the highest-IoU candidate that covers the Mask R-CNN core well
        mrcnn_bin = raw_m > 0.5
        best_idx = int(np.argmax(ious))
        best_score = -1.0
        for k in range(logits.shape[0]):
            cand_bin = logits[k] > 0.0
            inter = float(np.sum(cand_bin & mrcnn_bin))
            union = max(float(np.sum(cand_bin | mrcnn_bin)), 1.0)
            score = 0.5 * float(ious[k]) + 0.5 * (inter / union)
            if score > best_score:
                best_score = score
                best_idx = k

        sam_prob = (1.0 / (1.0 + np.exp(-np.clip(logits[best_idx], -10.0, 10.0)))).astype(np.float32)

        # Depth-consistency guard: reject stray background pieces inside the rectangular box
        # (e.g., a wooden bench rail above a motorcycle seat) where Mask R-CNN is absent AND
        # depth disagrees significantly with the object's core depth range.
        if depth_map is not None:
            d = validate_depth_map(depth_map, expected_hw=(h, w))
            core = raw_m >= 0.65
            if np.any(core):
                d_low = float(np.percentile(d[core], 10))
                d_high = float(np.percentile(d[core], 95))
                stray_bg = (raw_m < 0.35) & ((d < d_low - 0.16) | (d > d_high + 0.16))
                sam_prob = np.where(stray_bg, np.float32(0.0), sam_prob).astype(np.float32)

        # Fuse crisp SlimSAM silhouette with Mask R-CNN whole-object prior, then RGB-guided finish.
        # Anchor on confident subject pixels near the (snapped) click so soft-edge background
        # pixels inside the 7x7 sampling patch cannot drag the anchor off the subject.
        clicked_d: float | None = None
        if depth_map is not None:
            d_anchor = validate_depth_map(depth_map, expected_hw=(h, w))
            y0, y1 = max(0, cy - 3), min(h, cy + 4)
            x0, x1 = max(0, cx - 3), min(w, cx + 4)
            near_core = raw_m[y0:y1, x0:x1] >= 0.5
            patch = d_anchor[y0:y1, x0:x1]
            clicked_d = float(np.median(patch[near_core])) if np.any(near_core) else float(
                np.median(patch)
            )
        fused = np.clip(0.75 * sam_prob + 0.35 * raw_m, 0.0, 1.0).astype(np.float32)
        return refine_subject_matte(
            img,
            fused,
            depth_map=depth_map,
            anchor_depth=clicked_d,
            radius=5,
            eps=1e-4,
        )

    def segment_at_point(
        self,
        image_rgb: FloatImage,
        x: int,
        y: int,
        depth_map: FloatMap | None = None,
        *,
        cache_key: str | None = None,
    ) -> tuple[FloatMap, str] | None:
        """Open-vocabulary single-click object segmentation via SlimSAM."""
        import torch

        img = validate_rgb_image(image_rgb)
        h, w = img.shape[:2]
        cx = int(np.clip(int(x), 0, w - 1))
        cy = int(np.clip(int(y), 0, h - 1))

        pil_img, emb, orig_sizes, reshaped_sizes = self._get_embeddings(img, cache_key=cache_key)
        assert self._processor is not None and self._model is not None

        inp = self._processor(pil_img, input_points=[[[cx, cy]]], return_tensors="pt")
        with torch.inference_mode():
            out = self._model(
                image_embeddings=emb,
                input_points=inp["input_points"].to(self.device),
                multimask_output=True,
            )

        logits = self._processor.image_processor.post_process_masks(
            out.pred_masks.cpu(),
            orig_sizes,
            reshaped_sizes,
            binarize=False,
        )[0][0].numpy()
        ious = out.iou_scores[0, 0].detach().cpu().numpy()

        clicked_d = sample_focus_depth(depth_map, cx, cy, patch_radius=3) if depth_map is not None else None
        # Prefer whole-object SAM proposals (meaningful area) over tiny 0.1% bolt/sliver subparts
        valid_candidates: list[tuple[float, int, float]] = []
        for k in range(logits.shape[0]):
            cand_bin = logits[k] > 0.0
            area = float(np.mean(cand_bin))
            if not (0.0005 <= area <= 0.55):
                continue
            cand_iou = float(ious[k])
            if cand_iou < 0.45:
                continue
            depth_err = 0.0
            if clicked_d is not None and depth_map is not None and np.any(cand_bin):
                cand_d = float(np.median(depth_map[cand_bin]))
                depth_err = abs(cand_d - clicked_d)
                if depth_err > 0.16:
                    continue
                # Never let a tiny edge speck shift focus depth away from the clicked pixel
                if area < 0.004 and depth_err > 0.05:
                    continue
            # Bonus favors whole objects (~1%-15%) over microscopic 0.1% details
            scale_bonus = 0.22 * min(1.0, area / 0.03)
            score = cand_iou + scale_bonus - 0.5 * depth_err
            valid_candidates.append((score, k, area))

        if not valid_candidates:
            return None

        # If any candidate is >= 0.4% area, ignore tiny < 0.25% specks
        substantial = [c for c in valid_candidates if c[2] >= 0.004]
        chosen_pool = substantial if substantial else valid_candidates
        _, best_idx, _ = max(chosen_pool, key=lambda c: c[0])

        sam_prob = (1.0 / (1.0 + np.exp(-np.clip(logits[best_idx], -10.0, 10.0)))).astype(np.float32)
        alpha = refine_subject_matte(
            img,
            sam_prob,
            depth_map=depth_map,
            anchor_depth=clicked_d,
            radius=4,
            eps=1e-4,
        )
        return alpha, "object"


class HybridSubjectSegmenter:
    """Two-stage AI Subject Lock: Mask R-CNN whole-object priors + SlimSAM pixel-crisp masks.

    - Clicking a known semantic object (person, motorcycle, cat, chair, etc.): Mask R-CNN
      identifies the entire multi-part subject (including held phones/books) and SlimSAM
      refines its bounding box + click point to a crisp silhouette with depth-consistency gating.
    - Clicking any non-COCO object (bucket, cardboard box, bench, mug, lamp, etc.): SlimSAM
      segments the exact clicked object open-vocabulary.
    """

    model_name: str = "hybrid/maskrcnn+slimsam"

    def __init__(
        self,
        device: str = DEFAULT_DEVICE,
        score_threshold: float = 0.45,
        use_sam: bool = True,
    ) -> None:
        self.device = str(device)
        self.mrcnn = MaskRCNNSubjectSegmenter(score_threshold=score_threshold, device=device)
        self.sam = SlimSAMRefiner(device=device) if use_sam else None

    def segment(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
    ) -> SubjectSegmentationResult:
        return self.mrcnn.segment(image_rgb, cache_key=cache_key)

    def resolve_subject_mask(
        self,
        image_rgb: FloatImage,
        x: int,
        y: int,
        depth_map: FloatMap | None = None,
        *,
        seg_result: SubjectSegmentationResult | None = None,
        cache_key: str | None = None,
        guided_radius: int = 8,
        guided_eps: float = 1e-4,
    ) -> tuple[FloatMap, str] | None:
        """Resolve a pixel-accurate subject alpha matte at clicked pixel `(x, y)`."""
        seg = seg_result if seg_result is not None else self.segment(image_rgb, cache_key=cache_key)
        picked = select_subject_at_point(seg, x, y, depth_map=depth_map)

        if picked is not None:
            raw_mask, label = picked
            if self.sam is not None:
                try:
                    alpha = self.sam.refine_box_and_point(
                        image_rgb,
                        raw_mask,
                        x,
                        y,
                        depth_map=depth_map,
                        cache_key=cache_key,
                    )
                    return alpha, label
                except Exception:  # noqa: BLE001 - degrade gracefully to Mask R-CNN matte
                    _LOG.warning(
                        "SlimSAM box refinement failed; using Mask R-CNN matte", exc_info=True
                    )
            alpha = refine_subject_matte(
                image_rgb,
                raw_mask,
                depth_map=depth_map,
                radius=guided_radius,
                eps=min(guided_eps, 1e-4),
            )
            return alpha, label

        if self.sam is not None:
            try:
                return self.sam.segment_at_point(
                    image_rgb,
                    x,
                    y,
                    depth_map=depth_map,
                    cache_key=cache_key,
                )
            except Exception:  # noqa: BLE001 - subject lock is optional; fall back to depth focus
                _LOG.warning("SlimSAM open-vocabulary segmentation failed", exc_info=True)
                return None

        return None

