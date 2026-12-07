"""Unified AI-Assisted Depth-Aware Refocusing Pipeline (Topic 07 — TKT-06).

Connects monocular depth estimation (TKT-01), RGB-guided depth refinement and
thin-lens Circle of Confusion optics (TKT-02), baseline renderers (TKT-03),
and occlusion-aware bokeh renderers (TKT-04) behind a single ergonomic facade
implementing :class:`RefocusPipelineProtocol`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from refocus.config import DEFAULT_DEVICE
from refocus.depth import DepthAnythingV2Estimator
from refocus.interfaces import (
    CoCEngine,
    DepthEstimator,
    DepthRefiner,
)
from refocus.io_utils import validate_depth_map, validate_rgb_image
from refocus.optics import (
    GuidedDepthRefiner,
    HybridSubjectSegmenter,
    SubjectSegmentationResult,
    SubjectSegmenter,
    ThinLensCoCEngine,
    apply_subject_focus_lock,
    refine_subject_matte,
    sample_focus_depth,
    select_subject_at_point,
)
from refocus.renderers.registry import get_renderer, list_renderers
from refocus.types import (
    DepthResult,
    FloatImage,
    FloatMap,
    FocusParams,
    RefocusResult,
    RendererMethod,
)


class RefocusPipeline:
    """End-to-end refocusing facade implementing :class:`RefocusPipelineProtocol`.

    Defaults to CPU inference (`DEFAULT_DEVICE = "cpu"`), Depth Anything V2 Small
    (`"v2-small"`), fast RGB-guided depth refinement, and thin-lens CoC optics.
    All components are injectable for deterministic offline testing and ablations.
    """

    def __init__(
        self,
        depth_estimator: DepthEstimator | None = None,
        depth_refiner: DepthRefiner | None = None,
        coc_engine: CoCEngine | None = None,
        subject_segmenter: SubjectSegmenter | None = None,
        model_key: str = "v2-small",
        device: str = DEFAULT_DEVICE,
    ) -> None:
        self.model_key: str = model_key
        self.device: str = device
        self.depth_estimator: DepthEstimator = (
            depth_estimator
            if depth_estimator is not None
            else DepthAnythingV2Estimator(model_key=model_key, device=device)
        )
        self.depth_refiner: DepthRefiner = (
            depth_refiner if depth_refiner is not None else GuidedDepthRefiner()
        )
        self.coc_engine: CoCEngine = (
            coc_engine if coc_engine is not None else ThinLensCoCEngine()
        )
        self._subject_segmenter: SubjectSegmenter | None = subject_segmenter

    @property
    def subject_segmenter(self) -> SubjectSegmenter:
        """Lazily initialize the hybrid Mask R-CNN + SlimSAM segmenter when Subject Lock is used."""
        if self._subject_segmenter is None:
            self._subject_segmenter = HybridSubjectSegmenter(device=self.device)
        return self._subject_segmenter

    def segment_subjects(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
    ) -> SubjectSegmentationResult:
        """Detect per-object instance masks for Subject-Aware Focus Lock."""
        img = validate_rgb_image(image_rgb)
        return self.subject_segmenter.segment(img, cache_key=cache_key)

    def available_methods(self) -> list[str]:
        """Return the canonical ordered list of available refocusing methods."""
        return list_renderers()

    def estimate_depth(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
        refine: bool = True,
        guided_radius: int = 5,
        guided_eps: float = 2e-3,
    ) -> DepthResult:
        """Estimate normalized disparity `[0, 1]` and optionally apply RGB-guided refinement."""
        img = validate_rgb_image(image_rgb)
        base = self.depth_estimator.estimate(img, cache_key=cache_key)

        if refine:
            refined = self.depth_refiner.refine(
                img,
                base.raw_depth,
                radius=guided_radius,
                eps=guided_eps,
            )
            return replace(base, refined_depth=refined)

        return replace(base, refined_depth=None)

    def refocus(
        self,
        image_rgb: FloatImage,
        params: FocusParams,
        *,
        depth_result: DepthResult | None = None,
        segmentation_result: SubjectSegmentationResult | None = None,
        cache_key: str | None = None,
    ) -> RefocusResult:
        """Refocus an RGB image according to ``params``.

        - Reuses ``depth_result`` when provided; otherwise runs :meth:`estimate_depth`.
        - Strictly selects raw vs. refined depth based on ``params.use_guided_refinement``
          so guided-filter ablations work reliably even when sharing a ``DepthResult``.
        - Resolves ``params.focus_point`` via :func:`sample_focus_depth` when specified.
        - When ``params.subject_lock`` is enabled and ``params.focus_point`` hits a detected
          object/person, applies RGB-guided silhouette matting and subject depth unification
          so the entire clicked subject stays razor-sharp from head to toe.
        """
        img = validate_rgb_image(image_rgb)
        h, w = img.shape[:2]

        if depth_result is None:
            depth_result = self.estimate_depth(
                img,
                cache_key=cache_key,
                refine=params.use_guided_refinement,
                guided_radius=params.guided_radius,
                guided_eps=params.guided_eps,
            )
        elif params.use_guided_refinement and depth_result.refined_depth is None:
            refined = self.depth_refiner.refine(
                img,
                depth_result.raw_depth,
                radius=params.guided_radius,
                eps=params.guided_eps,
            )
            depth_result = replace(depth_result, refined_depth=refined)

        if params.use_guided_refinement:
            assert depth_result.refined_depth is not None
            active_depth = validate_depth_map(depth_result.refined_depth, expected_hw=(h, w))
        else:
            active_depth = validate_depth_map(depth_result.raw_depth, expected_hw=(h, w))

        if params.focus_point is not None:
            px, py = params.focus_point
            resolved_focus_depth = sample_focus_depth(active_depth, px, py)
            effective_params = replace(params, focus_depth=resolved_focus_depth)
        else:
            effective_params = params

        locked_subject_label: str | None = None
        locked_subject_alpha: FloatMap | None = None
        depth_for_render = active_depth
        coc_map: FloatMap | None = None

        if effective_params.subject_lock and effective_params.focus_point is not None:
            px, py = effective_params.focus_point
            resolve_fn = getattr(self.subject_segmenter, "resolve_subject_mask", None)
            if callable(resolve_fn):
                resolved = resolve_fn(
                    img,
                    px,
                    py,
                    depth_map=active_depth,
                    seg_result=segmentation_result,
                    cache_key=cache_key,
                    guided_radius=effective_params.guided_radius,
                    guided_eps=min(effective_params.guided_eps, 1e-4),
                )
                if resolved is not None:
                    locked_subject_alpha, locked_subject_label = resolved
            else:
                seg = (
                    segmentation_result
                    if segmentation_result is not None
                    else self.segment_subjects(img, cache_key=cache_key)
                )
                picked = select_subject_at_point(seg, px, py, depth_map=active_depth)
                if picked is not None:
                    raw_mask, locked_subject_label = picked
                    locked_subject_alpha = refine_subject_matte(
                        img,
                        raw_mask,
                        depth_map=active_depth,
                        radius=effective_params.guided_radius,
                        eps=min(effective_params.guided_eps, 1e-4),
                    )

            if locked_subject_alpha is not None and locked_subject_label is not None:
                depth_for_render, coc_map, d_subject = apply_subject_focus_lock(
                    active_depth,
                    locked_subject_alpha,
                    effective_params,
                    self.coc_engine,
                )
                effective_params = replace(effective_params, focus_depth=d_subject)

        if coc_map is None:
            coc_map = self.coc_engine.compute_coc(depth_for_render, effective_params)

        renderer = get_renderer(effective_params.method)
        result = renderer.render(img, depth_for_render, coc_map, effective_params)

        metadata = dict(result.metadata)
        metadata.setdefault("depth_model", depth_result.model_name)
        metadata.setdefault("depth_inference_ms", float(depth_result.inference_ms))
        metadata.setdefault("depth_from_cache", bool(depth_result.from_cache))
        metadata.setdefault("use_guided_refinement", bool(effective_params.use_guided_refinement))
        metadata.setdefault("resolved_focus_depth", float(effective_params.focus_depth))
        metadata["subject_locked"] = locked_subject_label is not None
        metadata["locked_subject_label"] = locked_subject_label
        if locked_subject_alpha is not None:
            metadata["subject_mask"] = locked_subject_alpha
        return replace(result, metadata=metadata)

    def compare_methods(
        self,
        image_rgb: FloatImage,
        params: FocusParams,
        methods: Sequence[RendererMethod],
        *,
        depth_result: DepthResult | None = None,
        segmentation_result: SubjectSegmentationResult | None = None,
    ) -> dict[str, RefocusResult]:
        """Estimate depth once and render the same scene across all requested methods."""
        img = validate_rgb_image(image_rgb)

        # Validate requested methods up front before running potentially expensive depth inference
        method_list = list(methods)
        for method in method_list:
            get_renderer(method)

        if depth_result is None:
            shared_depth = self.estimate_depth(
                img,
                refine=params.use_guided_refinement,
                guided_radius=params.guided_radius,
                guided_eps=params.guided_eps,
            )
        elif params.use_guided_refinement and depth_result.refined_depth is None:
            refined = self.depth_refiner.refine(
                img,
                depth_result.raw_depth,
                radius=params.guided_radius,
                eps=params.guided_eps,
            )
            shared_depth = replace(depth_result, refined_depth=refined)
        else:
            shared_depth = depth_result

        shared_seg = segmentation_result
        if shared_seg is None and params.subject_lock and params.focus_point is not None:
            shared_seg = self.segment_subjects(img)

        results: dict[str, RefocusResult] = {}
        for method in method_list:
            method_params = replace(params, method=method)
            results[str(method)] = self.refocus(
                img,
                method_params,
                depth_result=shared_depth,
                segmentation_result=shared_seg,
            )
        return results


__all__ = ["RefocusPipeline"]
