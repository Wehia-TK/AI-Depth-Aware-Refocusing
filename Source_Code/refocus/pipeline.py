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
from refocus.optics import GuidedDepthRefiner, ThinLensCoCEngine, sample_focus_depth
from refocus.renderers.registry import get_renderer, list_renderers
from refocus.types import (
    DepthResult,
    FloatImage,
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

    def available_methods(self) -> list[str]:
        """Return the canonical ordered list of available refocusing methods."""
        return list_renderers()

    def estimate_depth(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
        refine: bool = True,
        guided_radius: int = 8,
        guided_eps: float = 1e-3,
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
        cache_key: str | None = None,
    ) -> RefocusResult:
        """Refocus an RGB image according to ``params``.

        - Reuses ``depth_result`` when provided; otherwise runs :meth:`estimate_depth`.
        - Strictly selects raw vs. refined depth based on ``params.use_guided_refinement``
          so guided-filter ablations work reliably even when sharing a ``DepthResult``.
        - Resolves ``params.focus_point`` via :func:`sample_focus_depth` when specified.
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

        coc_map = self.coc_engine.compute_coc(active_depth, effective_params)
        renderer = get_renderer(effective_params.method)
        result = renderer.render(img, active_depth, coc_map, effective_params)

        metadata = dict(result.metadata)
        metadata.setdefault("depth_model", depth_result.model_name)
        metadata.setdefault("depth_inference_ms", float(depth_result.inference_ms))
        metadata.setdefault("depth_from_cache", bool(depth_result.from_cache))
        metadata.setdefault("use_guided_refinement", bool(effective_params.use_guided_refinement))
        metadata.setdefault("resolved_focus_depth", float(effective_params.focus_depth))
        return replace(result, metadata=metadata)

    def compare_methods(
        self,
        image_rgb: FloatImage,
        params: FocusParams,
        methods: Sequence[RendererMethod],
        *,
        depth_result: DepthResult | None = None,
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

        results: dict[str, RefocusResult] = {}
        for method in method_list:
            method_params = replace(params, method=method)
            results[str(method)] = self.refocus(
                img,
                method_params,
                depth_result=shared_depth,
            )
        return results


__all__ = ["RefocusPipeline"]
