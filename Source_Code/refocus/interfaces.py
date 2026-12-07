"""Protocol interfaces for Topic 07 modules (Wave-0 immutable contract).

Programming against these protocols enables parallel development across
depth estimation (TKT-01), optics/refinement (TKT-02), baseline renderers (TKT-03),
occlusion-aware bokeh rendering (TKT-04), pipeline integration (TKT-06),
evaluation (TKT-07), and interactive UI (TKT-08) with zero merge conflicts.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from refocus.types import (
    DepthResult,
    FloatImage,
    FloatMap,
    FocusParams,
    RefocusResult,
    RendererMethod,
)


@runtime_checkable
class DepthEstimator(Protocol):
    """Estimates normalized relative inverse depth (disparity in [0, 1], 1=near)."""

    model_name: str
    device: str

    def estimate(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
    ) -> DepthResult: ...


@runtime_checkable
class DepthRefiner(Protocol):
    """Aligns estimated depth edges tightly to RGB object boundaries."""

    def refine(
        self,
        image_rgb: FloatImage,
        depth_map: FloatMap,
        *,
        radius: int = 8,
        eps: float = 1e-3,
    ) -> FloatMap: ...


@runtime_checkable
class CoCEngine(Protocol):
    """Computes signed Circle of Confusion radius map (px) from normalized disparity."""

    def compute_coc(
        self,
        depth_map: FloatMap,
        params: FocusParams,
    ) -> FloatMap: ...


@runtime_checkable
class RefocusRenderer(Protocol):
    """Renders a refocused RGB image given input RGB, depth map, CoC map, and parameters."""

    name: str

    def render(
        self,
        image_rgb: FloatImage,
        depth_map: FloatMap,
        coc_map: FloatMap,
        params: FocusParams,
    ) -> RefocusResult: ...


@runtime_checkable
class RefocusPipelineProtocol(Protocol):
    """High-level facade consumed by CLI (TKT-06), Evaluation (TKT-07), and UI (TKT-08)."""

    def estimate_depth(
        self,
        image_rgb: FloatImage,
        *,
        cache_key: str | None = None,
        refine: bool = True,
        guided_radius: int = 8,
        guided_eps: float = 1e-3,
    ) -> DepthResult: ...

    def refocus(
        self,
        image_rgb: FloatImage,
        params: FocusParams,
        *,
        depth_result: DepthResult | None = None,
        cache_key: str | None = None,
    ) -> RefocusResult: ...

    def compare_methods(
        self,
        image_rgb: FloatImage,
        params: FocusParams,
        methods: Sequence[RendererMethod],
        *,
        depth_result: DepthResult | None = None,
    ) -> dict[str, RefocusResult]: ...

    def available_methods(self) -> list[str]: ...
