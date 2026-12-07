"""Renderer registry for Topic 07 refocusing methods (TKT-06).

Provides canonical lookup and discovery for all registered refocusing renderers:
- ``"uniform"``: :class:`UniformBlurRenderer`
- ``"naive_depth"``: :class:`NaiveDepthBlurRenderer`
- ``"occlusion_layered"``: :class:`OcclusionLayeredBokehRenderer`
- ``"gather_bokeh"``: :class:`GatherBokehRenderer`
"""

from __future__ import annotations

from collections.abc import Callable

from refocus.config import RENDERER_METHODS
from refocus.interfaces import RefocusRenderer
from refocus.renderers.baselines import NaiveDepthBlurRenderer, UniformBlurRenderer
from refocus.renderers.occlusion_bokeh import (
    GatherBokehRenderer,
    OcclusionLayeredBokehRenderer,
)
from refocus.types import RendererMethod

_RENDERER_FACTORIES: dict[str, Callable[[], RefocusRenderer]] = {
    "uniform": UniformBlurRenderer,
    "naive_depth": NaiveDepthBlurRenderer,
    "occlusion_layered": OcclusionLayeredBokehRenderer,
    "gather_bokeh": GatherBokehRenderer,
}


def list_renderers() -> list[str]:
    """Return the canonical ordered list of registered renderer method names."""
    return [name for name in RENDERER_METHODS if name in _RENDERER_FACTORIES]


def get_renderer(method: RendererMethod | str) -> RefocusRenderer:
    """Instantiate and return the concrete renderer for ``method``.

    Args:
        method: Canonical renderer identifier (``"uniform"``, ``"naive_depth"``,
            ``"occlusion_layered"``, or ``"gather_bokeh"``).

    Returns:
        A fresh concrete :class:`RefocusRenderer` instance.

    Raises:
        ValueError: If ``method`` is not a registered renderer name.
    """
    factory = _RENDERER_FACTORIES.get(str(method))
    if factory is None:
        supported = ", ".join(list_renderers())
        raise ValueError(
            f"Unknown renderer method '{method}'. Supported methods: {supported}"
        )
    return factory()


__all__ = ["get_renderer", "list_renderers"]
