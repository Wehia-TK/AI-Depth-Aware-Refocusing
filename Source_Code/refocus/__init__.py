"""AI-Assisted Depth-Aware Refocusing (Topic 07) package.

Note for multi-agent development:
Do NOT modify this file in Wave 1 feature branches. Import concrete modules
from their dedicated subpackages (`refocus.depth`, `refocus.optics`,
`refocus.renderers`, `refocus.pipeline`).
"""

from refocus.types import (
    BokehShape,
    DepthResult,
    FocusParams,
    MetricReport,
    RefocusResult,
    RendererMethod,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BokehShape",
    "DepthResult",
    "FocusParams",
    "MetricReport",
    "RefocusResult",
    "RendererMethod",
]
