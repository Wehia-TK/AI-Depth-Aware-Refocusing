"""Edge-preserving depth refinement and thin-lens CoC optics module."""

from refocus.optics.coc import (
    ThinLensCoCEngine,
    f_stop_to_aperture,
    sample_focus_depth,
)
from refocus.optics.refinement import (
    GuidedDepthRefiner,
    detect_depth_discontinuities,
)

__all__ = [
    "GuidedDepthRefiner",
    "ThinLensCoCEngine",
    "sample_focus_depth",
    "f_stop_to_aperture",
    "detect_depth_discontinuities",
]
