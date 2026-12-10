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
from refocus.optics.subject import (
    HybridSubjectSegmenter,
    MaskRCNNSubjectSegmenter,
    MockSubjectSegmenter,
    SlimSAMRefiner,
    SubjectInstance,
    SubjectSegmentationResult,
    SubjectSegmenter,
    apply_subject_focus_lock,
    refine_subject_matte,
    select_subject_at_point,
    snap_click_to_subject,
)

__all__ = [
    "GuidedDepthRefiner",
    "ThinLensCoCEngine",
    "sample_focus_depth",
    "f_stop_to_aperture",
    "detect_depth_discontinuities",
    "HybridSubjectSegmenter",
    "MaskRCNNSubjectSegmenter",
    "MockSubjectSegmenter",
    "SlimSAMRefiner",
    "SubjectInstance",
    "SubjectSegmentationResult",
    "SubjectSegmenter",
    "select_subject_at_point",
    "snap_click_to_subject",
    "refine_subject_matte",
    "apply_subject_focus_lock",
]
