"""Shared data structures and conventions for Topic 07 (Wave-0 immutable contract).

Conventions shared across ALL modules:
- `image_rgb`: np.ndarray of shape (H, W, 3), dtype float32, values in [0.0, 1.0], RGB order.
- `depth_map`: np.ndarray of shape (H, W), dtype float32, normalized relative inverse depth
  (disparity) in [0.0, 1.0], where 1.0 = closest (foreground) and 0.0 = farthest (background).
- `coc_map`: np.ndarray of shape (H, W), dtype float32, SIGNED Circle of Confusion radius in
  pixels in [-max_blur_radius, +max_blur_radius]:
    * coc > 0: foreground out-of-focus (closer than focal plane)
    * coc == 0: in-focus region (within focal_range dead-zone)
    * coc < 0: background out-of-focus (farther than focal plane)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

FloatImage = NDArray[np.float32]  # (H, W, 3), float32, [0, 1], RGB
FloatMap = NDArray[np.float32]  # (H, W), float32

BokehShape = Literal["gaussian", "disk", "hexagon"]
RendererMethod = Literal[
    "uniform",
    "naive_depth",
    "occlusion_layered",
    "gather_bokeh",
]


@dataclass(frozen=True)
class FocusParams:
    """User-controllable optical and rendering parameters for post-capture refocusing."""

    focus_depth: float = 0.5
    focus_point: tuple[int, int] | None = None
    aperture: float = 1.0
    max_blur_radius: float = 24.0
    focal_range: float = 0.05
    bokeh_shape: BokehShape = "disk"
    num_layers: int = 12
    highlight_boost: float = 0.0
    use_guided_refinement: bool = True
    guided_radius: int = 8
    guided_eps: float = 2e-4
    subject_lock: bool = False
    method: RendererMethod = "occlusion_layered"

    def __post_init__(self) -> None:
        if not 0.0 <= self.focus_depth <= 1.0:
            raise ValueError(f"focus_depth must be in [0, 1], got {self.focus_depth}")
        if self.aperture < 0.0:
            raise ValueError(f"aperture must be >= 0, got {self.aperture}")
        if self.max_blur_radius < 0.0:
            raise ValueError(f"max_blur_radius must be >= 0, got {self.max_blur_radius}")
        if not 0.0 <= self.focal_range <= 1.0:
            raise ValueError(f"focal_range must be in [0, 1], got {self.focal_range}")
        if self.num_layers < 2:
            raise ValueError(f"num_layers must be >= 2, got {self.num_layers}")
        if self.highlight_boost < 0.0:
            raise ValueError(f"highlight_boost must be >= 0, got {self.highlight_boost}")
        if self.guided_radius < 1:
            raise ValueError(f"guided_radius must be >= 1, got {self.guided_radius}")
        if self.guided_eps <= 0.0:
            raise ValueError(f"guided_eps must be > 0, got {self.guided_eps}")


@dataclass(frozen=True)
class DepthResult:
    """Output container for monocular depth estimation and optional edge refinement."""

    raw_depth: FloatMap
    model_name: str
    device: str
    inference_ms: float
    refined_depth: FloatMap | None = None
    from_cache: bool = False

    @property
    def active_depth(self) -> FloatMap:
        """Return edge-refined depth if present, otherwise raw estimated depth."""
        return self.refined_depth if self.refined_depth is not None else self.raw_depth


@dataclass(frozen=True)
class RefocusResult:
    """Output container produced by every refocusing renderer."""

    image_rgb: FloatImage
    coc_map: FloatMap
    depth_used: FloatMap
    method: str
    render_ms: float
    params: FocusParams
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricReport:
    """Structured quantitative evaluation metrics for one (scene, method, setting) run."""

    scene_id: str
    method: str
    focus_setting: str
    use_guided_refinement: bool
    boundary_bleeding_index: float
    halo_gradient_error: float
    in_focus_sharpness_ratio: float
    in_focus_psnr_db: float
    in_focus_ssim: float
    blur_depth_correlation: float
    full_ref_psnr_db: float | None = None
    full_ref_ssim: float | None = None
    render_ms: float = 0.0
    depth_ms: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)
