"""Global paths, defaults, and model identifiers (Wave-0 immutable contract)."""

from __future__ import annotations

from pathlib import Path

SOURCE_DIR: Path = Path(__file__).resolve().parent.parent
REPO_ROOT: Path = SOURCE_DIR.parent
ASSETS_DIR: Path = REPO_ROOT / "Assets"
RESULTS_DIR: Path = REPO_ROOT / "Results"
PAPER_DIR: Path = REPO_ROOT / "Paper"
CACHE_DIR: Path = REPO_ROOT / ".cache" / "depth_maps"

# Pretrained monocular depth estimation checkpoints (HuggingFace Transformers)
DEFAULT_DEPTH_MODEL: str = "depth-anything/Depth-Anything-V2-Small-hf"
SUPPORTED_DEPTH_MODELS: dict[str, str] = {
    "v2-small": "depth-anything/Depth-Anything-V2-Small-hf",
    "v2-base": "depth-anything/Depth-Anything-V2-Base-hf",
    "v2-large": "depth-anything/Depth-Anything-V2-Large-hf",
}

# Interactive studio & hardware defaults (CPU-only safe default)
DEFAULT_DEVICE: str = "cpu"
DEFAULT_MAX_IMAGE_SIDE: int = 960
DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 8000

# Canonical renderer identifiers
RENDERER_METHODS: tuple[str, ...] = (
    "uniform",
    "naive_depth",
    "occlusion_layered",
    "gather_bokeh",
)
