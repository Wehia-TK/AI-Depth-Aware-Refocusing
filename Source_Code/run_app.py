"""CLI launcher for the Interactive Web Refocusing Studio (Topic 07 — TKT-08).

Usage:
    python Source_Code/run_app.py
    python Source_Code/run_app.py --host 127.0.0.1 --port 8000 --device cpu --model v2-small
    python Source_Code/run_app.py --mock-depth
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure Source_Code/ is importable when launched as `python Source_Code/run_app.py`
_SOURCE_DIR = Path(__file__).resolve().parent
if str(_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(_SOURCE_DIR))

import uvicorn  # noqa: E402

from app.server import create_app  # noqa: E402
from refocus.config import (  # noqa: E402
    DEFAULT_DEVICE,
    DEFAULT_HOST,
    DEFAULT_MAX_IMAGE_SIDE,
    DEFAULT_PORT,
    SUPPORTED_DEPTH_MODELS,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the studio web server."""
    parser = argparse.ArgumentParser(
        description="Launch the Interactive Neural Refocusing Studio web app.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Bind address (default: {DEFAULT_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Server port (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--model",
        default="v2-small",
        choices=sorted(SUPPORTED_DEPTH_MODELS.keys()),
        help="Depth Anything V2 checkpoint key (default: v2-small)",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help=f"Inference device, e.g. cpu or cuda (default: {DEFAULT_DEVICE})",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=DEFAULT_MAX_IMAGE_SIDE,
        help=f"Max image dimension in pixels (default: {DEFAULT_MAX_IMAGE_SIDE})",
    )
    parser.add_argument(
        "--mock-depth",
        action="store_true",
        help="Use deterministic offline MockDepthEstimator (no HuggingFace model download)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Build the RefocusPipeline and start the Uvicorn server."""
    args = parse_args(argv)

    from refocus.pipeline import RefocusPipeline

    if args.mock_depth:
        from refocus.depth import MockDepthEstimator

        estimator = MockDepthEstimator()
        pipeline = RefocusPipeline(depth_estimator=estimator, device=args.device)
        mode_desc = f"MockDepthEstimator ({args.device})"
    else:
        pipeline = RefocusPipeline(model_key=args.model, device=args.device)
        mode_desc = f"Depth Anything {args.model} ({args.device})"

    app = create_app(pipeline=pipeline, max_image_side=args.max_side)
    print(f"[ApertureLab] Starting studio at http://{args.host}:{args.port} | Depth: {mode_desc}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
