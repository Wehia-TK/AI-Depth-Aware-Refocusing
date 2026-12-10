"""Automated Demonstration Video Recorder for Topic 07 (TKT-10 / v2.0).

Generates a polished 1280x720, 30 fps, ~112-second demonstration video (`Demo.mp4`)
showcasing the AI-Assisted Depth-Aware Image Refocusing pipeline:
  1. 0:00-0:12  Title Card & 3-Step Optical + AI Subject-Lock Pipeline Overview
  2. 0:12-0:36  Interactive Click-to-Focus Rack Focus (Motorcycle & Coffee scenes)
  3. 0:36-0:56  Aperture Sweep (f/11 -> f/1.4) & Bokeh Shape Showcase (Disk / Hex / Gaussian)
  4. 0:56-1:36  Boundary Artifact Split-Screen Wipe + 3x Loupe, Guided Filter ON/OFF & AI Subject Lock
  5. 1:36-1:52  ApertureLab Web Studio Summary, CLI Reproducibility & Closing

Uses OpenCV (`cv2.VideoWriter`) for frame encoding, Pillow for crisp anti-aliased
studio typography, and optional `ffmpeg` H.264 (`yuv420p`) transcoding for universal
media player compatibility and compact file size (< 25 MB).

Usage:
    python Source_Code/tools/record_demo.py
    python Source_Code/tools/record_demo.py --output Demo.mp4 --fps 30
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Ensure `Source_Code` is importable regardless of working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_CODE_DIR = REPO_ROOT / "Source_Code"
if str(SOURCE_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_CODE_DIR))

from refocus.io_utils import coc_to_colormap, depth_to_colormap, load_image_rgb
from refocus.pipeline import RefocusPipeline
from refocus.types import DepthResult, FocusParams

# ---------------------------------------------------------------------------
# Studio Visual Theme (matches ApertureLab Web Studio)
# ---------------------------------------------------------------------------
WIDTH = 1280
HEIGHT = 720
DEFAULT_FPS = 30

# RGB color tuples
C_BG_APP = (11, 13, 17)
C_BG_SURFACE = (18, 22, 30)
C_BG_PANEL = (23, 28, 38)
C_BG_ELEVATED = (30, 37, 51)
C_BORDER = (46, 56, 74)
C_BORDER_BRIGHT = (72, 88, 114)
C_TEXT_PRIMARY = (238, 242, 248)
C_TEXT_SECONDARY = (152, 164, 184)
C_TEXT_MUTED = (100, 112, 132)
C_ACCENT = (56, 189, 248)       # Cyan / sky blue
C_ACCENT_DIM = (22, 78, 110)
C_AMBER = (245, 158, 11)        # Warm highlight
C_EMERALD = (34, 197, 94)       # Good / proposed
C_ROSE = (244, 63, 94)          # Artifact / warning
C_WHITE = (255, 255, 255)


# ---------------------------------------------------------------------------
# Font & Drawing Helpers (Pillow RGB -> NumPy uint8 RGB)
# ---------------------------------------------------------------------------
class FontBook:
    """Cached TrueType font loader with graceful cross-platform fallback."""

    _SANS_REGULAR = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    _SANS_BOLD = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\seguisb.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    _MONO = [
        r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    _MONO_BOLD = [
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]

    def __init__(self) -> None:
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
        self._paths = {
            "sans": self._first_existing(self._SANS_REGULAR),
            "bold": self._first_existing(self._SANS_BOLD),
            "mono": self._first_existing(self._MONO),
            "mono_bold": self._first_existing(self._MONO_BOLD),
        }

    @staticmethod
    def _first_existing(candidates: Sequence[str]) -> str | None:
        for c in candidates:
            if Path(c).is_file():
                return c
        return None

    def get(self, style: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        key = (style, size)
        if key not in self._cache:
            path = self._paths.get(style)
            if path is not None:
                self._cache[key] = ImageFont.truetype(path, size=size)
            else:
                self._cache[key] = ImageFont.load_default()
        return self._cache[key]


FONTS = FontBook()


def to_u8(img_f32: np.ndarray) -> np.ndarray:
    """Convert float32 RGB image in [0, 1] to contiguous uint8 RGB."""
    return np.ascontiguousarray(np.round(np.clip(img_f32, 0.0, 1.0) * 255.0).astype(np.uint8))


def ease_in_out(t: float) -> float:
    """Smooth cubic ease-in-out on [0, 1]."""
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend_frames(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Fast linear blend between two uint8 RGB frames."""
    alpha = max(0.0, min(1.0, float(alpha)))
    if alpha <= 0.001:
        return a
    if alpha >= 0.999:
        return b
    return cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0.0)


def fit_cover_or_contain(
    img_u8: np.ndarray,
    box_w: int,
    box_h: int,
    *,
    contain: bool = True,
    bg_color: tuple[int, int, int] = C_BG_APP,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Resize RGB uint8 image into (box_w, box_h) preserving aspect ratio.

    Returns (canvas_u8, (ox, oy, rw, rh)) where (ox, oy, rw, rh) is the image rect.
    """
    ih, iw = img_u8.shape[:2]
    scale = min(box_w / iw, box_h / ih) if contain else max(box_w / iw, box_h / ih)
    rw = max(1, int(round(iw * scale)))
    rh = max(1, int(round(ih * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img_u8, (rw, rh), interpolation=interp)

    canvas = np.full((box_h, box_w, 3), bg_color, dtype=np.uint8)
    ox = (box_w - rw) // 2
    oy = (box_h - rh) // 2
    if contain:
        canvas[oy : oy + rh, ox : ox + rw] = resized
        return canvas, (ox, oy, rw, rh)

    sx = max(0, (rw - box_w) // 2)
    sy = max(0, (rh - box_h) // 2)
    canvas[:, :] = resized[sy : sy + box_h, sx : sx + box_w]
    return canvas, (0, 0, box_w, box_h)


def sample_interpolated_keyframe(keyframes: list[np.ndarray], u: float) -> np.ndarray:
    """Smoothly interpolate along a list of pre-rendered uint8 keyframes for u in [0, 1]."""
    u = max(0.0, min(1.0, float(u)))
    n = len(keyframes)
    if n == 1:
        return keyframes[0]
    pos = u * (n - 1)
    idx0 = int(math.floor(pos))
    idx1 = min(n - 1, idx0 + 1)
    frac = pos - idx0
    return blend_frames(keyframes[idx0], keyframes[idx1], frac)


def new_studio_canvas() -> Image.Image:
    """Create a fresh 1280x720 dark-studio PIL RGB canvas."""
    return Image.new("RGB", (WIDTH, HEIGHT), C_BG_APP)


def draw_rounded_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int] = C_BG_PANEL,
    outline: tuple[int, int, int] | None = C_BORDER,
    radius: int = 12,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    *,
    fill: tuple[int, int, int] = C_BG_ELEVATED,
    outline: tuple[int, int, int] = C_BORDER_BRIGHT,
    text_color: tuple[int, int, int] = C_TEXT_PRIMARY,
    font_style: str = "bold",
    font_size: int = 14,
    pad_x: int = 12,
    pad_y: int = 5,
) -> int:
    """Draw a rounded badge pill and return its right x coordinate."""
    font = FONTS.get(font_style, font_size)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    w = tw + 2 * pad_x
    h = th + 2 * pad_y
    draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=fill, outline=outline, width=1)
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, font=font, fill=text_color)
    return x + w


def draw_studio_chrome(
    draw: ImageDraw.ImageDraw,
    *,
    section_tag: str,
    section_title: str,
    progress: float,
    telemetry_items: list[tuple[str, str, tuple[int, int, int]]],
) -> None:
    """Draw persistent top header bar and bottom telemetry bar matching ApertureLab."""
    # Top bar (0..52)
    draw.rectangle((0, 0, WIDTH, 52), fill=C_BG_SURFACE)
    draw.line((0, 52, WIDTH, 52), fill=C_BORDER, width=1)

    # Aperture brand mark
    cx, cy = 28, 26
    draw.ellipse((cx - 11, cy - 11, cx + 11, cy + 11), outline=C_ACCENT, width=2)
    draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=C_ACCENT)
    draw.text((48, 10), "ApertureLab", font=FONTS.get("bold", 17), fill=C_TEXT_PRIMARY)
    draw.text((48, 30), "Topic 07 · AI Depth-Aware Refocusing", font=FONTS.get("sans", 12), fill=C_TEXT_MUTED)

    # Center section badge + title
    bx = draw_pill(
        draw,
        360,
        13,
        section_tag,
        fill=C_ACCENT_DIM,
        outline=C_ACCENT,
        text_color=C_ACCENT,
        font_style="bold",
        font_size=13,
        pad_x=11,
        pad_y=5,
    )
    draw.text((bx + 12, 15), section_title, font=FONTS.get("bold", 18), fill=C_TEXT_PRIMARY)

    # Top-right progress indicator
    bar_x0, bar_x1, bar_y = 1090, 1252, 23
    draw.rounded_rectangle((bar_x0, bar_y, bar_x1, bar_y + 7), radius=3, fill=C_BG_ELEVATED)
    fill_x = int(bar_x0 + (bar_x1 - bar_x0) * max(0.0, min(1.0, progress)))
    if fill_x > bar_x0 + 2:
        draw.rounded_rectangle((bar_x0, bar_y, fill_x, bar_y + 7), radius=3, fill=C_ACCENT)

    # Bottom telemetry strip (682..720)
    draw.rectangle((0, 682, WIDTH, HEIGHT), fill=C_BG_SURFACE)
    draw.line((0, 682, WIDTH, 682), fill=C_BORDER, width=1)

    tx = 20
    for label, value, color in telemetry_items:
        draw.text((tx, 694), label, font=FONTS.get("mono_bold", 12), fill=C_TEXT_MUTED)
        lb = draw.textbbox((0, 0), label, font=FONTS.get("mono_bold", 12))
        tx += (lb[2] - lb[0]) + 7
        draw.text((tx, 693), value, font=FONTS.get("mono_bold", 13), fill=color)
        vb = draw.textbbox((0, 0), value, font=FONTS.get("mono_bold", 13))
        tx += (vb[2] - vb[0]) + 22


def draw_reticle(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    *,
    pulse: float = 0.0,
    color: tuple[int, int, int] = C_ACCENT,
    label: str | None = None,
) -> None:
    """Draw an optical click-to-focus crosshair reticle with optional click pulse ring."""
    r = 18
    # Outer expanding click ring
    if pulse > 0.01:
        pr = int(r + 30 * pulse)
        draw.ellipse((cx - pr, cy - pr, cx + pr, cy + pr), outline=C_AMBER, width=2)
    # Dark halo for contrast on bright pixels
    draw.ellipse((cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1), outline=C_BG_APP, width=4)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=2)
    # Crosshair ticks
    tick = 8
    gap = 6
    for x0, y0, x1, y1 in [
        (cx - r - tick, cy, cx - gap, cy),
        (cx + gap, cy, cx + r + tick, cy),
        (cx, cy - r - tick, cx, cy - gap),
        (cx, cy + gap, cx, cy + r + tick),
    ]:
        draw.line((x0, y0, x1, y1), fill=C_BG_APP, width=4)
        draw.line((x0, y0, x1, y1), fill=color, width=2)
    draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=C_AMBER)

    if label:
        font = FONTS.get("mono_bold", 13)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        lx = min(WIDTH - tw - 30, cx + 26)
        ly = max(62, cy - th // 2 - 6)
        draw.rounded_rectangle(
            (lx - 8, ly - 4, lx + tw + 8, ly + th + 6),
            radius=6,
            fill=(14, 18, 26),
            outline=color,
            width=1,
        )
        draw.text((lx, ly), label, font=font, fill=C_TEXT_PRIMARY)


def draw_aperture_iris(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    outer_r: int,
    opening_ratio: float,
    fstop_label: str,
) -> None:
    """Draw a stylized 6-blade camera iris opening proportionally to aperture."""
    draw.ellipse((cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r), fill=C_BG_ELEVATED, outline=C_BORDER_BRIGHT, width=2)
    inner_r = max(6, int(outer_r * (0.18 + 0.64 * opening_ratio)))
    # 6-sided aperture opening
    pts = []
    for k in range(6):
        ang = math.radians(k * 60 - 30)
        pts.append((cx + inner_r * math.cos(ang), cy + inner_r * math.sin(ang)))
    draw.polygon(pts, fill=C_BG_APP, outline=C_ACCENT)
    # Subtle blade lines from vertices to outer ring
    for k in range(6):
        ang_out = math.radians(k * 60 + 18)
        ox = cx + outer_r * 0.96 * math.cos(ang_out)
        oy = cy + outer_r * 0.96 * math.sin(ang_out)
        draw.line((pts[k][0], pts[k][1], ox, oy), fill=C_BORDER_BRIGHT, width=2)
    font = FONTS.get("mono_bold", 16)
    tb = draw.textbbox((0, 0), fstop_label, font=font)
    draw.text((cx - (tb[2] - tb[0]) // 2, cy + outer_r + 10), fstop_label, font=font, fill=C_ACCENT)


def extract_zoom_crop(
    img_u8: np.ndarray,
    center_xy: tuple[int, int],
    crop_w: int,
    crop_h: int,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Extract a clamped crop around center_xy and upscale cleanly for a 3x boundary loupe."""
    ih, iw = img_u8.shape[:2]
    cx, cy = center_xy
    x0 = max(0, min(iw - crop_w, cx - crop_w // 2))
    y0 = max(0, min(ih - crop_h, cy - crop_h // 2))
    patch = img_u8[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------------------
# Video Writer Wrapper (OpenCV + optional ffmpeg H.264 transcode)
# ---------------------------------------------------------------------------
class DemoVideoWriter:
    """Streams RGB uint8 frames to OpenCV VideoWriter, with optional H.264 finalization."""

    def __init__(self, output_path: Path, fps: int = DEFAULT_FPS, use_ffmpeg: bool = True) -> None:
        self.output_path = output_path
        self.fps = fps
        self.use_ffmpeg = use_ffmpeg and (shutil.which("ffmpeg") is not None)
        self.frame_count = 0
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None

        if self.use_ffmpeg:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="tkt10_demo_")
            self._raw_path = Path(self._tmp_dir.name) / "raw_mp4v.mp4"
        else:
            self._raw_path = output_path

        self._raw_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = self._open_cv_writer(self._raw_path, fps)

    @staticmethod
    def _open_cv_writer(path: Path, fps: int) -> cv2.VideoWriter:
        for codec in ("mp4v", "avc1"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(str(path), fourcc, float(fps), (WIDTH, HEIGHT))
            if writer.isOpened():
                return writer
            writer.release()
        raise RuntimeError(f"Failed to open cv2.VideoWriter for {path}")

    def write_rgb(self, frame_rgb: np.ndarray) -> None:
        if frame_rgb.shape != (HEIGHT, WIDTH, 3) or frame_rgb.dtype != np.uint8:
            raise ValueError(f"Expected ({HEIGHT}, {WIDTH}, 3) uint8 RGB frame, got {frame_rgb.shape} {frame_rgb.dtype}")
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        self._writer.write(bgr)
        self.frame_count += 1

    def write_transition(self, frame_a: np.ndarray, frame_b: np.ndarray, n_frames: int) -> None:
        for i in range(n_frames):
            alpha = ease_in_out((i + 1) / (n_frames + 1))
            self.write_rgb(blend_frames(frame_a, frame_b, alpha))

    def close(self) -> None:
        self._writer.release()
        if self.use_ffmpeg:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(self._raw_path),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
            subprocess.run(cmd, check=True)
            if self._tmp_dir is not None:
                self._tmp_dir.cleanup()


# ---------------------------------------------------------------------------
# Scene Generators
# ---------------------------------------------------------------------------
def build_title_frame(t_norm: float) -> np.ndarray:
    """Act 1 (0:00-0:12): Dark-studio title card & animated 3-step pipeline visual."""
    canvas = new_studio_canvas()
    draw = ImageDraw.Draw(canvas)

    # Subtle grid lines for studio look
    for gx in range(0, WIDTH, 64):
        draw.line((gx, 0, gx, HEIGHT), fill=(15, 19, 26), width=1)
    for gy in range(0, HEIGHT, 64):
        draw.line((0, gy, WIDTH, gy), fill=(15, 19, 26), width=1)

    # Top course pill
    draw_pill(
        draw,
        88,
        64,
        "TOPIC 07  ·  MULTIMEDIA PROCESSING",
        fill=C_ACCENT_DIM,
        outline=C_ACCENT,
        text_color=C_ACCENT,
        font_style="mono_bold",
        font_size=14,
        pad_x=14,
        pad_y=6,
    )

    # Title & subtitle
    draw.text((88, 122), "AI-Assisted Depth-Aware", font=FONTS.get("bold", 54), fill=C_TEXT_PRIMARY)
    draw.text((88, 186), "Image Refocusing", font=FONTS.get("bold", 54), fill=C_ACCENT)
    draw.text(
        (88, 262),
        "Post-capture click-to-focus, programmable thin-lens aperture, and occlusion-aware bokeh from a single RGB photo.",
        font=FONTS.get("sans", 20),
        fill=C_TEXT_SECONDARY,
    )

    # Decorative aperture mark on top-right
    draw_aperture_iris(draw, 1110, 168, 66, 0.25 + 0.55 * ease_in_out(min(1.0, t_norm * 1.4)), "f/1.4")

    # 3-step pipeline cards lighting up sequentially
    steps = [
        (
            "01",
            "Monocular Depth",
            "Depth Anything V2 Base",
            "Estimates high-detail disparity d(x) in [0, 1]\nonce per photo (CPU-cached for fast refocus).",
            C_ACCENT,
            0.14,
        ),
        (
            "02",
            "Guided Filter & Lock",
            "RGB Optics + Mask R-CNN/SlimSAM",
            "He et al. guided filter snaps depth edges;\nHybrid AI lock keeps angled subjects sharp.",
            C_AMBER,
            0.34,
        ),
        (
            "03",
            "Occlusion-Aware Bokeh",
            "Layered Alpha Compositing",
            "Back-to-front depth layers with Disk, Hex,\nor Gaussian PSF remove boundary halos.",
            C_EMERALD,
            0.54,
        ),
    ]

    card_w, card_h = 344, 240
    gap = 36
    start_x = 88
    card_y = 354

    for idx, (num, title, subtitle, desc, accent, reveal_t) in enumerate(steps):
        cx0 = start_x + idx * (card_w + gap)
        active = t_norm >= reveal_t
        border_col = accent if active else C_BORDER
        fill_col = C_BG_PANEL if active else C_BG_SURFACE
        draw_rounded_box(draw, (cx0, card_y, cx0 + card_w, card_y + card_h), fill=fill_col, outline=border_col, radius=14, width=2 if active else 1)

        # Step badge
        draw_pill(
            draw,
            cx0 + 20,
            card_y + 20,
            f"STAGE {num}",
            fill=C_BG_ELEVATED,
            outline=border_col,
            text_color=accent if active else C_TEXT_MUTED,
            font_style="mono_bold",
            font_size=12,
            pad_x=10,
            pad_y=4,
        )
        draw.text((cx0 + 20, card_y + 62), title, font=FONTS.get("bold", 22), fill=C_TEXT_PRIMARY if active else C_TEXT_MUTED)
        draw.text((cx0 + 20, card_y + 94), subtitle, font=FONTS.get("mono_bold", 14), fill=accent if active else C_TEXT_MUTED)
        draw.multiline_text((cx0 + 20, card_y + 130), desc, font=FONTS.get("sans", 15), fill=C_TEXT_SECONDARY if active else C_TEXT_MUTED, spacing=6)

        # Arrow to next stage
        if idx < 2:
            ax0 = cx0 + card_w + 6
            ax1 = cx0 + card_w + gap - 6
            ay = card_y + card_h // 2
            arr_col = C_ACCENT if t_norm >= steps[idx + 1][5] else C_BORDER_BRIGHT
            draw.line((ax0, ay, ax1, ay), fill=arr_col, width=3)
            draw.polygon([(ax1, ay), (ax1 - 9, ay - 6), (ax1 - 9, ay + 6)], fill=arr_col)

    # Bottom footer strip
    draw.line((88, 636, WIDTH - 88, 636), fill=C_BORDER, width=1)
    draw.text(
        (88, 652),
        "ApertureLab Interactive Studio  ·  8-Scene Synthetic & Real Benchmark  ·  100% Reproducible Python Pipeline",
        font=FONTS.get("mono", 14),
        fill=C_TEXT_MUTED,
    )

    arr = np.asarray(canvas, dtype=np.uint8)
    # Gentle fade-in over first 10%
    if t_norm < 0.10:
        alpha = ease_out_cubic(t_norm / 0.10)
        black = np.full_like(arr, C_BG_APP)
        return blend_frames(black, arr, alpha)
    return arr


@dataclass
class RackFocusClipData:
    scene_label: str
    scene_subtitle: str
    depth_vis_u8: np.ndarray
    img_shape: tuple[int, int]  # (H, W)
    focus_depths: list[float]
    refocused_keyframes: list[np.ndarray]
    coc_keyframes: list[np.ndarray]
    waypoints: list[tuple[str, float, float, float]]  # (label, norm_x, norm_y, depth)
    avg_render_ms: float
    depth_ms: float


def prepare_rack_focus_clip(
    pipeline: RefocusPipeline,
    image_path: Path,
    scene_label: str,
    scene_subtitle: str,
    waypoints: list[tuple[str, float, float, float]],
    num_keyframes: int = 11,
) -> RackFocusClipData:
    """Pre-render keyframes along Near -> Far sweep so 30fps playback is silky smooth."""
    img = load_image_rgb(image_path, max_side=640)
    depth_res = pipeline.estimate_depth(img, cache_key=str(image_path), refine=True, guided_radius=5, guided_eps=2e-3)
    d_active = depth_res.active_depth
    depth_vis_u8 = to_u8(depth_to_colormap(d_active))

    d_start = waypoints[0][3]
    d_end = waypoints[-1][3]
    focus_depths = np.linspace(d_start, d_end, num_keyframes).tolist()

    refocused_kf: list[np.ndarray] = []
    coc_kf: list[np.ndarray] = []
    render_times: list[float] = []
    max_blur = 22.0

    for fd in focus_depths:
        params = FocusParams(
            focus_depth=float(fd),
            aperture=1.15,
            max_blur_radius=max_blur,
            focal_range=0.035,
            bokeh_shape="disk",
            num_layers=12,
            highlight_boost=0.35,
            use_guided_refinement=True,
            guided_radius=5,
            guided_eps=2e-3,
            method="occlusion_layered",
        )
        res = pipeline.refocus(img, params, depth_result=depth_res)
        refocused_kf.append(to_u8(res.image_rgb))
        coc_kf.append(to_u8(coc_to_colormap(res.coc_map, max_blur)))
        render_times.append(res.render_ms)

    return RackFocusClipData(
        scene_label=scene_label,
        scene_subtitle=scene_subtitle,
        depth_vis_u8=depth_vis_u8,
        img_shape=(img.shape[0], img.shape[1]),
        focus_depths=focus_depths,
        refocused_keyframes=refocused_kf,
        coc_keyframes=coc_kf,
        waypoints=waypoints,
        avg_render_ms=float(np.mean(render_times)),
        depth_ms=float(depth_res.inference_ms),
    )


def render_rack_focus_frame(clip: RackFocusClipData, t_norm: float, global_progress: float) -> np.ndarray:
    """Render one frame of Act 2 (Click-to-Focus Rack Focus Sweep with Depth + CoC insets)."""
    # Timeline inside a 12s clip:
    # 0.00-0.16: Click Near & hold
    # 0.16-0.44: Smooth rack focus Near -> Mid
    # 0.44-0.56: Click Mid & hold
    # 0.56-0.84: Smooth rack focus Mid -> Far
    # 0.84-1.00: Click Far & hold
    w0, w1, w2 = clip.waypoints
    pulse = 0.0
    if t_norm < 0.16:
        u = 0.0
        nx, ny = w0[1], w0[2]
        active_label = w0[0]
        pulse = max(0.0, 1.0 - (t_norm / 0.10)) if t_norm < 0.10 else 0.0
        pulse = 1.0 - pulse if t_norm < 0.10 else 0.0
    elif t_norm < 0.44:
        s = ease_in_out((t_norm - 0.16) / 0.28)
        u = 0.5 * s
        nx, ny = lerp(w0[1], w1[1], s), lerp(w0[2], w1[2], s)
        active_label = "Racking Near -> Mid"
    elif t_norm < 0.56:
        u = 0.5
        nx, ny = w1[1], w1[2]
        active_label = w1[0]
        local = (t_norm - 0.44) / 0.10
        pulse = local if local < 1.0 else 0.0
    elif t_norm < 0.84:
        s = ease_in_out((t_norm - 0.56) / 0.28)
        u = 0.5 + 0.5 * s
        nx, ny = lerp(w1[1], w2[1], s), lerp(w1[2], w2[2], s)
        active_label = "Racking Mid -> Far"
    else:
        u = 1.0
        nx, ny = w2[1], w2[2]
        active_label = w2[0]
        local = (t_norm - 0.84) / 0.10
        pulse = local if local < 1.0 else 0.0

    cur_depth = lerp(clip.focus_depths[0], clip.focus_depths[-1], u)
    main_img = sample_interpolated_keyframe(clip.refocused_keyframes, u)
    coc_img = sample_interpolated_keyframe(clip.coc_keyframes, u)

    canvas = new_studio_canvas()
    draw = ImageDraw.Draw(canvas)

    # Left main viewport panel (20, 68, 840, 666)
    vp_x, vp_y, vp_w, vp_h = 20, 68, 820, 598
    draw_rounded_box(draw, (vp_x, vp_y, vp_x + vp_w, vp_y + vp_h), fill=C_BG_PANEL, outline=C_BORDER, radius=12)

    # Header inside viewport
    draw.text((vp_x + 16, vp_y + 12), clip.scene_label, font=FONTS.get("bold", 17), fill=C_TEXT_PRIMARY)
    draw.text((vp_x + 16, vp_y + 34), clip.scene_subtitle, font=FONTS.get("sans", 13), fill=C_TEXT_SECONDARY)
    draw_pill(
        draw,
        vp_x + vp_w - 230,
        vp_y + 14,
        f"FOCUS: {active_label.upper()}",
        fill=C_BG_ELEVATED,
        outline=C_ACCENT,
        text_color=C_ACCENT,
        font_style="mono_bold",
        font_size=12,
        pad_x=10,
        pad_y=5,
    )

    # Place refocused image inside viewport
    img_box_x, img_box_y, img_box_w, img_box_h = vp_x + 14, vp_y + 60, vp_w - 28, vp_h - 74
    fitted_main, (ox, oy, rw, rh) = fit_cover_or_contain(main_img, img_box_w, img_box_h, contain=True, bg_color=(9, 11, 15))
    canvas.paste(Image.fromarray(fitted_main), (img_box_x, img_box_y))
    draw.rectangle((img_box_x, img_box_y, img_box_x + img_box_w, img_box_y + img_box_h), outline=C_BORDER, width=1)

    # Animated reticle on main viewport
    rx = img_box_x + ox + int(nx * rw)
    ry = img_box_y + oy + int(ny * rh)
    draw_reticle(draw, rx, ry, pulse=pulse, color=C_ACCENT, label=f"d_f = {cur_depth:.2f}")

    # Right inspector column (858..1260)
    ins_x, ins_w = 858, 402

    # Panel 1: Refined Depth Map inset
    p1_y, p1_h = 68, 224
    draw_rounded_box(draw, (ins_x, p1_y, ins_x + ins_w, p1_y + p1_h), fill=C_BG_PANEL, outline=C_BORDER, radius=12)
    draw.text((ins_x + 14, p1_y + 10), "REFINED DEPTH MAP (INFERNO)", font=FONTS.get("mono_bold", 12), fill=C_TEXT_SECONDARY)
    draw.text((ins_x + ins_w - 115, p1_y + 10), "Far 0 -> 1 Near", font=FONTS.get("mono", 11), fill=C_TEXT_MUTED)
    d_fit, (dox, doy, drw, drh) = fit_cover_or_contain(clip.depth_vis_u8, ins_w - 24, p1_h - 44, contain=True, bg_color=(9, 11, 15))
    canvas.paste(Image.fromarray(d_fit), (ins_x + 12, p1_y + 32))
    # Synced small crosshair on depth map
    drx = ins_x + 12 + dox + int(nx * drw)
    dry = p1_y + 32 + doy + int(ny * drh)
    draw.ellipse((drx - 6, dry - 6, drx + 6, dry + 6), outline=C_WHITE, width=2)

    # Panel 2: Live Signed CoC Map inset
    p2_y, p2_h = 304, 224
    draw_rounded_box(draw, (ins_x, p2_y, ins_x + ins_w, p2_y + p2_h), fill=C_BG_PANEL, outline=C_BORDER, radius=12)
    draw.text((ins_x + 14, p2_y + 10), "LIVE SIGNED CoC MAP", font=FONTS.get("mono_bold", 12), fill=C_TEXT_SECONDARY)
    draw.text((ins_x + ins_w - 170, p2_y + 10), "Blue=BG  White=0  Red=FG", font=FONTS.get("mono", 11), fill=C_TEXT_MUTED)
    c_fit, _ = fit_cover_or_contain(coc_img, ins_w - 24, p2_h - 44, contain=True, bg_color=(9, 11, 15))
    canvas.paste(Image.fromarray(c_fit), (ins_x + 12, p2_y + 32))

    # Panel 3: Focal Plane Slider Readout
    p3_y, p3_h = 540, 126
    draw_rounded_box(draw, (ins_x, p3_y, ins_x + ins_w, p3_y + p3_h), fill=C_BG_PANEL, outline=C_BORDER, radius=12)
    draw.text((ins_x + 14, p3_y + 12), "FOCAL PLANE TRACKER", font=FONTS.get("mono_bold", 12), fill=C_TEXT_SECONDARY)
    draw.text((ins_x + ins_w - 86, p3_y + 10), f"d = {cur_depth:.2f}", font=FONTS.get("mono_bold", 15), fill=C_ACCENT)

    # Slider track
    sx0, sx1, sy = ins_x + 18, ins_x + ins_w - 18, p3_y + 58
    draw.rounded_rectangle((sx0, sy - 4, sx1, sy + 4), radius=4, fill=C_BG_ELEVATED)
    knob_x = int(sx0 + (sx1 - sx0) * cur_depth)
    draw.rounded_rectangle((sx0, sy - 4, knob_x, sy + 4), radius=4, fill=C_ACCENT)
    draw.ellipse((knob_x - 9, sy - 9, knob_x + 9, sy + 9), fill=C_WHITE, outline=C_ACCENT, width=3)
    draw.text((sx0, sy + 16), "Far (0.00)", font=FONTS.get("mono", 11), fill=C_TEXT_MUTED)
    draw.text((sx0 + (sx1 - sx0) // 2 - 28, sy + 16), "Mid (0.50)", font=FONTS.get("mono", 11), fill=C_TEXT_MUTED)
    draw.text((sx1 - 66, sy + 16), "Near (1.00)", font=FONTS.get("mono", 11), fill=C_TEXT_MUTED)

    draw.text((ins_x + 18, p3_y + 98), "Depth cached once -> instant post-capture refocus", font=FONTS.get("sans", 12), fill=C_TEXT_SECONDARY)

    draw_studio_chrome(
        draw,
        section_tag="01 · RACK FOCUS",
        section_title="Interactive Click-to-Focus Refocusing",
        progress=global_progress,
        telemetry_items=[
            ("METHOD", "occlusion_layered", C_EMERALD),
            ("FOCAL_D", f"{cur_depth:.2f}", C_ACCENT),
            ("APERTURE", "f/1.8", C_AMBER),
            ("GUIDED", "ON", C_EMERALD),
            ("RENDER", f"{clip.avg_render_ms:.0f} ms (CPU)", C_TEXT_PRIMARY),
        ],
    )
    return np.asarray(canvas, dtype=np.uint8)


@dataclass
class ApertureBokehData:
    aperture_keyframes: list[np.ndarray]
    aperture_fstops: list[float]
    shape_renders: dict[str, np.ndarray]  # disk, hexagon, gaussian
    shape_times: dict[str, float]
    zoom_center: tuple[int, int]


def prepare_aperture_bokeh_data(pipeline: RefocusPipeline) -> ApertureBokehData:
    """Pre-render aperture sweep (f/11 -> f/1.4) and 3 bokeh shapes on syn_02_bokeh_lights."""
    img_path = REPO_ROOT / "Assets" / "synthetic" / "syn_02_bokeh_lights" / "image.png"
    gt_depth_path = REPO_ROOT / "Assets" / "synthetic" / "syn_02_bokeh_lights" / "gt_depth.npy"
    img = load_image_rgb(img_path, max_side=640)

    # Use clean GT depth for crisp optical demonstration of aperture & bokeh PSF shapes
    gt_d = np.load(gt_depth_path).astype(np.float32)
    depth_res = DepthResult(raw_depth=gt_d, refined_depth=gt_d, model_name="syn_gt_depth", device="cpu", inference_ms=0.0, from_cache=True)

    # 9 aperture keyframes from f/11 (aperture=0.14) to f/1.4 (aperture=1.35)
    fstops = [11.0, 8.0, 5.6, 4.0, 2.8, 2.2, 1.8, 1.6, 1.4]
    apertures = [0.14, 0.22, 0.34, 0.48, 0.68, 0.86, 1.04, 1.20, 1.38]

    ap_kf: list[np.ndarray] = []
    for ap in apertures:
        params = FocusParams(
            focus_depth=0.88,
            aperture=ap,
            max_blur_radius=24.0,
            focal_range=0.05,
            bokeh_shape="disk",
            num_layers=10,
            highlight_boost=1.4,
            use_guided_refinement=False,
            method="occlusion_layered",
        )
        res = pipeline.refocus(img, params, depth_result=depth_res)
        ap_kf.append(to_u8(res.image_rgb))

    shape_renders: dict[str, np.ndarray] = {}
    shape_times: dict[str, float] = {}
    for shape in ("disk", "hexagon", "gaussian"):
        params = FocusParams(
            focus_depth=0.88,
            aperture=1.35,
            max_blur_radius=24.0,
            focal_range=0.05,
            bokeh_shape=shape,  # type: ignore[arg-type]
            num_layers=10,
            highlight_boost=1.5,
            use_guided_refinement=False,
            method="occlusion_layered",
        )
        res = pipeline.refocus(img, params, depth_result=depth_res)
        shape_renders[shape] = to_u8(res.image_rgb)
        shape_times[shape] = float(res.render_ms)

    # Pick a region in the upper sky rich with point-light specular highlights
    gray = np.mean(img, axis=2)
    mask_sky = (gt_d < 0.25)
    ys, xs = np.where(mask_sky & (gray > 0.75))
    if len(xs) > 0:
        # Choose a bright light cluster away from borders
        valid = (xs > 110) & (xs < img.shape[1] - 110) & (ys > 70) & (ys < img.shape[0] // 2 + 40)
        if np.any(valid):
            cx, cy = int(np.median(xs[valid])), int(np.median(ys[valid]))
        else:
            cx, cy = int(xs[0]), int(ys[0])
    else:
        cx, cy = img.shape[1] // 2, img.shape[0] // 3

    return ApertureBokehData(
        aperture_keyframes=ap_kf,
        aperture_fstops=fstops,
        shape_renders=shape_renders,
        shape_times=shape_times,
        zoom_center=(cx, cy),
    )


def render_aperture_sweep_frame(data: ApertureBokehData, t_norm: float, global_progress: float) -> np.ndarray:
    """Act 3A (0:36-0:46): Real-time aperture opening f/11 -> f/1.4 with iris animation."""
    # Hold briefly at f/11, sweep smoothly to f/1.4, hold at f/1.4
    if t_norm < 0.12:
        u = 0.0
    elif t_norm < 0.82:
        u = ease_in_out((t_norm - 0.12) / 0.70)
    else:
        u = 1.0

    img_u8 = sample_interpolated_keyframe(data.aperture_keyframes, u)
    # Log-interpolated f-stop readout
    f_val = math.exp(lerp(math.log(11.0), math.log(1.4), u))
    f_label = f"f/{f_val:.1f}"

    canvas = new_studio_canvas()
    draw = ImageDraw.Draw(canvas)

    # Main viewport (20, 68, 820, 598)
    vp_x, vp_y, vp_w, vp_h = 20, 68, 820, 598
    draw_rounded_box(draw, (vp_x, vp_y, vp_x + vp_w, vp_y + vp_h), fill=C_BG_PANEL, outline=C_BORDER, radius=12)
    draw.text((vp_x + 16, vp_y + 12), "syn_02_bokeh_lights · Specular Aperture Sweep", font=FONTS.get("bold", 17), fill=C_TEXT_PRIMARY)
    draw.text((vp_x + 16, vp_y + 34), "Foreground silhouette locked in focus (d = 0.88) while aperture opens from f/11 to f/1.4", font=FONTS.get("sans", 13), fill=C_TEXT_SECONDARY)

    img_box_x, img_box_y, img_box_w, img_box_h = vp_x + 14, vp_y + 60, vp_w - 28, vp_h - 74
    fitted, (ox, oy, rw, rh) = fit_cover_or_contain(img_u8, img_box_w, img_box_h, contain=True, bg_color=(9, 11, 15))
    canvas.paste(Image.fromarray(fitted), (img_box_x, img_box_y))

    # Highlight zoomed specular box on main frame
    ih, iw = img_u8.shape[:2]
    crop_w, crop_h = 150, 110
    zx, zy = data.zoom_center
    bx0 = img_box_x + ox + int(max(0, zx - crop_w // 2) / iw * rw)
    by0 = img_box_y + oy + int(max(0, zy - crop_h // 2) / ih * rh)
    bx1 = img_box_x + ox + int(min(iw, zx + crop_w // 2) / iw * rw)
    by1 = img_box_y + oy + int(min(ih, zy + crop_h // 2) / ih * rh)
    draw.rectangle((bx0, by0, bx1, by1), outline=C_AMBER, width=2)

    # Right column: Animated Iris + 2.5x Specular Zoom
    ins_x, ins_w = 858, 402
    draw_rounded_box(draw, (ins_x, 68, ins_x + ins_w, 330), fill=C_BG_PANEL, outline=C_BORDER, radius=12)
    draw.text((ins_x + 16, 80), "VIRTUAL LENS DIAPHRAGM", font=FONTS.get("mono_bold", 12), fill=C_TEXT_SECONDARY)
    draw_aperture_iris(draw, ins_x + ins_w // 2, 198, 72, u, f_label)
    draw.text((ins_x + 24, 302), "Deep DoF (f/11)", font=FONTS.get("mono", 11), fill=C_TEXT_MUTED)
    draw.text((ins_x + ins_w - 134, 302), "Shallow DoF (f/1.4)", font=FONTS.get("mono", 11), fill=C_AMBER)

    # Zoomed specular bokeh panel
    draw_rounded_box(draw, (ins_x, 344, ins_x + ins_w, 666), fill=C_BG_PANEL, outline=C_AMBER, radius=12, width=2)
    draw.text((ins_x + 16, 356), "2.5x SPECULAR BOKEH MAGNIFIER", font=FONTS.get("mono_bold", 12), fill=C_AMBER)
    zoom_patch = extract_zoom_crop(img_u8, data.zoom_center, crop_w, crop_h, ins_w - 28, 272)
    canvas.paste(Image.fromarray(zoom_patch), (ins_x + 14, 382))

    draw_studio_chrome(
        draw,
        section_tag="02 · APERTURE",
        section_title="Programmable Thin-Lens Aperture Control",
        progress=global_progress,
        telemetry_items=[
            ("APERTURE", f_label, C_AMBER),
            ("BOKEH_PSF", "Circular Disk", C_ACCENT),
            ("SPECULAR_BOOST", "1.4x", C_ACCENT),
            ("FOCAL_D", "0.88 (Near)", C_EMERALD),
        ],
    )
    return np.asarray(canvas, dtype=np.uint8)


def render_bokeh_shapes_frame(data: ApertureBokehData, t_norm: float, global_progress: float) -> np.ndarray:
    """Act 3B (0:46-0:56): Side-by-side Circular Disk vs Hexagonal vs Gaussian bokeh showcase."""
    canvas = new_studio_canvas()
    draw = ImageDraw.Draw(canvas)

    active_idx = 0 if t_norm < 0.34 else (1 if t_norm < 0.68 else 2)
    specs = [
        ("disk", "Circular Disk PSF", "Uniform physical lens bokeh disc", C_ACCENT),
        ("hexagon", "6-Blade Hexagonal PSF", "Cinematic polygonal iris highlights", C_AMBER),
        ("gaussian", "Gaussian PSF (Baseline)", "Soft falloff without crisp bokeh rims", C_TEXT_SECONDARY),
    ]

    panel_w = 396
    gap = 22
    start_x = 24
    for idx, (key, title, subtitle, color) in enumerate(specs):
        x0 = start_x + idx * (panel_w + gap)
        is_active = idx == active_idx
        border = color if is_active else C_BORDER
        draw_rounded_box(draw, (x0, 72, x0 + panel_w, 666), fill=C_BG_PANEL, outline=border, radius=14, width=3 if is_active else 1)

        draw_pill(
            draw,
            x0 + 16,
            86,
            title.upper(),
            fill=C_BG_ELEVATED,
            outline=border,
            text_color=color if is_active else C_TEXT_PRIMARY,
            font_style="mono_bold",
            font_size=12,
            pad_x=10,
            pad_y=5,
        )
        draw.text((x0 + 16, 120), subtitle, font=FONTS.get("sans", 13), fill=C_TEXT_SECONDARY)

        img_u8 = data.shape_renders[key]
        # Full scene preview
        full_fit, _ = fit_cover_or_contain(img_u8, panel_w - 28, 250, contain=True, bg_color=(9, 11, 15))
        canvas.paste(Image.fromarray(full_fit), (x0 + 14, 146))
        draw.rectangle((x0 + 14, 146, x0 + panel_w - 14, 396), outline=C_BORDER, width=1)

        # 3x zoomed specular crop below
        draw.text((x0 + 16, 408), "3x SPECULAR HIGHLIGHT CROP", font=FONTS.get("mono_bold", 11), fill=color if is_active else C_TEXT_MUTED)
        zoom = extract_zoom_crop(img_u8, data.zoom_center, 128, 92, panel_w - 28, 224)
        canvas.paste(Image.fromarray(zoom), (x0 + 14, 428))
        draw.rectangle((x0 + 14, 428, x0 + panel_w - 14, 652), outline=border, width=2 if is_active else 1)

    draw_studio_chrome(
        draw,
        section_tag="02 · BOKEH PSF",
        section_title="Aperture Shape Comparison: Disk vs. Hexagon vs. Gaussian",
        progress=global_progress,
        telemetry_items=[
            ("SCENE", "syn_02_bokeh_lights", C_TEXT_PRIMARY),
            ("ACTIVE", specs[active_idx][1], specs[active_idx][3]),
            ("APERTURE", "f/1.4", C_AMBER),
            ("SPECULAR_BOOST", "1.5x", C_ACCENT),
        ],
    )
    return np.asarray(canvas, dtype=np.uint8)


@dataclass
class ComparisonData:
    uniform_u8: np.ndarray
    naive_u8: np.ndarray
    proposed_u8: np.ndarray
    edge_center: tuple[int, int]
    # Guided filter ON/OFF on real_03_fine_edges_chelsea
    guided_off_img: np.ndarray
    guided_on_img: np.ndarray
    guided_off_depth: np.ndarray
    guided_on_depth: np.ndarray
    guided_edge_center: tuple[int, int]


def prepare_comparison_data(pipeline: RefocusPipeline) -> ComparisonData:
    """Pre-render Uniform, Naive Depth, Proposed Occlusion-Aware, and Guided ON/OFF comparisons."""
    # 1. syn_01_layered_cards for clean method comparison & boundary halo proof
    syn_img_path = REPO_ROOT / "Assets" / "synthetic" / "syn_01_layered_cards" / "image.png"
    syn_gt_path = REPO_ROOT / "Assets" / "synthetic" / "syn_01_layered_cards" / "gt_depth.npy"
    syn_img = load_image_rgb(syn_img_path, max_side=640)
    syn_d = np.load(syn_gt_path).astype(np.float32)
    syn_depth_res = DepthResult(raw_depth=syn_d, refined_depth=syn_d, model_name="syn_gt_depth", device="cpu", inference_ms=0.0, from_cache=True)

    base_params = FocusParams(
        focus_depth=0.92,
        aperture=1.15,
        max_blur_radius=22.0,
        focal_range=0.05,
        bokeh_shape="disk",
        num_layers=12,
        use_guided_refinement=False,
        method="occlusion_layered",
    )
    results = pipeline.compare_methods(
        syn_img,
        base_params,
        ["uniform", "naive_depth", "occlusion_layered"],
        depth_result=syn_depth_res,
    )

    # Strongest near (0.92) -> far (0.12) boundary in syn_01_layered_cards is at x=562, y=240
    edge_center = (552, 240)

    # 2. Guided filter ON vs OFF on real_03_fine_edges_chelsea
    cat_path = REPO_ROOT / "Assets" / "real" / "real_03_fine_edges_chelsea.jpg"
    cat_img = load_image_rgb(cat_path, max_side=640)
    cat_depth = pipeline.estimate_depth(cat_img, cache_key=str(cat_path), refine=True, guided_radius=5, guided_eps=2e-3)

    p_off = FocusParams(
        focus_depth=0.86,
        aperture=1.2,
        max_blur_radius=22.0,
        focal_range=0.05,
        bokeh_shape="disk",
        num_layers=12,
        use_guided_refinement=False,
        guided_radius=5,
        guided_eps=2e-3,
        method="occlusion_layered",
    )
    p_on = FocusParams(
        focus_depth=0.86,
        aperture=1.2,
        max_blur_radius=22.0,
        focal_range=0.05,
        bokeh_shape="disk",
        num_layers=12,
        use_guided_refinement=True,
        guided_radius=5,
        guided_eps=2e-3,
        method="occlusion_layered",
    )
    res_off = pipeline.refocus(cat_img, p_off, depth_result=cat_depth)
    res_on = pipeline.refocus(cat_img, p_on, depth_result=cat_depth)

    # Pick high-gradient cat ear/head silhouette edge
    assert cat_depth.refined_depth is not None
    grad_mag = np.hypot(np.gradient(cat_depth.refined_depth, axis=1), np.gradient(cat_depth.refined_depth, axis=0))
    H, W = grad_mag.shape
    sub = grad_mag[int(H * 0.12) : int(H * 0.55), int(W * 0.20) : int(W * 0.85)]
    ey, ex = np.unravel_index(int(np.argmax(sub)), sub.shape)
    guided_edge_center = (ex + int(W * 0.20), ey + int(H * 0.12))

    return ComparisonData(
        uniform_u8=to_u8(results["uniform"].image_rgb),
        naive_u8=to_u8(results["naive_depth"].image_rgb),
        proposed_u8=to_u8(results["occlusion_layered"].image_rgb),
        edge_center=edge_center,
        guided_off_img=to_u8(res_off.image_rgb),
        guided_on_img=to_u8(res_on.image_rgb),
        guided_off_depth=to_u8(depth_to_colormap(cat_depth.raw_depth)),
        guided_on_depth=to_u8(depth_to_colormap(cat_depth.refined_depth)),
        guided_edge_center=guided_edge_center,
    )


def render_split_loupe_frame(
    left_img: np.ndarray,
    right_img: np.ndarray,
    *,
    left_label: str,
    right_label: str,
    left_color: tuple[int, int, int],
    right_color: tuple[int, int, int],
    left_note: str,
    right_note: str,
    edge_center: tuple[int, int],
    t_norm: float,
    global_progress: float,
    section_tag: str,
    section_title: str,
    scene_header: str,
) -> np.ndarray:
    """Render an animated split-screen wipe + side-by-side 3x zoomed boundary loupe."""
    # Smooth ping-pong wipe across the frame
    wipe_u = 0.5 + 0.38 * math.sin(2.0 * math.pi * (t_norm - 0.12))
    wipe_u = max(0.12, min(0.88, wipe_u))

    canvas = new_studio_canvas()
    draw = ImageDraw.Draw(canvas)

    # Main Split-Screen Viewport (20, 68, 820, 598)
    vp_x, vp_y, vp_w, vp_h = 20, 68, 820, 598
    draw_rounded_box(draw, (vp_x, vp_y, vp_x + vp_w, vp_y + vp_h), fill=C_BG_PANEL, outline=C_BORDER, radius=12)
    draw.text((vp_x + 16, vp_y + 12), scene_header, font=FONTS.get("bold", 17), fill=C_TEXT_PRIMARY)
    draw.text((vp_x + 16, vp_y + 34), "Animated split-screen comparator · Inspect foreground/background silhouette edge", font=FONTS.get("sans", 13), fill=C_TEXT_SECONDARY)

    img_box_x, img_box_y, img_box_w, img_box_h = vp_x + 14, vp_y + 60, vp_w - 28, vp_h - 74
    fit_l, (ox, oy, rw, rh) = fit_cover_or_contain(left_img, img_box_w, img_box_h, contain=True, bg_color=(9, 11, 15))
    fit_r, _ = fit_cover_or_contain(right_img, img_box_w, img_box_h, contain=True, bg_color=(9, 11, 15))

    split_px = int(ox + rw * wipe_u)
    composite = fit_r.copy()
    composite[:, :split_px] = fit_l[:, :split_px]
    canvas.paste(Image.fromarray(composite), (img_box_x, img_box_y))

    # Wipe divider line + handle
    div_x = img_box_x + split_px
    draw.line((div_x, img_box_y, div_x, img_box_y + img_box_h), fill=C_WHITE, width=3)
    cy = img_box_y + img_box_h // 2
    draw.ellipse((div_x - 14, cy - 14, div_x + 14, cy + 14), fill=C_BG_SURFACE, outline=C_WHITE, width=2)
    draw.text((div_x - 8, cy - 9), "<>", font=FONTS.get("mono_bold", 12), fill=C_ACCENT)

    # Corner pills inside viewport
    draw_pill(draw, img_box_x + 14, img_box_y + 14, left_label, fill=(24, 16, 22), outline=left_color, text_color=left_color, font_style="mono_bold", font_size=13)
    draw_pill(draw, img_box_x + img_box_w - 280, img_box_y + 14, right_label, fill=(14, 28, 22), outline=right_color, text_color=right_color, font_style="mono_bold", font_size=13)

    # Mark zoomed boundary box on main image
    ih, iw = left_img.shape[:2]
    crop_w, crop_h = 110, 76
    ex, ey = edge_center
    bx0 = img_box_x + ox + int(max(0, ex - crop_w // 2) / iw * rw)
    by0 = img_box_y + oy + int(max(0, ey - crop_h // 2) / ih * rh)
    bx1 = img_box_x + ox + int(min(iw, ex + crop_w // 2) / iw * rw)
    by1 = img_box_y + oy + int(min(ih, ey + crop_h // 2) / ih * rh)
    draw.rectangle((bx0, by0, bx1, by1), outline=C_AMBER, width=2)

    # Right column: Stacked 3x Boundary Loupes (Top = Left Baseline, Bottom = Right Proposed)
    ins_x, ins_w = 858, 402
    loupe_h = 292
    for idx, (img_src, lbl, note, col, py) in enumerate(
        [
            (left_img, f"3x LOUPE · {left_label}", left_note, left_color, 68),
            (right_img, f"3x LOUPE · {right_label}", right_note, right_color, 374),
        ]
    ):
        draw_rounded_box(draw, (ins_x, py, ins_x + ins_w, py + loupe_h), fill=C_BG_PANEL, outline=col, radius=12, width=2)
        draw.text((ins_x + 14, py + 10), lbl, font=FONTS.get("mono_bold", 12), fill=col)
        draw.text((ins_x + 14, py + 28), note, font=FONTS.get("sans", 13), fill=C_TEXT_SECONDARY)
        patch = extract_zoom_crop(img_src, edge_center, crop_w, crop_h, ins_w - 28, loupe_h - 64)
        canvas.paste(Image.fromarray(patch), (ins_x + 14, py + 52))
        draw.rectangle((ins_x + 14, py + 52, ins_x + ins_w - 14, py + loupe_h - 12), outline=C_BORDER, width=1)

    draw_studio_chrome(
        draw,
        section_tag=section_tag,
        section_title=section_title,
        progress=global_progress,
        telemetry_items=[
            ("LEFT", left_label, left_color),
            ("RIGHT", right_label, right_color),
            ("LOUPE", "3x Nearest-Pixel Crop", C_AMBER),
            ("FOCUS", "Near Foreground", C_ACCENT),
        ],
    )
    return np.asarray(canvas, dtype=np.uint8)


def render_guided_ablation_frame(data: ComparisonData, t_norm: float, global_progress: float) -> np.ndarray:
    """Act 4B (1:14-1:24): RGB-Guided Depth Refinement ON vs OFF on real_03_fine_edges_chelsea."""
    wipe_u = 0.5 + 0.36 * math.sin(2.0 * math.pi * (t_norm - 0.15))
    wipe_u = max(0.14, min(0.86, wipe_u))

    canvas = new_studio_canvas()
    draw = ImageDraw.Draw(canvas)

    # Left viewport: Refocused image split (OFF vs ON)
    vp_x, vp_y, vp_w, vp_h = 20, 68, 820, 598
    draw_rounded_box(draw, (vp_x, vp_y, vp_x + vp_w, vp_y + vp_h), fill=C_BG_PANEL, outline=C_BORDER, radius=12)
    draw.text((vp_x + 16, vp_y + 12), "real_03_fine_edges_chelsea · Guided Depth Refinement Ablation", font=FONTS.get("bold", 17), fill=C_TEXT_PRIMARY)
    draw.text((vp_x + 16, vp_y + 34), "RGB-Guided Filter (r=5, eps=2e-3) snaps neural depth edges onto fine fur & ear silhouettes", font=FONTS.get("sans", 13), fill=C_TEXT_SECONDARY)

    img_box_x, img_box_y, img_box_w, img_box_h = vp_x + 14, vp_y + 60, vp_w - 28, vp_h - 74
    fit_off, (ox, oy, rw, rh) = fit_cover_or_contain(data.guided_off_img, img_box_w, img_box_h, contain=True, bg_color=(9, 11, 15))
    fit_on, _ = fit_cover_or_contain(data.guided_on_img, img_box_w, img_box_h, contain=True, bg_color=(9, 11, 15))

    split_px = int(ox + rw * wipe_u)
    comp = fit_on.copy()
    comp[:, :split_px] = fit_off[:, :split_px]
    canvas.paste(Image.fromarray(comp), (img_box_x, img_box_y))

    div_x = img_box_x + split_px
    draw.line((div_x, img_box_y, div_x, img_box_y + img_box_h), fill=C_WHITE, width=3)
    draw_pill(draw, img_box_x + 14, img_box_y + 14, "GUIDED FILTER: OFF", fill=(24, 16, 22), outline=C_ROSE, text_color=C_ROSE, font_style="mono_bold", font_size=13)
    draw_pill(draw, img_box_x + img_box_w - 210, img_box_y + 14, "GUIDED FILTER: ON", fill=(14, 28, 22), outline=C_EMERALD, text_color=C_EMERALD, font_style="mono_bold", font_size=13)

    # Right column: 3x Depth Map Edge Comparison (Raw vs Guided)
    ins_x, ins_w = 858, 402
    crop_w, crop_h = 110, 76
    for py, depth_vis, title, sub, col in [
        (68, data.guided_off_depth, "3x DEPTH EDGE · GUIDED OFF (RAW)", "Soft neural depth transition bleeds across ear", C_ROSE),
        (374, data.guided_on_depth, "3x DEPTH EDGE · GUIDED ON (REFINED)", "Crisp depth discontinuity aligned to RGB pixels", C_EMERALD),
    ]:
        draw_rounded_box(draw, (ins_x, py, ins_x + ins_w, py + 292), fill=C_BG_PANEL, outline=col, radius=12, width=2)
        draw.text((ins_x + 14, py + 10), title, font=FONTS.get("mono_bold", 12), fill=col)
        draw.text((ins_x + 14, py + 28), sub, font=FONTS.get("sans", 13), fill=C_TEXT_SECONDARY)
        patch = extract_zoom_crop(depth_vis, data.guided_edge_center, crop_w, crop_h, ins_w - 28, 228)
        canvas.paste(Image.fromarray(patch), (ins_x + 14, py + 52))

    draw_studio_chrome(
        draw,
        section_tag="03 · GUIDED FILTER",
        section_title="RGB-Guided Depth Refinement (ON vs. OFF)",
        progress=global_progress,
        telemetry_items=[
            ("FILTER", "He et al. Fast Guided Filter", C_ACCENT),
            ("PARAMS", "radius=5, eps=2e-3", C_AMBER),
            ("SCENE", "real_03_fine_edges_chelsea", C_TEXT_PRIMARY),
            ("METHOD", "occlusion_layered", C_EMERALD),
        ],
    )
    return np.asarray(canvas, dtype=np.uint8)


@dataclass
class SubjectLockDemoData:
    pure_depth_u8: np.ndarray
    locked_u8: np.ndarray
    mask_overlay_u8: np.ndarray
    click_xy: tuple[int, int]
    loupe_center: tuple[int, int]
    locked_label: str
    img_shape: tuple[int, int]


def prepare_subject_lock_demo_data(pipeline: RefocusPipeline) -> SubjectLockDemoData:
    """Pre-render Pure Depth-Plane Focus vs Hybrid Mask R-CNN + SlimSAM AI Subject Lock."""
    moto_path = REPO_ROOT / "Assets" / "real" / "real_04_perspective_motorcycle.jpg"
    img = load_image_rgb(moto_path, max_side=640)
    h, w = img.shape[:2]
    depth_res = pipeline.estimate_depth(
        img,
        cache_key=f"demo_subject_{moto_path.stem}_{w}x{h}",
        refine=True,
        guided_radius=5,
        guided_eps=2e-3,
    )
    seg_res = pipeline.segment_subjects(img, cache_key=f"demo_subject_{moto_path.stem}_{w}x{h}")

    click_xy = (int(round(w * 0.526)), int(round(h * 0.58)))  # Engine / motorcycle center
    common = dict(
        focus_point=click_xy,
        aperture=1.0,
        max_blur_radius=24.0,
        focal_range=0.025,
        bokeh_shape="disk",
        num_layers=12,
        use_guided_refinement=True,
        guided_radius=5,
        guided_eps=2e-3,
        method="occlusion_layered",
    )
    res_pure = pipeline.refocus(
        img,
        FocusParams(**common, subject_lock=False),
        depth_result=depth_res,
    )
    res_lock = pipeline.refocus(
        img,
        FocusParams(**common, subject_lock=True),
        depth_result=depth_res,
        segmentation_result=seg_res,
    )

    subj_mask = res_lock.metadata.get("subject_mask")
    if isinstance(subj_mask, np.ndarray):
        alpha = np.clip(subj_mask, 0.0, 1.0)[..., None]
        dimmed = img * 0.34
        cyan = np.array([0.10, 0.78, 0.98], dtype=np.float32)
        vis = dimmed * (1.0 - alpha) + (img * 0.70 + cyan * 0.30) * alpha
        bin_u8 = (alpha[..., 0] >= 0.5).astype(np.uint8)
        edge = cv2.morphologyEx(bin_u8, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8)) > 0
        vis[edge] = np.array([0.22, 0.88, 1.0], dtype=np.float32)
        mask_overlay_u8 = to_u8(vis)
    else:
        mask_overlay_u8 = to_u8(img)

    # Loupe anchored on handlebars / front forks where depth-gated hole punch blurs background gaps
    loupe_center = (int(round(w * 0.62)), int(round(h * 0.38)))
    locked_label = str(res_lock.metadata.get("locked_subject_label") or "motorcycle")

    return SubjectLockDemoData(
        pure_depth_u8=to_u8(res_pure.image_rgb),
        locked_u8=to_u8(res_lock.image_rgb),
        mask_overlay_u8=mask_overlay_u8,
        click_xy=click_xy,
        loupe_center=loupe_center,
        locked_label=locked_label,
        img_shape=(h, w),
    )


def render_subject_lock_frame(data: SubjectLockDemoData, t_norm: float, global_progress: float) -> np.ndarray:
    """Act 4C: Animated split wipe comparing Pure Depth Plane vs AI Subject Focus Lock."""
    wipe_u = 0.5 + 0.36 * math.sin(2.0 * math.pi * (t_norm - 0.14))
    wipe_u = max(0.14, min(0.86, wipe_u))

    canvas = new_studio_canvas()
    draw = ImageDraw.Draw(canvas)

    vp_x, vp_y, vp_w, vp_h = 20, 68, 820, 598
    draw_rounded_box(draw, (vp_x, vp_y, vp_x + vp_w, vp_y + vp_h), fill=C_BG_PANEL, outline=C_BORDER, radius=12)
    draw.text((vp_x + 16, vp_y + 12), "real_04_perspective_motorcycle · Hybrid AI Subject Focus Lock", font=FONTS.get("bold", 17), fill=C_TEXT_PRIMARY)
    draw.text((vp_x + 16, vp_y + 34), "Mask R-CNN + SlimSAM locks entire angled subject while depth-gated hole punch blurs handlebar & fork gaps", font=FONTS.get("sans", 13), fill=C_TEXT_SECONDARY)

    img_box_x, img_box_y, img_box_w, img_box_h = vp_x + 14, vp_y + 60, vp_w - 28, vp_h - 74
    fit_pure, (ox, oy, rw, rh) = fit_cover_or_contain(data.pure_depth_u8, img_box_w, img_box_h, contain=True, bg_color=(9, 11, 15))
    fit_lock, _ = fit_cover_or_contain(data.locked_u8, img_box_w, img_box_h, contain=True, bg_color=(9, 11, 15))

    split_px = int(ox + rw * wipe_u)
    comp = fit_lock.copy()
    comp[:, :split_px] = fit_pure[:, :split_px]
    canvas.paste(Image.fromarray(comp), (img_box_x, img_box_y))

    div_x = img_box_x + split_px
    draw.line((div_x, img_box_y, div_x, img_box_y + img_box_h), fill=C_WHITE, width=3)
    draw_pill(draw, img_box_x + 14, img_box_y + 14, "PURE DEPTH PLANE", fill=(24, 16, 22), outline=C_ROSE, text_color=C_ROSE, font_style="mono_bold", font_size=13)
    draw_pill(draw, img_box_x + img_box_w - 236, img_box_y + 14, "AI SUBJECT LOCK (OURS)", fill=(14, 28, 22), outline=C_EMERALD, text_color=C_EMERALD, font_style="mono_bold", font_size=13)

    # Mark click reticle and handlebar/fork loupe box
    ih, iw = data.img_shape
    rx = img_box_x + ox + int(data.click_xy[0] / iw * rw)
    ry = img_box_y + oy + int(data.click_xy[1] / ih * rh)
    draw_reticle(draw, rx, ry, color=C_ACCENT, label=f"Locked: {data.locked_label}")

    crop_w, crop_h = 150, 102
    lx, ly = data.loupe_center
    bx0 = img_box_x + ox + int(max(0, lx - crop_w // 2) / iw * rw)
    by0 = img_box_y + oy + int(max(0, ly - crop_h // 2) / ih * rh)
    bx1 = img_box_x + ox + int(min(iw, lx + crop_w // 2) / iw * rw)
    by1 = img_box_y + oy + int(min(ih, ly + crop_h // 2) / ih * rh)
    draw.rectangle((bx0, by0, bx1, by1), outline=C_AMBER, width=2)

    # Right column: Top = Cyan Subject Mask + Hole Punch; Bottom = 3x Handlebar/Fork Loupe
    ins_x, ins_w = 858, 402
    draw_rounded_box(draw, (ins_x, 68, ins_x + ins_w, 360), fill=C_BG_PANEL, outline=C_ACCENT, radius=12, width=2)
    draw.text((ins_x + 14, 78), "SUBJECT MASK + DEPTH-GATED HOLE PUNCH", font=FONTS.get("mono_bold", 12), fill=C_ACCENT)
    draw.text((ins_x + 14, 96), "Enclosed background gaps between forks & spokes stay blurred", font=FONTS.get("sans", 12), fill=C_TEXT_SECONDARY)
    m_fit, _ = fit_cover_or_contain(data.mask_overlay_u8, ins_w - 28, 228, contain=True, bg_color=(9, 11, 15))
    canvas.paste(Image.fromarray(m_fit), (ins_x + 14, 120))

    draw_rounded_box(draw, (ins_x, 374, ins_x + ins_w, 666), fill=C_BG_PANEL, outline=C_EMERALD, radius=12, width=2)
    draw.text((ins_x + 14, 384), "3x HANDLEBAR & FORK GAP LOUPE (LOCKED)", font=FONTS.get("mono_bold", 12), fill=C_EMERALD)
    draw.text((ins_x + 14, 402), "Handlebars & mirror stay crisp · Shelf gap cleanly defocused", font=FONTS.get("sans", 12), fill=C_TEXT_SECONDARY)
    patch = extract_zoom_crop(data.locked_u8, data.loupe_center, crop_w, crop_h, ins_w - 28, 228)
    canvas.paste(Image.fromarray(patch), (ins_x + 14, 426))

    draw_studio_chrome(
        draw,
        section_tag="03 · SUBJECT LOCK",
        section_title="Hybrid Mask R-CNN + SlimSAM Focus Lock",
        progress=global_progress,
        telemetry_items=[
            ("LOCKED", data.locked_label.upper(), C_EMERALD),
            ("REFINER", "SlimSAM + RGB Matting", C_ACCENT),
            ("HOLE_PUNCH", "Depth-Gated ON", C_AMBER),
            ("METHOD", "occlusion_layered", C_EMERALD),
        ],
    )
    return np.asarray(canvas, dtype=np.uint8)


def build_summary_frame(t_norm: float, global_progress: float) -> np.ndarray:
    """Act 5 (1:36-1:52): Interactive Web Studio summary, CLI reproducibility & closing."""
    canvas = new_studio_canvas()
    draw = ImageDraw.Draw(canvas)

    # Top heading
    draw.text((64, 76), "ApertureLab · Complete Reproducible System", font=FONTS.get("bold", 34), fill=C_TEXT_PRIMARY)
    draw.text(
        (64, 122),
        "Interactive FastAPI + Canvas Web Studio, Hybrid AI Subject Lock, and Automated 8-Scene Evaluation Suite",
        font=FONTS.get("sans", 17),
        fill=C_TEXT_SECONDARY,
    )

    # Left card: Interactive Studio Capabilities
    lx, ly, lw, lh = 64, 174, 560, 476
    draw_rounded_box(draw, (lx, ly, lx + lw, ly + lh), fill=C_BG_PANEL, outline=C_ACCENT, radius=14, width=2)
    draw_pill(draw, lx + 20, ly + 20, "INTERACTIVE WEB STUDIO", fill=C_ACCENT_DIM, outline=C_ACCENT, text_color=C_ACCENT, font_style="mono_bold", font_size=12)

    features = [
        ("Click-to-Focus + AI Subject Lock", "Lock whole angled objects with Mask R-CNN + SlimSAM hole punch"),
        ("Draggable Split Comparator", "Compare Original / Uniform Blur against Occlusion-Aware Bokeh"),
        ("2x2 Method Comparison Grid", "Inspect Uniform, Naive, Layered, and Gather Bokeh side-by-side"),
        ("3x Boundary Magnifier Loupe", "Pixel-level inspection of foreground/background edge halos"),
        ("Optical Maps & Depth Switcher", "Toggle Raw/Guided Depth, Signed CoC, Subject Mask & V2 Base/Small"),
        ("One-Click PNG Export", "Download full-resolution refocused renders with live telemetry"),
    ]
    fy = ly + 68
    for title, desc in features:
        draw.ellipse((lx + 24, fy + 6, lx + 34, fy + 16), fill=C_EMERALD)
        draw.text((lx + 46, fy), title, font=FONTS.get("bold", 16), fill=C_TEXT_PRIMARY)
        draw.text((lx + 46, fy + 22), desc, font=FONTS.get("sans", 14), fill=C_TEXT_SECONDARY)
        fy += 64

    # Right card: Reproducibility & CLI Commands
    rx, ry, rw, rh = 656, 174, 560, 476
    draw_rounded_box(draw, (rx, ry, rx + rw, ry + rh), fill=C_BG_PANEL, outline=C_BORDER_BRIGHT, radius=14, width=1)
    draw_pill(draw, rx + 20, ry + 20, "REPRODUCIBLE CLI WORKFLOW", fill=C_BG_ELEVATED, outline=C_AMBER, text_color=C_AMBER, font_style="mono_bold", font_size=12)

    cmds = [
        ("1. Launch Interactive Web Studio (http://127.0.0.1:8000)", "python Source_Code/run_app.py"),
        ("2. Run Quantitative 8-Scene Evaluation & Figures", "python Source_Code/tools/run_experiments.py"),
        ("3. Regenerate This 720p Demonstration Video", "python Source_Code/tools/record_demo.py"),
        ("4. Run Automated Unit & Pipeline Verification", "pytest Source_Code/tests -q"),
    ]
    cy = ry + 68
    for caption, cmd in cmds:
        draw.text((rx + 22, cy), caption, font=FONTS.get("sans", 14), fill=C_TEXT_SECONDARY)
        draw_rounded_box(draw, (rx + 22, cy + 24, rx + rw - 22, cy + 62), fill=C_BG_APP, outline=C_BORDER, radius=8)
        draw.text((rx + 36, cy + 34), f"$ {cmd}", font=FONTS.get("mono_bold", 14), fill=C_ACCENT)
        cy += 84

    # Closing badge inside right card
    draw_rounded_box(draw, (rx + 22, ry + rh - 68, rx + rw - 22, ry + rh - 20), fill=(14, 28, 22), outline=C_EMERALD, radius=10)
    draw.text(
        (rx + 34, ry + rh - 52),
        "CPU-First · Depth Anything V2 Base · Mask R-CNN + SlimSAM",
        font=FONTS.get("mono_bold", 13),
        fill=C_EMERALD,
    )

    draw_studio_chrome(
        draw,
        section_tag="04 · SUMMARY",
        section_title="Interactive Studio & Reproducibility",
        progress=global_progress,
        telemetry_items=[
            ("TOPIC", "07 · AI Depth-Aware Refocusing", C_ACCENT),
            ("DATASET", "3 Synthetic + 5 Real Scenes", C_TEXT_PRIMARY),
            ("RENDERERS", "4 Implemented (2 Baselines + 2 Proposed)", C_EMERALD),
            ("STATUS", "Ready for Live Q&A", C_AMBER),
        ],
    )

    arr = np.asarray(canvas, dtype=np.uint8)
    # Gentle fade-out over final 10%
    if t_norm > 0.90:
        alpha = ease_in_out((t_norm - 0.90) / 0.10)
        black = np.full_like(arr, C_BG_APP)
        return blend_frames(arr, black, alpha)
    return arr


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def generate_demo_video(output_path: Path, fps: int = DEFAULT_FPS, use_ffmpeg: bool = True) -> dict[str, float | int | str]:
    """Render all 5 acts into `output_path` and verify output metadata via cv2.VideoCapture."""
    t_start = time.perf_counter()
    print(f"[TKT-10] Initializing RefocusPipeline (v2-base) on CPU for {output_path} ({WIDTH}x{HEIGHT} @ {fps} fps)...")
    pipeline = RefocusPipeline(model_key="v2-base", device="cpu")

    # 1. Pre-render optical keyframes once (fast on CPU due to depth caching)
    print("[TKT-10] Pre-rendering Act 2A keyframes: real_04_perspective_motorcycle.jpg ...")
    clip_moto = prepare_rack_focus_clip(
        pipeline,
        REPO_ROOT / "Assets" / "real" / "real_04_perspective_motorcycle.jpg",
        scene_label="real_04_perspective_motorcycle.jpg",
        scene_subtitle="Middlebury multi-object workshop · Continuous perspective depth sweep",
        waypoints=[
            ("Near (Handlebars)", 0.60, 0.41, 0.88),
            ("Mid (Bike Frame)", 0.65, 0.67, 0.50),
            ("Far (Workshop Wall)", 0.37, 0.33, 0.14),
        ],
        num_keyframes=11,
    )

    print("[TKT-10] Pre-rendering Act 2B keyframes: real_02_tabletop_coffee.jpg ...")
    clip_coffee = prepare_rack_focus_clip(
        pipeline,
        REPO_ROOT / "Assets" / "real" / "real_02_tabletop_coffee.jpg",
        scene_label="real_02_tabletop_coffee.jpg",
        scene_subtitle="Multi-depth tabletop · Near cup rim -> mid saucer -> far background",
        waypoints=[
            ("Near (Cup Rim)", 0.41, 0.60, 0.88),
            ("Mid (Saucer)", 0.20, 0.30, 0.50),
            ("Far (Tabletop)", 0.66, 0.16, 0.24),
        ],
        num_keyframes=11,
    )

    print("[TKT-10] Pre-rendering Act 3 keyframes: syn_02_bokeh_lights (Aperture + Bokeh Shapes) ...")
    bokeh_data = prepare_aperture_bokeh_data(pipeline)

    print("[TKT-10] Pre-rendering Act 4 comparisons: syn_01_layered_cards & real_03_fine_edges_chelsea ...")
    comp_data = prepare_comparison_data(pipeline)

    print("[TKT-10] Pre-rendering Act 4C AI Subject Focus Lock showcase: real_04_perspective_motorcycle.jpg ...")
    subject_data = prepare_subject_lock_demo_data(pipeline)

    # Timeline durations (seconds) — total 112.0 seconds (within 60-180s course guideline)
    trans_frames = int(round(0.40 * fps))  # 12 frames per smooth cross-fade
    dur_act1 = 12.0
    dur_act2a = 12.0
    dur_act2b = 12.0
    dur_act3a = 10.0
    dur_act3b = 10.0
    dur_act4a_uniform = 6.0
    dur_act4a_naive = 12.0
    dur_act4b_guided = 10.0
    dur_act4c_subject = 12.0
    dur_act5 = 16.0

    total_target_frames = int(
        round(
            (
                dur_act1
                + dur_act2a
                + dur_act2b
                + dur_act3a
                + dur_act3b
                + dur_act4a_uniform
                + dur_act4a_naive
                + dur_act4b_guided
                + dur_act4c_subject
                + dur_act5
            )
            * fps
        )
    )

    writer = DemoVideoWriter(output_path, fps=fps, use_ffmpeg=use_ffmpeg)
    last_frame: np.ndarray | None = None

    def emit_segment(n_frames: int, frame_fn) -> None:
        nonlocal last_frame
        first = frame_fn(0, 0.0, writer.frame_count / max(1, total_target_frames))
        if last_frame is not None and trans_frames > 0:
            writer.write_transition(last_frame, first, trans_frames)
            remaining = max(1, n_frames - trans_frames)
        else:
            remaining = n_frames

        cur = first
        for i in range(remaining):
            t_norm = i / max(1, remaining - 1)
            prog = writer.frame_count / max(1, total_target_frames)
            cur = frame_fn(i, t_norm, prog)
            writer.write_rgb(cur)
        last_frame = cur

    print("[TKT-10] Encoding 5 acts to MP4 ...")
    # Act 1: 0:00-0:12
    emit_segment(int(round(dur_act1 * fps)), lambda _i, t, _p: build_title_frame(t))
    # Act 2A: 0:12-0:24
    emit_segment(int(round(dur_act2a * fps)), lambda _i, t, p: render_rack_focus_frame(clip_moto, t, p))
    # Act 2B: 0:24-0:36
    emit_segment(int(round(dur_act2b * fps)), lambda _i, t, p: render_rack_focus_frame(clip_coffee, t, p))
    # Act 3A: 0:36-0:46
    emit_segment(int(round(dur_act3a * fps)), lambda _i, t, p: render_aperture_sweep_frame(bokeh_data, t, p))
    # Act 3B: 0:46-0:56
    emit_segment(int(round(dur_act3b * fps)), lambda _i, t, p: render_bokeh_shapes_frame(bokeh_data, t, p))
    # Act 4A-1: 0:56-1:02 (Uniform Blur vs Proposed)
    emit_segment(
        int(round(dur_act4a_uniform * fps)),
        lambda _i, t, p: render_split_loupe_frame(
            comp_data.uniform_u8,
            comp_data.proposed_u8,
            left_label="UNIFORM BLUR",
            right_label="PROPOSED OCCLUSION-AWARE",
            left_color=C_ROSE,
            right_color=C_EMERALD,
            left_note="Blurs foreground & background equally (destroys subject sharpness)",
            right_note="Preserves razor-sharp in-focus foreground with smooth bokeh",
            edge_center=comp_data.edge_center,
            t_norm=t,
            global_progress=p,
            section_tag="03 · COMPARISON",
            section_title="Baseline vs. Proposed Occlusion-Aware Bokeh",
            scene_header="syn_01_layered_cards · Uniform Blur vs. Proposed Layered Bokeh",
        ),
    )
    # Act 4A-2: 1:02-1:14 (Naive Depth Blur vs Proposed)
    emit_segment(
        int(round(dur_act4a_naive * fps)),
        lambda _i, t, p: render_split_loupe_frame(
            comp_data.naive_u8,
            comp_data.proposed_u8,
            left_label="NAIVE DEPTH BLUR",
            right_label="PROPOSED OCCLUSION-AWARE",
            left_color=C_ROSE,
            right_color=C_EMERALD,
            left_note="Visible color bleeding halo across d=0.92 | d=0.12 edge",
            right_note="Front-to-back occlusion alpha eliminates boundary halo",
            edge_center=comp_data.edge_center,
            t_norm=t,
            global_progress=p,
            section_tag="03 · COMPARISON",
            section_title="Eliminating Boundary Color Bleeding Halos",
            scene_header="syn_01_layered_cards · Naive Depth Blur vs. Proposed Layered Bokeh",
        ),
    )
    # Act 4B: 1:14-1:24 (Guided Filter ON vs OFF)
    emit_segment(int(round(dur_act4b_guided * fps)), lambda _i, t, p: render_guided_ablation_frame(comp_data, t, p))
    # Act 4C: 1:24-1:36 (Hybrid AI Subject Focus Lock)
    emit_segment(int(round(dur_act4c_subject * fps)), lambda _i, t, p: render_subject_lock_frame(subject_data, t, p))
    # Act 5: 1:36-1:52 (Summary & Reproducibility)
    emit_segment(int(round(dur_act5 * fps)), lambda _i, t, p: build_summary_frame(t, p))

    writer.close()
    elapsed = time.perf_counter() - t_start

    # Verify with OpenCV VideoCapture
    stats = verify_video(output_path)
    stats["generation_seconds"] = round(elapsed, 2)
    print(
        f"[TKT-10] Done in {elapsed:.1f}s -> {output_path} | "
        f"{stats['width']}x{stats['height']} @ {stats['fps']:.2f} fps | "
        f"{stats['frame_count']} frames ({stats['duration_s']:.2f}s) | "
        f"{stats['size_mb']:.2f} MB"
    )
    return stats


def verify_video(path: Path) -> dict[str, float | int | str]:
    """Verify readability, resolution, fps, duration, and file size via cv2.VideoCapture."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cv2.VideoCapture failed to open generated video: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first_frame = cap.read()
    cap.release()
    if not ok or first_frame is None:
        raise RuntimeError(f"Could not decode first frame of {path}")
    duration_s = frame_count / fps if fps > 0 else 0.0
    size_bytes = path.stat().st_size
    return {
        "path": str(path),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "duration_s": round(duration_s, 2),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024.0 * 1024.0), 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record Topic 07 Demo.mp4 demonstration video.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "Demo.mp4",
        help="Output MP4 path (default: <repo_root>/Demo.mp4)",
    )
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="Video frame rate (default: 30)")
    parser.add_argument(
        "--no-ffmpeg",
        action="store_true",
        help="Skip optional ffmpeg H.264 transcode and keep raw OpenCV mp4v output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_demo_video(output_path=args.output, fps=args.fps, use_ffmpeg=not args.no_ffmpeg)


if __name__ == "__main__":
    main()
