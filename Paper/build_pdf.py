"""Build Paper/Paper.pdf from Paper/ieee_paper.html using headless Chrome or Edge.

Verifies the output PDF exists, is non-empty, and has strictly 3 to 4 pages.

Large photographic PNG figures (> 400 KB) are embedded as quality-92 JPEG copies so the
report stays small; the full-resolution PNGs remain in Results/figures/.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
HTML_PATH = PAPER_DIR / "ieee_paper.html"
PDF_PATH = PAPER_DIR / "Paper.pdf"
PRINT_HTML_PATH = PAPER_DIR / "_print_build.html"
JPEG_MIN_BYTES = 400_000
JPEG_QUALITY = 92

BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def find_browser() -> str:
    for candidate in BROWSER_CANDIDATES:
        if os.path.isfile(candidate):
            return candidate
    for name in ("chrome", "msedge", "chromium", "google-chrome"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError(
        "No Chromium-based browser (Chrome or Edge) found for headless PDF rendering."
    )


def count_pdf_pages(pdf_path: Path) -> int:
    """Count pages in a PDF by inspecting the /Pages dictionary /Count or /Type /Page objects."""
    raw = pdf_path.read_bytes()
    # Chromium Skia PDFs have a root /Type /Pages dictionary with /Count N
    counts = [int(m.group(1)) for m in re.finditer(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", raw, re.DOTALL)]
    if counts:
        return max(counts)
    # Fallback: count individual /Type /Page objects (excluding /Type /Pages)
    pages = re.findall(rb"/Type\s*/Page(?![a-zA-Z])", raw)
    return len(pages)


def png_to_jpeg(src: Path, dst: Path, quality: int = JPEG_QUALITY) -> None:
    """Write `src` PNG as a JPEG, compositing any alpha channel onto white."""
    import cv2  # local import: only needed when building the PDF
    import numpy as np

    img = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not decode {src}")
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[..., 3:4].astype(np.float32) / 255.0
        rgb = img[..., :3].astype(np.float32)
        img = (rgb * alpha + 255.0 * (1.0 - alpha)).round().astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError(f"Could not encode {src} as JPEG")
    buf.tofile(str(dst))


def write_print_html(jpeg_dir: Path) -> Path:
    """Copy the HTML source with large PNG figures swapped for temporary JPEG copies."""
    html = HTML_PATH.read_text(encoding="utf-8")

    def swap(match: re.Match[str]) -> str:
        src = (PAPER_DIR / match.group(1)).resolve()
        if src.suffix.lower() == ".png" and src.is_file() and src.stat().st_size > JPEG_MIN_BYTES:
            dst = jpeg_dir / f"{src.stem}.jpg"
            png_to_jpeg(src, dst)
            return f'src="{dst.as_uri()}"'
        return match.group(0)

    PRINT_HTML_PATH.write_text(re.sub(r'src="([^"]+)"', swap, html), encoding="utf-8")
    return PRINT_HTML_PATH


def build_pdf() -> None:
    if not HTML_PATH.is_file():
        raise FileNotFoundError(f"Missing HTML source: {HTML_PATH}")

    browser = find_browser()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            render_pdf(browser, write_print_html(Path(tmp)).as_uri())
        finally:
            PRINT_HTML_PATH.unlink(missing_ok=True)

    size_kb = PDF_PATH.stat().st_size / 1024.0
    pages = count_pdf_pages(PDF_PATH)
    print(f"Generated: {PDF_PATH} ({size_kb:.1f} KB, {pages} pages)")
    if not (3 <= pages <= 4):
        print(f"WARNING: Expected 3-4 pages, got {pages} pages!", file=sys.stderr)
        sys.exit(2)


def render_pdf(browser: str, file_url: str) -> None:
    """Print `file_url` to PDF_PATH with a headless Chromium browser."""
    cmd = [
        browser,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        file_url,
    ]
    print(f"Rendering {PDF_PATH.name} via {Path(browser).name}...")
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_PATH.is_file():
        raise RuntimeError(
            f"Headless PDF rendering failed (exit {res.returncode}):\n{res.stderr}"
        )


if __name__ == "__main__":
    build_pdf()
