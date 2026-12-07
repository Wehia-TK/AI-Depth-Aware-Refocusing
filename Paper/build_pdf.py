"""Build Paper/Paper.pdf from Paper/ieee_paper.html using headless Chrome or Edge.

Verifies the output PDF exists, is non-empty, and has strictly 3 to 4 pages.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
HTML_PATH = PAPER_DIR / "ieee_paper.html"
PDF_PATH = PAPER_DIR / "Paper.pdf"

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


def build_pdf() -> None:
    if not HTML_PATH.is_file():
        raise FileNotFoundError(f"Missing HTML source: {HTML_PATH}")

    browser = find_browser()
    file_url = HTML_PATH.as_uri()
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

    size_kb = PDF_PATH.stat().st_size / 1024.0
    pages = count_pdf_pages(PDF_PATH)
    print(f"Generated: {PDF_PATH} ({size_kb:.1f} KB, {pages} pages)")
    if not (3 <= pages <= 4):
        print(f"WARNING: Expected 3-4 pages, got {pages} pages!", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    build_pdf()
