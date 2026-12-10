"""Submission Packager & Compliance Validator (Topic 07 — TKT-12).

Assembles the course-compliant `<StudentID>_<ProjectTitle>.zip` submission
archive matching the exact Section 08 top-level hierarchy:

    <StudentID>_<ProjectTitle>.zip
    ├── Paper.pdf        (copied from Paper/Paper.pdf)
    ├── Source_Code/     (clean source tree, excluding caches & virtual envs)
    ├── README.md
    ├── Assets/
    ├── Results/
    └── Demo.mp4

Usage:
    .\\.venv\\Scripts\\python.exe Source_Code/tools/package_submission.py \\
        --student-id 20260001 --project-title AI_Depth_Refocusing

    .\\.venv\\Scripts\\python.exe Source_Code/tools/package_submission.py \\
        --student-id 20260001 --project-title AI_Depth_Refocusing --dry-run
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".venv",
        "venv",
        ".cache",
        ".mypy_cache",
        ".ruff_cache",
        ".git",
        "node_modules",
        "dist",
        "build",
    }
)

EXCLUDED_FILE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
    }
)

EXCLUDED_FILE_NAMES: frozenset[str] = frozenset(
    {
        ".DS_Store",
        "Thumbs.db",
        "desktop.ini",
    }
)

REQUIRED_TOP_LEVEL: tuple[str, ...] = (
    "Paper.pdf",
    "Source_Code",
    "README.md",
    "Assets",
    "Results",
    "Demo.mp4",
)

MIN_PAPER_PAGES = 3
MAX_PAPER_PAGES = 4

# Upload-size budget: Results/ figures above this size are stored in the archive as
# quality-92 JPEG copies (full-resolution PNGs stay in the repository).
LARGE_FIGURE_BYTES = 1_000_000
FIGURE_JPEG_QUALITY = 92
DEFAULT_MAX_ARCHIVE_MB = 20.0


@dataclass(frozen=True)
class CheckResult:
    """Single compliance check outcome."""

    name: str
    status: str  # "PASS", "WARN", "FAIL"
    detail: str


def sanitize_token(value: str, fallback: str) -> str:
    """Sanitize a CLI token for safe cross-platform archive filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._-")
    return cleaned or fallback


def is_excluded_path(rel_path: Path) -> bool:
    """Return True if a relative path should be excluded from the submission zip."""
    for part in rel_path.parts[:-1]:
        if part in EXCLUDED_DIR_NAMES or part.endswith(".egg-info"):
            return True
    name = rel_path.name
    if name in EXCLUDED_DIR_NAMES or name in EXCLUDED_FILE_NAMES or name.endswith(".egg-info"):
        return True
    if rel_path.suffix.lower() in EXCLUDED_FILE_SUFFIXES:
        return True
    return False


def collect_directory_files(base_dir: Path, archive_prefix: str) -> list[tuple[Path, str]]:
    """Recursively collect clean files under `base_dir` mapped to POSIX archive paths."""
    collected: list[tuple[Path, str]] = []
    if not base_dir.is_dir():
        return collected

    for path in sorted(base_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base_dir)
        if is_excluded_path(rel):
            continue
        arcname = f"{archive_prefix}/{rel.as_posix()}"
        collected.append((path, arcname))
    return collected


def inspect_pdf_page_count(pdf_path: Path) -> tuple[int | None, str]:
    """Inspect PDF page count using pypdf/PyPDF2 if available, else byte-stream heuristics.

    Returns:
        `(page_count, method_note)` where `page_count` is `None` if it could not be
        determined reliably.
    """
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        return None, "file missing or empty"

    # 1. Try pypdf / PyPDF2 if installed in the active environment
    for module_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(module_name)
            reader = mod.PdfReader(str(pdf_path))
            return len(reader.pages), f"{module_name}"
        except Exception:
            continue

    # 2. Pure-Python fallback: inspect uncompressed PDF page tree / page objects
    try:
        raw = pdf_path.read_bytes()
    except OSError as exc:
        return None, f"unreadable ({exc})"

    if not raw.startswith(b"%PDF-"):
        return None, "missing %PDF- header"

    # Match `/Type /Page` (excluding `/Type /Pages`)
    page_objs = re.findall(rb"/Type\s*/Page(?![A-Za-z])", raw)
    if page_objs:
        return len(page_objs), "regex /Type /Page"

    # Fallback to `/Count N` inside a `/Pages` dictionary
    counts = [int(m) for m in re.findall(rb"/Count\s+(\d+)", raw)]
    if counts:
        return max(counts), "regex /Count"

    return None, "compressed object streams (install pypdf for exact count)"


def format_bytes(num_bytes: int) -> str:
    """Format byte size in human-readable units."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def build_manifest(repo_root: Path) -> tuple[list[tuple[Path, str]], list[CheckResult]]:
    """Stage all Section 08 submission entries and run pre-flight compliance checks."""
    checks: list[CheckResult] = []
    entries: list[tuple[Path, str]] = []

    # 1. Paper.pdf (from Paper/Paper.pdf)
    paper_src = repo_root / "Paper" / "Paper.pdf"
    if paper_src.is_file() and paper_src.stat().st_size > 0:
        entries.append((paper_src, "Paper.pdf"))
        checks.append(
            CheckResult(
                "Top-level: Paper.pdf",
                "PASS",
                f"Found Paper/Paper.pdf ({format_bytes(paper_src.stat().st_size)})",
            )
        )
        page_count, method = inspect_pdf_page_count(paper_src)
        if page_count is None:
            checks.append(
                CheckResult(
                    "Paper.pdf page count (3-4 pages)",
                    "WARN",
                    f"Could not determine page count automatically ({method})",
                )
            )
        elif MIN_PAPER_PAGES <= page_count <= MAX_PAPER_PAGES:
            checks.append(
                CheckResult(
                    "Paper.pdf page count (3-4 pages)",
                    "PASS",
                    f"{page_count} pages verified via {method}",
                )
            )
        else:
            checks.append(
                CheckResult(
                    "Paper.pdf page count (3-4 pages)",
                    "FAIL",
                    f"Detected {page_count} pages via {method} (expected {MIN_PAPER_PAGES}-{MAX_PAPER_PAGES})",
                )
            )
    else:
        checks.append(
            CheckResult(
                "Top-level: Paper.pdf",
                "FAIL",
                "Missing or empty Paper/Paper.pdf (compile Paper/main.tex first)",
            )
        )

    # 2. README.md
    readme_src = repo_root / "README.md"
    if readme_src.is_file() and readme_src.stat().st_size > 0:
        entries.append((readme_src, "README.md"))
        checks.append(
            CheckResult(
                "Top-level: README.md",
                "PASS",
                f"Found README.md ({format_bytes(readme_src.stat().st_size)})",
            )
        )
    else:
        checks.append(CheckResult("Top-level: README.md", "FAIL", "Missing or empty README.md"))

    # 3. Demo.mp4
    demo_src = repo_root / "Demo.mp4"
    if demo_src.is_file() and demo_src.stat().st_size > 0:
        demo_size = demo_src.stat().st_size
        entries.append((demo_src, "Demo.mp4"))
        checks.append(
            CheckResult(
                "Top-level: Demo.mp4",
                "PASS",
                f"Found Demo.mp4 ({format_bytes(demo_size)})",
            )
        )
    else:
        checks.append(CheckResult("Top-level: Demo.mp4", "FAIL", "Missing or empty Demo.mp4"))

    # 4-6. Directories: Source_Code/, Assets/, Results/
    for dir_name in ("Source_Code", "Assets", "Results"):
        src_dir = repo_root / dir_name
        files = collect_directory_files(src_dir, dir_name)
        if files:
            total_bytes = sum(p.stat().st_size for p, _ in files)
            entries.extend(files)
            checks.append(
                CheckResult(
                    f"Top-level: {dir_name}/",
                    "PASS",
                    f"{len(files)} clean files staged ({format_bytes(total_bytes)})",
                )
            )
        else:
            checks.append(
                CheckResult(
                    f"Top-level: {dir_name}/",
                    "FAIL",
                    f"Directory {dir_name}/ is missing or contains no files",
                )
            )

    # Verify zero forbidden cache artifacts slipped into staged paths
    bad_staged = [
        arcname
        for _, arcname in entries
        if is_excluded_path(Path(arcname))
    ]
    if bad_staged:
        checks.append(
            CheckResult(
                "Clean source filter",
                "FAIL",
                f"Found {len(bad_staged)} disallowed cache/artifact path(s): {bad_staged[:3]}",
            )
        )
    else:
        checks.append(
            CheckResult(
                "Clean source filter",
                "PASS",
                "Zero __pycache__, .pytest_cache, .venv, .cache, .mypy_cache, or *.pyc files staged",
            )
        )

    return entries, checks


def verify_zip_archive(zip_path: Path) -> list[CheckResult]:
    """Validate written ZIP archive integrity, top-level layout, and cleanliness."""
    checks: list[CheckResult] = []
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        bad_member = zf.testzip()
        if bad_member is None:
            checks.append(
                CheckResult(
                    "ZIP CRC integrity (testzip)",
                    "PASS",
                    f"All {len(zf.infolist())} archive entries passed CRC verification",
                )
            )
        else:
            checks.append(
                CheckResult(
                    "ZIP CRC integrity (testzip)",
                    "FAIL",
                    f"Corrupted archive member detected: {bad_member}",
                )
            )

        infos = zf.infolist()
        top_levels = {info.filename.split("/", 1)[0] for info in infos}
        missing_top = [name for name in REQUIRED_TOP_LEVEL if name not in top_levels]
        unexpected_top = sorted(top_levels - set(REQUIRED_TOP_LEVEL))
        if not missing_top and not unexpected_top:
            checks.append(
                CheckResult(
                    "Section 08 top-level layout",
                    "PASS",
                    "Exact 6 required top-level entries present with no extraneous root items",
                )
            )
        else:
            detail_parts = []
            if missing_top:
                detail_parts.append(f"missing={missing_top}")
            if unexpected_top:
                detail_parts.append(f"unexpected={unexpected_top}")
            checks.append(
                CheckResult(
                    "Section 08 top-level layout",
                    "FAIL",
                    "; ".join(detail_parts),
                )
            )

        # Ensure every required top-level item has non-zero total payload
        empty_sections = []
        for req in REQUIRED_TOP_LEVEL:
            section_bytes = sum(
                info.file_size
                for info in infos
                if info.filename == req or info.filename.startswith(f"{req}/")
            )
            if section_bytes <= 0:
                empty_sections.append(req)
        if empty_sections:
            checks.append(
                CheckResult(
                    "Non-empty deliverables",
                    "FAIL",
                    f"Empty top-level deliverable(s): {empty_sections}",
                )
            )
        else:
            checks.append(
                CheckResult(
                    "Non-empty deliverables",
                    "PASS",
                    f"All 6 top-level deliverables are non-empty (archive size: {format_bytes(zip_path.stat().st_size)})",
                )
            )

        leaked_cache = [
            info.filename for info in infos if is_excluded_path(Path(info.filename))
        ]
        if leaked_cache:
            checks.append(
                CheckResult(
                    "Archive hygiene",
                    "FAIL",
                    f"Found disallowed cache entries inside zip: {leaked_cache[:3]}",
                )
            )
        else:
            checks.append(
                CheckResult(
                    "Archive hygiene",
                    "PASS",
                    "No cache, bytecode, or virtual-environment files inside archive",
                )
            )

    return checks


def archive_readme_text(readme_text: str) -> str:
    """Adapt repository-relative README links to the flat Section 08 archive layout.

    In the repository the report lives at ``Paper/Paper.pdf``; in the archive it is copied
    to the root as ``Paper.pdf``, so links to it must be rewritten to stay valid.
    """
    return readme_text.replace("](Paper/Paper.pdf)", "](Paper.pdf)")


def is_large_figure(src_path: Path, arcname: str) -> bool:
    """Return True for Results/ PNG figures that are re-encoded as JPEG in the archive."""
    return (
        arcname.startswith("Results/figures/")
        and arcname.lower().endswith(".png")
        and src_path.stat().st_size > LARGE_FIGURE_BYTES
    )


def png_to_jpeg_bytes(src_path: Path, quality: int = FIGURE_JPEG_QUALITY) -> bytes:
    """Encode a PNG as JPEG bytes, compositing any alpha channel onto white."""
    import cv2  # local import: the packager only needs OpenCV for large figures
    import numpy as np

    img = cv2.imdecode(np.fromfile(str(src_path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not decode {src_path}")
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[..., 3:4].astype(np.float32) / 255.0
        rgb = img[..., :3].astype(np.float32)
        img = (rgb * alpha + 255.0 * (1.0 - alpha)).round().astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError(f"Could not encode {src_path} as JPEG")
    return buf.tobytes()


def rewrite_figure_links(text: str, converted: list[str]) -> str:
    """Point links at the JPEG copies of figures that were re-encoded for the archive."""
    for name in converted:
        text = text.replace(f"{name}.png", f"{name}.jpg")
    return text


def write_zip_archive(zip_path: Path, entries: list[tuple[Path, str]]) -> None:
    """Write staged `(source_path, arcname)` pairs into a compressed ZIP archive."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    converted = [Path(arc).stem for src, arc in entries if is_large_figure(src, arc)]
    with zipfile.ZipFile(
        zip_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as zf:
        for src_path, arcname in entries:
            if arcname == "README.md":
                text = archive_readme_text(src_path.read_text(encoding="utf-8"))
                zf.writestr(arcname, rewrite_figure_links(text, converted).encode("utf-8"))
            elif arcname == "Results/README.md":
                text = src_path.read_text(encoding="utf-8")
                zf.writestr(arcname, rewrite_figure_links(text, converted).encode("utf-8"))
            elif is_large_figure(src_path, arcname):
                zf.writestr(arcname[: -len(".png")] + ".jpg", png_to_jpeg_bytes(src_path))
            else:
                zf.write(src_path, arcname=arcname)


def check_archive_size(zip_path: Path, max_mb: float) -> CheckResult:
    """Fail when the archive reaches the upload-size limit (in decimal megabytes)."""
    size_mb = zip_path.stat().st_size / 1e6
    if size_mb < max_mb:
        detail = f"{size_mb:.2f} MB < {max_mb:g} MB upload limit"
        return CheckResult("Archive size limit", "PASS", detail)
    detail = f"{size_mb:.2f} MB >= {max_mb:g} MB upload limit"
    return CheckResult("Archive size limit", "FAIL", detail)


def print_report(
    zip_path: Path,
    entries: list[tuple[Path, str]],
    checks: list[CheckResult],
    dry_run: bool,
) -> bool:
    """Print a clean compliance summary and return True if zero FAIL checks occurred."""
    mode = "DRY-RUN" if dry_run else "PACKAGE"
    total_raw_bytes = sum(p.stat().st_size for p, _ in entries if p.is_file())
    print("=" * 76)
    print(f"Topic 07 Submission Packager & Compliance Validator [{mode}]")
    print("=" * 76)
    print(f"Target archive : {zip_path}")
    print(f"Staged files   : {len(entries)} ({format_bytes(total_raw_bytes)} uncompressed)")
    print("-" * 76)

    fail_count = 0
    warn_count = 0
    for check in checks:
        if check.status == "FAIL":
            fail_count += 1
        elif check.status == "WARN":
            warn_count += 1
        print(f"[{check.status:4s}] {check.name:<34s} | {check.detail}")

    print("-" * 76)
    if fail_count == 0:
        verdict = "PASS (with warnings)" if warn_count else "PASS"
        print(f"OVERALL COMPLIANCE: {verdict} ({len(checks)} checks, {warn_count} warnings, 0 failures)")
    else:
        print(f"OVERALL COMPLIANCE: FAIL ({len(checks)} checks, {warn_count} warnings, {fail_count} failures)")
    print("=" * 76)
    return fail_count == 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="package_submission",
        description="Assemble and validate the Topic 07 Section 08 submission ZIP archive.",
    )
    parser.add_argument(
        "--student-id",
        required=True,
        help="Student ID prefix for <StudentID>_<ProjectTitle>.zip.",
    )
    parser.add_argument(
        "--project-title",
        default="AI_Depth_Refocusing",
        help="Project title suffix for <StudentID>_<ProjectTitle>.zip (default: AI_Depth_Refocusing).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dist"),
        help="Output directory for the generated ZIP archive (default: dist).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--max-archive-mb",
        type=float,
        default=DEFAULT_MAX_ARCHIVE_MB,
        help=f"Fail if the ZIP is not smaller than this many MB (default: {DEFAULT_MAX_ARCHIVE_MB:g}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all pre-flight compliance checks without writing the ZIP file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the submission packager CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    student_id = sanitize_token(args.student_id, "StudentID")
    project_title = sanitize_token(args.project_title, "AI_Depth_Refocusing")
    output_dir = args.output_dir if args.output_dir.is_absolute() else (repo_root / args.output_dir)
    zip_path = output_dir / f"{student_id}_{project_title}.zip"

    entries, checks = build_manifest(repo_root)
    preflight_ok = all(c.status != "FAIL" for c in checks)

    if args.dry_run:
        ok = print_report(zip_path, entries, checks, dry_run=True)
        return 0 if ok else 1

    if not preflight_ok:
        print_report(zip_path, entries, checks, dry_run=False)
        print("Aborted ZIP creation because one or more pre-flight checks failed.", file=sys.stderr)
        return 1

    write_zip_archive(zip_path, entries)
    checks.extend(verify_zip_archive(zip_path))
    checks.append(check_archive_size(zip_path, args.max_archive_mb))
    ok = print_report(zip_path, entries, checks, dry_run=False)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
