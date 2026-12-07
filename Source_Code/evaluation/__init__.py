"""Quantitative evaluation metrics, benchmark harness, and IEEE figure generators (TKT-07)."""

from __future__ import annotations

from evaluation.benchmark import (
    DEFAULT_METHODS,
    METHOD_DISPLAY_NAMES,
    aggregate_reports_by_method,
    format_latex_table,
    format_markdown_table,
    load_dataset_index,
    run_benchmark_suite,
    run_guided_filter_ablation,
    run_runtime_benchmark,
    save_metrics_csv,
)
from evaluation.metrics import (
    compute_blur_depth_correlation,
    compute_boundary_bleeding_index,
    compute_focus_quality,
    compute_full_reference_quality,
    compute_halo_gradient_error,
    evaluate_refocus,
)
from evaluation.plotting import (
    generate_ablation_and_metrics_charts,
    generate_boundary_crop_figure,
    generate_comparison_figure,
    generate_focus_sweep_figure,
)

__all__ = [
    # metrics
    "compute_boundary_bleeding_index",
    "compute_halo_gradient_error",
    "compute_focus_quality",
    "compute_blur_depth_correlation",
    "compute_full_reference_quality",
    "evaluate_refocus",
    # benchmark
    "DEFAULT_METHODS",
    "METHOD_DISPLAY_NAMES",
    "load_dataset_index",
    "run_benchmark_suite",
    "run_guided_filter_ablation",
    "run_runtime_benchmark",
    "aggregate_reports_by_method",
    "save_metrics_csv",
    "format_markdown_table",
    "format_latex_table",
    # plotting
    "generate_comparison_figure",
    "generate_boundary_crop_figure",
    "generate_focus_sweep_figure",
    "generate_ablation_and_metrics_charts",
]
