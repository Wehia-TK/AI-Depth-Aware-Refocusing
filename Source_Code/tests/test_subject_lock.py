"""Unit tests for AI Subject-Aware Focus Lock, silhouette matting, and held-object merging."""

from __future__ import annotations

import cv2
import numpy as np

from refocus.depth import MockDepthEstimator
from refocus.optics import (
    MaskRCNNSubjectSegmenter,
    MockSubjectSegmenter,
    SubjectInstance,
    SubjectSegmentationResult,
    SubjectSegmenter,
    ThinLensCoCEngine,
    apply_subject_focus_lock,
    refine_subject_matte,
    select_subject_at_point,
)
from refocus.pipeline import RefocusPipeline
from refocus.types import DepthResult, FocusParams


def test_subject_segmenter_protocol_conformance() -> None:
    assert isinstance(MaskRCNNSubjectSegmenter(), SubjectSegmenter)
    assert isinstance(MockSubjectSegmenter(), SubjectSegmenter)


def test_select_subject_merges_held_phone_and_excludes_other_person() -> None:
    h, w = 120, 160
    depth = np.full((h, w), 0.15, dtype=np.float32)

    # Person A on the right (d = 0.85) holding a phone (d = 0.88)
    mask_a = np.zeros((h, w), dtype=np.float32)
    mask_a[20:110, 95:145] = 0.95
    depth[20:110, 95:145] = 0.85

    mask_phone = np.zeros((h, w), dtype=np.float32)
    mask_phone[48:64, 112:126] = 0.90
    depth[48:64, 112:126] = 0.88

    # Person B on the left (d = 0.45)
    mask_b = np.zeros((h, w), dtype=np.float32)
    mask_b[30:110, 15:60] = 0.95
    depth[30:110, 15:60] = 0.45

    seg = SubjectSegmentationResult(
        instances=[
            SubjectInstance("person", 0.99, mask_a, (95, 20, 145, 110)),
            SubjectInstance("cell phone", 0.85, mask_phone, (112, 48, 126, 64)),
            SubjectInstance("person", 0.97, mask_b, (15, 30, 60, 110)),
        ],
        model_name="mock",
        inference_ms=0.1,
    )

    # Clicking right on the phone should lock onto Person A + phone, NOT Person B
    picked = select_subject_at_point(seg, x=118, y=55, depth_map=depth)
    assert picked is not None
    combined, label = picked
    assert label == "person"
    assert float(combined[55, 118]) > 0.85  # phone included
    assert float(combined[100, 120]) > 0.85  # Person A's feet included
    assert float(combined[70, 35]) < 0.05  # Person B excluded

    # Clicking background wall returns None
    assert select_subject_at_point(seg, x=75, y=10, depth_map=depth) is None


def test_refine_subject_matte_snaps_blurry_mask_to_rgb_silhouette(
    synthetic_step_scene: tuple[np.ndarray, np.ndarray],
) -> None:
    rgb, depth = synthetic_step_scene
    gt_mask = (depth > 0.5).astype(np.float32)
    coarse_mask = cv2.GaussianBlur(gt_mask, (0, 0), sigmaX=6.0)

    refined = refine_subject_matte(rgb, coarse_mask, depth_map=depth, radius=6, eps=1e-4)

    coarse_mae = float(np.mean(np.abs(coarse_mask - gt_mask)))
    refined_mae = float(np.mean(np.abs(refined - gt_mask)))
    assert refined_mae < coarse_mae * 0.65, (
        f"Expected RGB-guided matting to sharpen mask (coarse={coarse_mae:.4f}, refined={refined_mae:.4f})"
    )


def test_subject_lock_keeps_leaning_person_sharp_head_to_toe() -> None:
    h, w = 128, 160
    # Leaning person spans depth 0.72 (head) -> 0.84 (torso) -> 0.95 (feet)
    depth = np.full((h, w), 0.15, dtype=np.float32)
    person_mask = np.zeros((h, w), dtype=np.float32)
    person_mask[16:116, 90:136] = 1.0
    body_ramp = np.linspace(0.72, 0.95, 100, dtype=np.float32)[:, None]
    depth[16:116, 90:136] = body_ramp

    # Second person farther away at d = 0.40
    depth[24:112, 16:56] = 0.40

    params = FocusParams(
        focus_depth=0.84,
        aperture=1.4,
        max_blur_radius=20.0,
        focal_range=0.05,
        subject_lock=True,
    )
    engine = ThinLensCoCEngine()
    d_eff, coc_locked, d_anchor = apply_subject_focus_lock(depth, person_mask, params, engine)

    assert 0.78 <= d_anchor <= 0.89
    # Head, torso, AND feet of locked person must all have exact CoC == 0.0
    assert float(np.max(np.abs(coc_locked[16:116, 90:136]))) == 0.0
    assert float(np.max(np.abs(d_eff[16:116, 90:136] - d_anchor))) < 1e-5
    # Other person at d=0.40 must still be blurred (negative background CoC)
    assert float(np.mean(coc_locked[40:90, 25:45])) < -6.0


def test_pipeline_subject_lock_end_to_end(
    synthetic_step_scene: tuple[np.ndarray, np.ndarray],
) -> None:
    rgb, depth = synthetic_step_scene
    # Give foreground box a strong internal depth ramp (0.70 top -> 0.98 bottom)
    ramped_depth = depth.copy()
    ramped_depth[32:96, 48:112] = np.linspace(0.70, 0.98, 64, dtype=np.float32)[:, None]

    fg_mask = (depth > 0.5).astype(np.float32)
    inst = SubjectInstance("person", 0.98, fg_mask, (48, 32, 112, 96))
    pipe = RefocusPipeline(
        depth_estimator=MockDepthEstimator(),
        subject_segmenter=MockSubjectSegmenter([inst]),
    )
    depth_res = DepthResult(
        raw_depth=ramped_depth,
        refined_depth=ramped_depth,
        model_name="mock",
        device="cpu",
        inference_ms=0.5,
    )
    params = FocusParams(
        focus_point=(80, 64),
        aperture=1.4,
        max_blur_radius=18.0,
        focal_range=0.04,
        subject_lock=True,
        method="occlusion_layered",
    )

    out = pipe.refocus(rgb, params, depth_result=depth_res)
    assert out.metadata["subject_locked"] is True
    assert out.metadata["locked_subject_label"] == "person"
    # Both top ("head") and bottom ("feet") of locked subject remain razor-sharp
    top_err = float(np.mean(np.abs(out.image_rgb[36:46, 56:104] - rgb[36:46, 56:104])))
    bot_err = float(np.mean(np.abs(out.image_rgb[82:92, 56:104] - rgb[82:92, 56:104])))
    assert top_err < 0.015, f"Top of locked subject blurred (err={top_err:.4f})"
    assert bot_err < 0.015, f"Bottom of locked subject blurred (err={bot_err:.4f})"


def test_subject_hole_punch_blurs_background_through_enclosed_gap(
    synthetic_step_scene: tuple[np.ndarray, np.ndarray],
) -> None:
    """Enclosed distant background gap inside a solid Mask R-CNN polygon must be punched out."""
    rgb, depth = synthetic_step_scene
    # Punch a 16x16 distant-background hole (like gap between handlebars/forks) in depth & RGB
    rgb_gap = rgb.copy()
    depth_gap = depth.copy()
    rgb_gap[56:72, 72:88] = np.array([0.12, 0.45, 0.80], dtype=np.float32)
    depth_gap[56:72, 72:88] = 0.15  # distant background visible through the subject

    # Solid Mask R-CNN polygon fills the gap with 1.0!
    solid_mask = (depth > 0.5).astype(np.float32)
    alpha = refine_subject_matte(rgb_gap, solid_mask, depth_map=depth_gap, radius=6, eps=1e-4)

    # Gap center must be punched out (< 0.1) while surrounding subject ring stays locked (> 0.9)
    assert float(np.mean(alpha[60:68, 76:84])) < 0.10, "Background gap inside polygon was not punched out"
    assert float(np.mean(alpha[36:46, 56:104])) > 0.90, "Subject body outside gap lost lock"


def test_select_subject_picks_cup_over_full_frame_dining_table() -> None:
    """Clicking a cup on a dining table must lock `cup`, never the 95%-frame `dining table`."""
    h, w = 100, 120
    depth = np.full((h, w), 0.35, dtype=np.float32)
    mask_table = np.ones((h, w), dtype=np.float32) * 0.95
    mask_cup = np.zeros((h, w), dtype=np.float32)
    mask_cup[30:70, 40:80] = 0.98
    depth[30:70, 40:80] = 0.90

    seg = SubjectSegmentationResult(
        instances=[
            SubjectInstance("dining table", 0.97, mask_table, (0, 0, 120, 100)),
            SubjectInstance("cup", 0.99, mask_cup, (40, 30, 80, 70)),
        ],
        model_name="mock",
        inference_ms=0.1,
    )
    picked = select_subject_at_point(seg, x=60, y=50, depth_map=depth)
    assert picked is not None
    _, label = picked
    assert label == "cup"

    # Clicking the empty table background should not lock a 95%-frame dining table
    assert select_subject_at_point(seg, x=10, y=10, depth_map=depth) is None


def test_refine_subject_matte_excludes_closer_foreground_occluder_with_anchor_depth() -> None:
    """A closer foreground railing crossing in front of a background person must be punched out."""
    h, w = 128, 128
    rgb = np.full((h, w, 3), 0.75, dtype=np.float32)
    depth = np.full((h, w), 0.20, dtype=np.float32)
    # Closer white staircase rim across bottom half of the person's bounding box
    rgb[76:108, 32:96] = np.array([0.92, 0.92, 0.90], dtype=np.float32)
    depth[76:108, 32:96] = 0.65
    # Background person head/torso in upper half
    rgb[28:76, 40:88] = np.array([0.20, 0.22, 0.26], dtype=np.float32)
    depth[28:76, 40:88] = 0.20

    # Polluted raw mask covers both the background person AND the closer railing
    raw_mask = np.zeros((h, w), dtype=np.float32)
    raw_mask[28:108, 36:92] = 0.95

    alpha = refine_subject_matte(rgb, raw_mask, depth_map=depth, anchor_depth=0.20, radius=4, eps=1e-4)
    # Person head/torso stays locked while closer railing (d=0.65) is punched out
    assert float(np.mean(alpha[36:68, 48:80])) > 0.85
    assert float(np.mean(alpha[84:102, 48:80])) < 0.15


