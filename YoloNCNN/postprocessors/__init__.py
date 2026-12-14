from typing import Any, Callable, Collection, Optional

import numpy as np

from YoloNCNN.box_tracker import clip_box_masks
from YoloNCNN.postprocessors.kemasan_biru import (
    LABEL as BIRU_LABEL,
    create_hsv_config,
    detect_blue_hsv,
    postprocess_kemasan_biru,
)
from YoloNCNN.postprocessors.kemasan_bocor import (
    LABEL as BOCOR_LABEL,
    filter_leak_detections,
    postprocess_kemasan_bocor,
    verify_and_refine_leak_item,
)
from YoloNCNN.postprocessors.kemasan_robek import (
    LABEL as ROBEK_LABEL,
    postprocess_kemasan_robek,
)
from YoloNCNN.postprocessors.segel_cacat import (
    LABEL as SEGEL_LABEL,
    build_box_blue_packaging_mask,
    build_seal_hull,
    detect_open_seal_gap,
    merge_same_area_blue_into_segel,
    postprocess_segel_cacat,
)


def postprocess_by_defect_class(
    base_640: np.ndarray,
    raw_yolo: list[dict[str, Any]],
    cardboard_boxes: list[list[int]],
    cardboard_mask: np.ndarray,
    cardboard_hull: Optional[np.ndarray],
    clip_mask: np.ndarray,
    active_labels: Collection[str],
    threshold_fn: Callable[[str], float],
    hsv_config: Optional[dict[str, Any]] = None,
    enable_hsv: bool = True,
    enable_seal_gap: bool = True,
    enable_leak_filter: bool = True,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    aux_blue_yolo: Optional[list[dict[str, Any]]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    active_set = {str(lbl) for lbl in active_labels}
    use_hull = clip_mask is cardboard_mask

    by_label: dict[str, list[dict[str, Any]]] = {}
    for det in raw_yolo:
        by_label.setdefault(str(det.get("label") or "").strip(), []).append(det)

    refined_yolo: list[dict[str, Any]] = []
    extra_visual_items: list[dict[str, Any]] = []

    raw_biru = by_label.pop(BIRU_LABEL, [])
    if BIRU_LABEL in active_set:
        biru_yolo, biru_hsv = postprocess_kemasan_biru(
            base_640=base_640,
            raw_yolo_items=raw_biru,
            cardboard_boxes=cardboard_boxes,
            cardboard_hull=cardboard_hull,
            clip_mask=clip_mask,
            hsv_config=hsv_config,
            enable_hsv=enable_hsv,
            min_confidence=threshold_fn(BIRU_LABEL),
            min_inside_ratio=min_inside_ratio,
            min_clipped_area=min_clipped_area,
            border_dilate_px=border_dilate_px,
            use_hull=use_hull,
        )
        refined_yolo.extend(biru_yolo)
        extra_visual_items.extend(biru_hsv)
        aux_blue_for_segel = list(biru_yolo) + list(aux_blue_yolo or [])
    else:
        biru_hsv = []
        aux_blue_for_segel = list(raw_biru) + list(aux_blue_yolo or [])

    refined_yolo.extend(
        postprocess_kemasan_robek(
            raw_yolo_items=by_label.pop(ROBEK_LABEL, []),
            clip_mask=clip_mask,
            cardboard_hull=cardboard_hull,
            min_inside_ratio=min_inside_ratio,
            min_clipped_area=min_clipped_area,
            border_dilate_px=border_dilate_px,
            use_hull=use_hull,
            base_640=base_640,
        )
    )

    bocor_yolo, bocor_visual = postprocess_kemasan_bocor(
        base_640=base_640,
        raw_yolo_items=by_label.pop(BOCOR_LABEL, []),
        cardboard_boxes=cardboard_boxes,
        cardboard_mask=cardboard_mask,
        cardboard_hull=cardboard_hull,
        clip_mask=clip_mask,
        enable_leak_filter=enable_leak_filter and (BOCOR_LABEL in active_set),
        min_confidence=threshold_fn(BOCOR_LABEL),
        min_inside_ratio=min_inside_ratio,
        min_clipped_area=min_clipped_area,
        border_dilate_px=border_dilate_px,
        use_hull=use_hull,
    )
    refined_yolo.extend(bocor_yolo)
    extra_visual_items.extend(bocor_visual)

    remaining_raw = [det for items in by_label.values() for det in items if det.get("label") != SEGEL_LABEL]
    if remaining_raw and np.any(clip_mask):
        refined_yolo.extend(
            clip_box_masks(
                remaining_raw,
                clip_mask,
                min_inside_ratio=min_inside_ratio,
                min_clipped_area=min_clipped_area,
                border_dilate_px=border_dilate_px,
                cardboard_hull=cardboard_hull if use_hull else None,
            )
        )

    segel_yolo, segel_extra = postprocess_segel_cacat(
        base_640=base_640,
        raw_yolo_items=by_label.pop(SEGEL_LABEL, []),
        cardboard_boxes=cardboard_boxes,
        cardboard_mask=cardboard_mask,
        cardboard_hull=cardboard_hull,
        clip_mask=clip_mask,
        context_yolo_items=refined_yolo,
        hsv_items=biru_hsv,
        aux_blue_items=aux_blue_for_segel,
        enable_seal_gap=enable_seal_gap and (SEGEL_LABEL in active_set),
        min_confidence=threshold_fn(SEGEL_LABEL),
        normal_confidence=threshold_fn("Normal_PASS"),
        min_inside_ratio=min_inside_ratio,
        min_clipped_area=min_clipped_area,
        border_dilate_px=border_dilate_px,
        use_hull=use_hull,
    )
    refined_yolo.extend(segel_yolo)
    extra_visual_items.extend(segel_extra)

    return refined_yolo, extra_visual_items


__all__ = [
    "BIRU_LABEL",
    "BOCOR_LABEL",
    "ROBEK_LABEL",
    "SEGEL_LABEL",
    "build_box_blue_packaging_mask",
    "build_seal_hull",
    "create_hsv_config",
    "detect_blue_hsv",
    "detect_open_seal_gap",
    "filter_leak_detections",
    "merge_same_area_blue_into_segel",
    "postprocess_by_defect_class",
    "postprocess_kemasan_biru",
    "postprocess_kemasan_bocor",
    "postprocess_kemasan_robek",
    "postprocess_segel_cacat",
    "verify_and_refine_leak_item",
]

