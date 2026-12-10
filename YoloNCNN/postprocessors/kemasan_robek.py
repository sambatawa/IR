from typing import Any, Optional

import numpy as np

from YoloNCNN.box_tracker import clip_box_masks

LABEL = "Kemasan Robek_FAIL"

TEAR_ERODE_KSIZE = 5
TEAR_CORE_FLOOR = 0.12
TEAR_MIN_INSIDE_RATIO = 0.35
TEAR_MIN_CLIPPED_AREA = 20.0
TEAR_OPEN_KEEP_RATIO = 0.55


def postprocess_kemasan_robek(
    raw_yolo_items: list[dict[str, Any]],
    clip_mask: np.ndarray,
    cardboard_hull: Optional[np.ndarray] = None,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    use_hull: bool = True,
) -> list[dict[str, Any]]:
    if not raw_yolo_items or clip_mask is None or not np.any(clip_mask):
        return []
    return clip_box_masks(
        raw_yolo_items,
        clip_mask,
        min_inside_ratio=min(float(min_inside_ratio), TEAR_MIN_INSIDE_RATIO),
        min_clipped_area=min(float(min_clipped_area), TEAR_MIN_CLIPPED_AREA),
        border_dilate_px=border_dilate_px,
        cardboard_hull=cardboard_hull if use_hull else None,
        erode_ksize=TEAR_ERODE_KSIZE,
        core_floor=TEAR_CORE_FLOOR,
        open_keep_ratio=TEAR_OPEN_KEEP_RATIO,
    )

