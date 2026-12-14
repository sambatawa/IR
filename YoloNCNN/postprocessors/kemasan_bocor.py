from typing import Any, Optional

import numpy as np

from YoloNCNN.box_tracker import clip_box_masks
from YoloNCNN.postprocess import overlap_over_small

LABEL = "Kemasan Bocor_FAIL"
LOWER_ZONE_Y_RATIO = 0.48


def _in_lower_box_zone(bbox: list[int], cardboard_boxes: Optional[list[list[int]]]) -> bool:
    """Pastikan deteksi bocor berada di area setengah ke bawah kardus (tolak ikon cetak bagian atas)."""
    if not cardboard_boxes:
        return True
    x1, y1, x2, y2 = bbox
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    best_box = None
    best_ov = 0.0
    for box in cardboard_boxes:
        ov = overlap_over_small(bbox, box)
        if ov > best_ov:
            best_ov = ov
            best_box = box
    if best_box is None:
        for box in cardboard_boxes:
            if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                best_box = box
                break
    if best_box is None:
        return False
    by1, by2 = best_box[1], best_box[3]
    bh = max(1, by2 - by1)
    return cy >= (by1 + bh * LOWER_ZONE_Y_RATIO)


def verify_and_refine_leak_item(
    bgr_640: np.ndarray,
    det: dict[str, Any],
    cardboard_mask: np.ndarray,
    cardboard_hull: Optional[np.ndarray] = None,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    simplify_ratio: float = 0.0014,
    scene_bg_L: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Klip satu deteksi YOLO Kemasan Bocor ke area hull kardus tanpa memodifikasi bentuk mask secara heuristik."""
    if cardboard_mask is None or not np.any(cardboard_mask):
        return None
    clipped = clip_box_masks(
        [det],
        cardboard_mask,
        min_inside_ratio=min_inside_ratio,
        min_clipped_area=min_clipped_area,
        border_dilate_px=border_dilate_px,
        cardboard_hull=cardboard_hull,
    )
    return clipped[0] if clipped else None


def filter_leak_detections(
    bgr_640: np.ndarray,
    detections: list[dict[str, Any]],
    cardboard_mask: np.ndarray,
    cardboard_hull: Optional[np.ndarray] = None,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    simplify_ratio: float = 0.0014,
    cardboard_boxes: Optional[list[list[int]]] = None,
) -> list[dict[str, Any]]:
    """Klip deteksi YOLO Kemasan Bocor ke hull kardus, batasi zona bawah, dan hapus duplikat overlap."""
    if not detections or cardboard_mask is None or not np.any(cardboard_mask):
        return []

    clipped = clip_box_masks(
        detections,
        cardboard_mask,
        min_inside_ratio=min_inside_ratio,
        min_clipped_area=min_clipped_area,
        border_dilate_px=border_dilate_px,
        cardboard_hull=cardboard_hull,
    )
    results: list[dict[str, Any]] = []
    seen_boxes: list[list[int]] = []
    for det in sorted(clipped, key=lambda d: -float(d.get("confidence", 0.0))):
        bbox = det.get("bbox")
        if bbox is None or not _in_lower_box_zone(bbox, cardboard_boxes):
            continue
        if any(overlap_over_small(bbox, sb) >= 0.45 or overlap_over_small(sb, bbox) >= 0.45 for sb in seen_boxes):
            continue
        seen_boxes.append(bbox)
        results.append(det)
    return results


def postprocess_kemasan_bocor(
    base_640: np.ndarray,
    raw_yolo_items: list[dict[str, Any]],
    cardboard_boxes: list[list[int]],
    cardboard_mask: np.ndarray,
    cardboard_hull: Optional[np.ndarray],
    clip_mask: np.ndarray,
    enable_leak_filter: bool = True,
    min_confidence: float = 0.28,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    use_hull: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Postprocessing Kemasan Bocor murni berbasis YOLO + klip hull kardus + filter zona bawah (bebas FP heuristik)."""
    if not raw_yolo_items or clip_mask is None or clip_mask.size == 0 or not np.any(clip_mask):
        return [], []

    hull = cardboard_hull if use_hull else None
    yolo_refined = filter_leak_detections(
        base_640,
        raw_yolo_items,
        clip_mask,
        cardboard_hull=hull,
        min_inside_ratio=min_inside_ratio,
        min_clipped_area=min_clipped_area,
        border_dilate_px=border_dilate_px,
        cardboard_boxes=cardboard_boxes,
    )
    return yolo_refined, []
