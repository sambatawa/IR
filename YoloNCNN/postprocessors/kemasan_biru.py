from typing import Any, Optional

import cv2
import numpy as np

from YoloNCNN.box_tracker import clip_box_masks
from YoloNCNN.postprocess import (
    contours_to_polygons,
    get_ellipse_kernel,
    make_polygon_detection,
    overlap_over_small,
    resize,
)

LABEL = "Kemasan Biru_FAIL"
SEAL_ZONE_MAX_Y_RATIO = 0.58
YOLO_SEAL_MAX_Y_RATIO = 0.62

_K_OPEN_5 = get_ellipse_kernel(5)
_K_CLOSE_7 = get_ellipse_kernel(7)


def create_hsv_config(min_area=450, lower_blue=(95, 130, 80), upper_blue=(112, 255, 255)):
    return {
        "lower_blue": np.array(lower_blue, dtype=np.uint8),
        "upper_blue": np.array(upper_blue, dtype=np.uint8),
        "min_area": float(min_area),
        "kernel_open": _K_OPEN_5,
        "kernel_close": _K_CLOSE_7,
    }


def _in_seal_zone(bbox: list[int], cardboard_boxes: list[list[int]], max_y_ratio: float = SEAL_ZONE_MAX_Y_RATIO) -> bool:
    if not cardboard_boxes:
        return True
    dx1, dy1, dx2, dy2 = bbox
    dcx, dcy = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
    owner = max(cardboard_boxes, key=lambda b: overlap_over_small(bbox, b))
    if overlap_over_small(bbox, owner) <= 0.0:
        owner = min(cardboard_boxes, key=lambda b: abs(0.5 * (b[0] + b[2]) - dcx) + abs(0.5 * (b[1] + b[3]) - dcy))
    _, by1, _, by2 = owner
    bh = max(1.0, float(by2 - by1))
    return ((dcy - float(by1)) / bh) <= float(max_y_ratio)


def _compute_blue_score(hsv, mask, contour, config):
    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0:
        return 0.0

    cnt_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(cnt_mask, [contour - np.array([[[x, y]]], dtype=np.int32)], -1, 255, thickness=cv2.FILLED)
    cnt_px = int(np.count_nonzero(cnt_mask))
    if cnt_px <= 0:
        return 0.0

    blue_in_cnt = (cnt_mask > 0) & (mask[y : y + h, x : x + w] > 0)
    blue_cnt = int(np.count_nonzero(blue_in_cnt))
    if blue_cnt <= 0:
        return 0.0

    roi_hsv = hsv[y : y + h, x : x + w]
    low_h, high_h = float(config["lower_blue"][0]), float(config["upper_blue"][0])
    hue_score = max(0.0, 1.0 - 0.65 * abs(float(np.median(roi_hsv[:, :, 0][blue_in_cnt])) - 0.5 * (low_h + high_h)) / max(1.0, 0.5 * (high_h - low_h)))
    low_s = float(config["lower_blue"][1])
    sat_ref = max(low_s + 1.0, min(float(config["upper_blue"][1]), 145.0))
    sat_score = float(np.clip((float(np.median(roi_hsv[:, :, 1][blue_in_cnt])) - low_s) / (sat_ref - low_s), 0.0, 1.0))
    fill_score = float(np.clip(float(blue_cnt) / float(cnt_px), 0.0, 1.0))
    area_score = float(np.clip(((float(blue_cnt) / max(1.0, float(config["min_area"]))) - 0.8) / 2.2, 0.0, 1.0))
    return round(float(np.clip(0.44 + 0.20 * hue_score + 0.19 * sat_score + 0.09 * fill_score + 0.06 * area_score, 0.0, 0.98)), 4)


def detect_blue_hsv(
    bgr_image,
    config,
    roi_boxes=None,
    exclude_boxes=None,
    overlap_dedup_threshold=0.20,
    roi_margin_px=4,
    roi_mask=None,
    min_confidence=0.20,
):
    if roi_mask is not None and isinstance(roi_mask, np.ndarray):
        target_h, target_w = roi_mask.shape[:2]
    else:
        target_h, target_w = bgr_image.shape[:2]
    if target_w <= 0 or target_h <= 0:
        return [], np.zeros((640, 640), dtype=np.uint8)
    if roi_mask is not None and not np.any(roi_mask):
        return [], np.zeros((target_h, target_w), dtype=np.uint8)
    if roi_boxes is not None and len(roi_boxes) == 0 and roi_mask is None:
        return [], np.zeros((target_h, target_w), dtype=np.uint8)

    resized = resize(bgr_image, (target_w, target_h))

    rx1, ry1, rx2, ry2 = 0, 0, target_w, target_h
    if roi_boxes:
        bx1_min = min(int(round(b[0])) for b in roi_boxes)
        by1_min = min(int(round(b[1])) for b in roi_boxes)
        bx2_max = max(int(round(b[2])) for b in roi_boxes)
        by2_max = max(int(round(b[3])) for b in roi_boxes)
        rx1 = max(0, bx1_min - 18)
        ry1 = max(0, by1_min - 114)
        rx2 = min(target_w, bx2_max + 18)
        ry2 = min(target_h, by2_max + 14)
        if rx2 <= rx1 or ry2 <= ry1:
            return [], np.zeros((target_h, target_w), dtype=np.uint8)

    hsv_sub = cv2.cvtColor(resized[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
    raw_blue_sub = cv2.inRange(hsv_sub, config["lower_blue"], config["upper_blue"])
    raw_blue_sub = cv2.morphologyEx(raw_blue_sub, cv2.MORPH_OPEN, config["kernel_open"])
    raw_blue_sub = cv2.morphologyEx(raw_blue_sub, cv2.MORPH_CLOSE, config["kernel_close"])

    if not np.any(raw_blue_sub):
        return [], np.zeros((target_h, target_w), dtype=np.uint8)

    if roi_mask is not None:
        cb_full = roi_mask if roi_mask.shape[:2] == (target_h, target_w) else cv2.resize(roi_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        cb_sub = cb_full[ry1:ry2, rx1:rx2]
        if roi_margin_px > 0:
            cb_sub = cv2.dilate(cb_sub, get_ellipse_kernel((int(roi_margin_px) * 2) + 1))

        reach_sub = np.zeros_like(cb_sub)
        for bx1, by1, bx2, by2 in (roi_boxes or []):
            bh = max(1, int(round(by2)) - int(round(by1)))
            lx1 = max(0, int(round(bx1)) - 14 - rx1)
            ly1 = max(0, int(round(by1)) - 110 - ry1)
            lx2 = min(rx2 - rx1, int(round(bx2)) + 14 - rx1)
            ly2 = min(ry2 - ry1, int(round(by1)) + int(round(bh * SEAL_ZONE_MAX_Y_RATIO)) - ry1)
            if lx2 > lx1 and ly2 > ly1:
                reach_sub[ly1:ly2, lx1:lx2] = 255
        if not roi_boxes:
            reach_sub = cb_sub.copy()
        cand_blue = cv2.bitwise_and(raw_blue_sub, reach_sub)
        n_cc, cc_lbl = cv2.connectedComponents(cand_blue, connectivity=8)
        cc_arr = np.asarray(cc_lbl, dtype=np.int32)
        touching = np.unique(cc_arr[(cand_blue > 0) & (cb_sub > 0)])
        touching = touching[touching > 0]
        if touching.size > 0:
            lut = np.zeros(n_cc, dtype=np.uint8)
            lut[touching] = 255
            mask_sub = np.take(lut, cc_arr)
        else:
            return [], np.zeros((target_h, target_w), dtype=np.uint8)
    else:
        mask_sub = raw_blue_sub

    contours, _ = cv2.findContours(mask_sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    findings = []
    excluded = list(exclude_boxes or [])
    conf_floor = float(min_confidence) if min_confidence is not None else 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < config["min_area"]:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        bbox = [int(x + rx1), int(y + ry1), int(x + w + rx1), int(y + h + ry1)]
        if roi_boxes and not _in_seal_zone(bbox, roi_boxes, max_y_ratio=SEAL_ZONE_MAX_Y_RATIO):
            continue
        if any(overlap_over_small(bbox, eb) >= overlap_dedup_threshold or overlap_over_small(eb, bbox) >= overlap_dedup_threshold for eb in excluded):
            continue
        conf = _compute_blue_score(hsv_sub, mask_sub, cnt, config)
        if conf < conf_floor:
            continue

        cnt_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cnt_mask, [cnt - np.array([[[x, y]]], dtype=np.int32)], -1, 255, thickness=cv2.FILLED)
        polys = contours_to_polygons(cnt_mask, offset_x=x + rx1, offset_y=y + ry1, min_area=config["min_area"])
        if not polys:
            continue
        findings.append(make_polygon_detection(LABEL, conf, polys, source="hsv", area=float(area)))

    full_mask = np.zeros((target_h, target_w), dtype=np.uint8)
    full_mask[ry1:ry2, rx1:rx2] = mask_sub
    return findings, full_mask


def postprocess_kemasan_biru(
    base_640: np.ndarray,
    raw_yolo_items: list[dict[str, Any]],
    cardboard_boxes: list[list[int]],
    cardboard_hull: Optional[np.ndarray],
    clip_mask: np.ndarray,
    hsv_config: Optional[dict[str, Any]] = None,
    enable_hsv: bool = True,
    min_confidence: float = 0.70,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    use_hull: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    yolo_refined = (
        clip_box_masks(
            raw_yolo_items,
            clip_mask,
            min_inside_ratio=min_inside_ratio,
            min_clipped_area=min_clipped_area,
            border_dilate_px=border_dilate_px,
            cardboard_hull=cardboard_hull if use_hull else None,
        )
        if (raw_yolo_items and np.any(clip_mask))
        else []
    )
    if yolo_refined and cardboard_boxes:
        yolo_refined = [it for it in yolo_refined if _in_seal_zone(it["bbox"], cardboard_boxes, max_y_ratio=YOLO_SEAL_MAX_Y_RATIO)]

    hsv_items: list[dict[str, Any]] = []
    if enable_hsv and hsv_config is not None and cardboard_boxes:
        yolo_blue_boxes = [it["bbox"] for it in yolo_refined]
        hsv_items, _ = detect_blue_hsv(
            base_640,
            hsv_config,
            roi_boxes=cardboard_boxes,
            exclude_boxes=yolo_blue_boxes,
            roi_mask=cardboard_hull,
            min_confidence=min_confidence,
        )
    return yolo_refined, hsv_items

