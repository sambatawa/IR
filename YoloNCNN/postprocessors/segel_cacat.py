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

LABEL = "Segel Cacat_FAIL"

SEAL_ERODE_KSIZE = 5
SEAL_CORE_FLOOR = 0.12
SEAL_MIN_INSIDE_RATIO = 0.35
SEAL_MIN_CLIPPED_AREA = 20.0
SEAL_OPEN_KEEP_RATIO = 0.55

_K_OPEN_5 = get_ellipse_kernel(5)
_K_CLOSE_7 = get_ellipse_kernel(7)
_K_ERODE_9 = get_ellipse_kernel(9)
_K_CLOSE_WIDE = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 5))


def detect_open_seal_gap(
    bgr_image,
    cardboard_boxes,
    cardboard_mask,
    cardboard_hull=None,
    yolo_items=None,
    hsv_items=None,
    min_area=420.0,
    min_confidence=0.40,
    normal_confidence=0.40,
):
    if not cardboard_boxes or cardboard_mask is None or not np.any(cardboard_mask):
        return []

    target_h, target_w = cardboard_mask.shape[:2]
    frame = resize(bgr_image, (target_w, target_h))
    hull = cardboard_hull if (cardboard_hull is not None and np.any(cardboard_hull)) else cardboard_mask
    yolo_list = list(yolo_items or [])
    hsv_list = list(hsv_items or [])
    conf_floor = float(min_confidence) if min_confidence is not None else 0.0
    norm_floor = float(normal_confidence) if normal_confidence is not None else 0.40

    findings = []
    for bx1, by1, bx2, by2 in cardboard_boxes:
        bx1_i, by1_i = max(0, int(bx1)), max(0, int(by1))
        bx2_i, by2_i = min(target_w, int(bx2)), min(target_h, int(by2))
        bw, bh = bx2_i - bx1_i, by2_i - by1_i
        if bw < 80 or bh < 80:
            continue

        box_rect = [bx1_i, by1_i, bx2_i, by2_i]
        if any(it.get("label") == LABEL and overlap_over_small(it["bbox"], box_rect) >= 0.25 for it in yolo_list):
            continue
        has_blue = any(
            it.get("label") == "Kemasan Biru_FAIL"
            and (overlap_over_small(it["bbox"], box_rect) >= 0.15 or overlap_over_small(box_rect, it["bbox"]) >= 0.10)
            for it in (yolo_list + hsv_list)
        )
        has_normal = any(
            it.get("label") == "Normal_PASS"
            and float(it.get("confidence", 0.0)) >= norm_floor
            and overlap_over_small(it["bbox"], box_rect) >= 0.30
            for it in yolo_list
        )
        if has_normal and not has_blue:
            continue

        ry1, ry2 = by1_i, min(target_h, by1_i + int(bh * 0.55))
        cb_roi = cardboard_mask[by1_i:by2_i, bx1_i:bx2_i] > 0
        if ry2 <= ry1 + 18 or int(np.count_nonzero(cb_roi)) < 400:
            continue

        inner_hull = cv2.erode(hull[ry1:ry2, bx1_i:bx2_i], _K_ERODE_9)
        if not np.any(inner_hull):
            continue

        box_bgr = frame[by1_i:by2_i, bx1_i:bx2_i]
        top_h = ry2 - ry1
        box_lab_l = cv2.cvtColor(box_bgr[::2, ::2], cv2.COLOR_BGR2LAB)[:, :, 0]
        box_hsv_v = cv2.cvtColor(box_bgr[::2, ::2], cv2.COLOR_BGR2HSV)[:, :, 2]
        cb_sub = cb_roi[::2, ::2]
        if not np.any(cb_sub):
            continue
        med_L = float(np.median(box_lab_l[cb_sub]))
        med_V = float(np.median(box_hsv_v[cb_sub]))

        top_bgr = box_bgr[:top_h, :]
        L_top = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        V_roi = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
        gray_top = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2GRAY)

        dL = med_L - L_top
        dV = med_V - V_roi
        lap_roi = cv2.Laplacian(gray_top, cv2.CV_32F)

        m1_h = max(1, min(ry2 - ry1, int(bh * 0.48)))
        dark_gap = ((inner_hull[:m1_h, :] > 0) & (dL[:m1_h, :] >= 40.0) & (V_roi[:m1_h, :] <= 96.0)).astype(np.uint8) * 255
        dark_gap = cv2.morphologyEx(cv2.morphologyEx(dark_gap, cv2.MORPH_CLOSE, _K_CLOSE_7), cv2.MORPH_OPEN, _K_OPEN_5)
        cnts, _ = cv2.findContours(dark_gap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        box_found = False

        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < float(min_area):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            rw, rh = cv2.minAreaRect(cnt)[1]
            if (max(rw, rh) / max(1.0, min(rw, rh))) < 1.8 and w < (bw * 0.30):
                continue
            cx_rel = (x + 0.5 * w) / float(max(1, bw))
            if h > int(bh * 0.20) and w < int(h * 0.50) and (cx_rel < 0.22 or cx_rel > 0.78):
                continue

            cm = np.zeros_like(dark_gap)
            cv2.drawContours(cm, [cnt], -1, 255, thickness=cv2.FILLED)
            in_cnt = cm > 0
            mean_dL, mean_V = float(np.mean(dL[:m1_h, :][in_cnt])), float(np.mean(V_roi[:m1_h, :][in_cnt]))
            if mean_dL < 44.0 or mean_V > 90.0:
                continue
            if float(lap_roi[:m1_h, :][in_cnt].var()) > 1600.0:
                continue

            c_score = float(np.clip((mean_dL - 40.0) / 70.0, 0.0, 1.0))
            d_score = float(np.clip((96.0 - mean_V) / 65.0, 0.0, 1.0))
            a_score = float(np.clip((area - float(min_area)) / 3600.0, 0.0, 1.0))
            conf = round(float(np.clip(0.46 + 0.26 * c_score + 0.16 * d_score + 0.10 * a_score, 0.0, 0.98)), 4)
            if conf < conf_floor:
                continue

            polys = contours_to_polygons(cm, offset_x=bx1_i, offset_y=ry1, min_area=float(min_area))
            if not polys:
                continue
            findings.append(make_polygon_detection(LABEL, conf, polys, source="seal_gap", area=float(area)))
            box_found = True

        if not box_found:
            v_ceil = min(160.0, med_V - 20.0)
            cav_gap = ((inner_hull > 0) & (dL >= 20.0) & (dV >= 20.0) & (V_roi <= v_ceil)).astype(np.uint8) * 255
            cav_gap = cv2.morphologyEx(cv2.morphologyEx(cav_gap, cv2.MORPH_CLOSE, _K_CLOSE_WIDE), cv2.MORPH_OPEN, _K_OPEN_5)
            cav_cnts, _ = cv2.findContours(cav_gap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cav_cnts:
                area = cv2.contourArea(cnt)
                if area < 800.0:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                if w < (bw * 0.30) or (float(w) / float(max(1, h))) < 1.30:
                    continue
                cm = np.zeros_like(cav_gap)
                cv2.drawContours(cm, [cnt], -1, 255, thickness=cv2.FILLED)
                in_cnt = cm > 0
                mean_dL = float(np.mean(dL[in_cnt]))
                mean_dV = float(np.mean(dV[in_cnt]))
                lap_var = float(lap_roi[in_cnt].var())
                if mean_dL < 22.0 or mean_dV < 20.0 or lap_var > 580.0:
                    continue

                c_score = float(np.clip((mean_dL - 20.0) / 45.0, 0.0, 1.0))
                w_score = float(np.clip((float(w) / float(bw) - 0.28) / 0.45, 0.0, 1.0))
                a_score = float(np.clip((area - 800.0) / 4200.0, 0.0, 1.0))
                conf = round(float(np.clip(0.56 + 0.16 * c_score + 0.14 * w_score + 0.10 * a_score, 0.0, 0.94)), 4)
                if conf < conf_floor:
                    continue

                polys = contours_to_polygons(cm, offset_x=bx1_i, offset_y=ry1, min_area=600.0)
                if not polys:
                    continue
                findings.append(make_polygon_detection(LABEL, conf, polys, source="seal_cavity", area=float(area)))
    return findings


def postprocess_segel_cacat(
    base_640: np.ndarray,
    raw_yolo_items: list[dict[str, Any]],
    cardboard_boxes: list[list[int]],
    cardboard_mask: np.ndarray,
    cardboard_hull: Optional[np.ndarray],
    clip_mask: np.ndarray,
    context_yolo_items: Optional[list[dict[str, Any]]] = None,
    hsv_items: Optional[list[dict[str, Any]]] = None,
    enable_seal_gap: bool = True,
    min_confidence: float = 0.50,
    normal_confidence: float = 0.70,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    use_hull: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    yolo_refined = (
        clip_box_masks(
            raw_yolo_items,
            clip_mask,
            min_inside_ratio=min(float(min_inside_ratio), SEAL_MIN_INSIDE_RATIO),
            min_clipped_area=min(float(min_clipped_area), SEAL_MIN_CLIPPED_AREA),
            border_dilate_px=border_dilate_px,
            cardboard_hull=cardboard_hull if use_hull else None,
            erode_ksize=SEAL_ERODE_KSIZE,
            core_floor=SEAL_CORE_FLOOR,
            open_keep_ratio=SEAL_OPEN_KEEP_RATIO,
        )
        if (raw_yolo_items and np.any(clip_mask))
        else []
    )

    seal_items: list[dict[str, Any]] = []
    if enable_seal_gap and cardboard_boxes:
        all_yolo_ctx = list(context_yolo_items or []) + list(yolo_refined)
        seal_items = detect_open_seal_gap(
            base_640,
            cardboard_boxes=cardboard_boxes,
            cardboard_mask=cardboard_mask,
            cardboard_hull=cardboard_hull,
            yolo_items=all_yolo_ctx,
            hsv_items=hsv_items,
            min_confidence=min_confidence,
            normal_confidence=normal_confidence,
        )
    return yolo_refined, seal_items

