from typing import Any, Optional

import cv2
import numpy as np

from YoloNCNN.box_tracker import build_cardboard_hull, clip_box_masks
from YoloNCNN.postprocess import (
    contours_to_polygons,
    get_detection_polygons,
    get_ellipse_kernel,
    make_polygon_detection,
    overlap_over_small,
    resize,
)

LABEL = "Segel Cacat_FAIL"
BLUE_LABEL = "Kemasan Biru_FAIL"

SEAL_ERODE_KSIZE = 5
SEAL_CORE_FLOOR = 0.12
SEAL_MIN_INSIDE_RATIO = 0.35
SEAL_MIN_CLIPPED_AREA = 20.0
SEAL_OPEN_KEEP_RATIO = 0.55

_K_OPEN_5 = get_ellipse_kernel(5)
_K_OPEN_7 = get_ellipse_kernel(7)
_K_CLOSE_7 = get_ellipse_kernel(7)
_K_CLOSE_9 = get_ellipse_kernel(9)
_K_CLOSE_11 = get_ellipse_kernel(11)
_K_ERODE_9 = get_ellipse_kernel(9)
_K_TOUCH_CB = get_ellipse_kernel(11)
_K_NEAR_SEAL = get_ellipse_kernel(25)


def build_box_blue_packaging_mask(
    bgr_image: np.ndarray,
    cardboard_boxes: list[list[int]],
    cardboard_mask: np.ndarray,
    blue_items: Optional[list[dict[str, Any]]] = None,
) -> np.ndarray:
    target_h, target_w = cardboard_mask.shape[:2] if (cardboard_mask is not None and cardboard_mask.ndim >= 2) else bgr_image.shape[:2]
    if target_h <= 0 or target_w <= 0:
        return np.zeros((640, 640), dtype=np.uint8)

    frame = resize(bgr_image, (target_w, target_h))
    box_zone = np.zeros((target_h, target_w), dtype=np.uint8)
    if cardboard_boxes:
        for bx1, by1, bx2, by2 in cardboard_boxes:
            x1 = max(0, int(bx1) - 10)
            y1 = max(0, int(by1) - 32)
            x2 = min(target_w, int(bx2) + 10)
            y2 = min(target_h, int(by2) + 8)
            if x2 > x1 and y2 > y1:
                box_zone[y1:y2, x1:x2] = 255
    elif cardboard_mask is not None and np.any(cardboard_mask):
        box_zone = cv2.dilate(cardboard_mask, _K_NEAR_SEAL)

    item_blue = np.zeros((target_h, target_w), dtype=np.uint8)
    for it in (blue_items or []):
        if str(it.get("label") or "").strip() != BLUE_LABEL:
            continue
        polys = get_detection_polygons(it)
        if polys:
            cv2.fillPoly(item_blue, [np.array(p, dtype=np.int32) for p in polys], 255)
        elif "bbox" in it:
            x1, y1, x2, y2 = [int(v) for v in it["bbox"]]
            item_blue[max(0, y1) : min(target_h, y2), max(0, x1) : min(target_w, x2)] = 255
    if np.any(box_zone):
        item_blue = cv2.bitwise_and(item_blue, box_zone)

    solid_blue = np.zeros((target_h, target_w), dtype=np.uint8)
    if np.any(box_zone):
        ys, xs = np.nonzero(box_zone)
        rx1, ry1, rx2, ry2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        sub_bgr = frame[ry1:ry2, rx1:rx2]
        hsv = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2HSV)
        lab_b = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2LAB)[:, :, 2]
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        raw_b = (
            (box_zone[ry1:ry2, rx1:rx2] > 0)
            & (H >= 96)
            & (H <= 114)
            & (S >= 90)
            & (V >= 42)
            & (lab_b <= 116)
        ).astype(np.uint8) * 255
        opened = cv2.morphologyEx(raw_b, cv2.MORPH_OPEN, _K_OPEN_7)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _K_CLOSE_9)
        if np.any(closed):
            has_cb = cardboard_mask is not None and np.any(cardboard_mask)
            cb_touch = (
                cv2.dilate(cardboard_mask[ry1:ry2, rx1:rx2], _K_TOUCH_CB) > 0
                if has_cb
                else np.ones(closed.shape, dtype=bool)
            )
            ib_sub = item_blue[ry1:ry2, rx1:rx2] > 0
            n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
            cc_arr = np.asarray(cc_lbl, dtype=np.int32)
            keep = np.zeros(n_cc, dtype=np.uint8)
            for cid in range(1, n_cc):
                if int(stats[cid, cv2.CC_STAT_AREA]) < 450:
                    continue
                comp = cc_arr == cid
                if np.any(comp & cb_touch) or np.any(comp & ib_sub):
                    keep[cid] = 255
            solid_blue[ry1:ry2, rx1:rx2] = np.take(keep, cc_arr)

    blue_mask = cv2.bitwise_or(item_blue, solid_blue)
    if np.any(blue_mask):
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, _K_CLOSE_9)
    return blue_mask


def build_seal_hull(
    cardboard_mask: np.ndarray,
    cardboard_hull: Optional[np.ndarray],
    blue_mask: Optional[np.ndarray],
) -> np.ndarray:
    base_hull = (
        cardboard_hull
        if (cardboard_hull is not None and np.any(cardboard_hull))
        else (build_cardboard_hull(cardboard_mask) if np.any(cardboard_mask) else cardboard_mask)
    )
    if blue_mask is None or not np.any(blue_mask):
        return base_hull
    if cardboard_mask is not None and np.any(cardboard_mask):
        return cv2.bitwise_or(base_hull, build_cardboard_hull(cv2.bitwise_or(cardboard_mask, blue_mask)))
    return cv2.bitwise_or(base_hull, blue_mask)


def merge_same_area_blue_into_segel(
    segel_items: list[dict[str, Any]],
    blue_mask: Optional[np.ndarray],
    seal_hull: Optional[np.ndarray],
    cardboard_boxes: Optional[list[list[int]]] = None,
    border_dilate_px: int = 3,
) -> list[dict[str, Any]]:
    if not segel_items or blue_mask is None or not np.any(blue_mask):
        return segel_items

    h, w = blue_mask.shape[:2]
    allowed = None
    if seal_hull is not None and np.any(seal_hull):
        allowed = (
            cv2.dilate(seal_hull, get_ellipse_kernel((int(border_dilate_px) * 2) + 1))
            if border_dilate_px > 0
            else seal_hull
        )

    n_b, b_lbl = cv2.connectedComponents(blue_mask, connectivity=8)
    if n_b <= 1:
        return segel_items
    b_arr = np.asarray(b_lbl, dtype=np.int32)

    item_masks: list[tuple[np.ndarray, Optional[np.ndarray]]] = []
    item_blue_ids: list[set[int]] = []
    boxes = list(cardboard_boxes or [])
    for det in segel_items:
        m = np.zeros((h, w), dtype=np.uint8)
        polys = get_detection_polygons(det)
        if polys:
            cv2.fillPoly(m, [np.array(p, dtype=np.int32) for p in polys], 255)
        else:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            m[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 255

        reach = cv2.dilate(m, _K_NEAR_SEAL)
        owner_gate = None
        if boxes:
            best_box, best_ov = None, 0.0
            for cb in boxes:
                ov = overlap_over_small(det["bbox"], cb)
                if ov > best_ov:
                    best_ov, best_box = ov, cb
            if best_box is not None and best_ov >= 0.12:
                owner_gate = np.zeros((h, w), dtype=np.uint8)
                bx1, by1, bx2, by2 = [int(v) for v in best_box]
                owner_gate[max(0, by1 - 32) : min(h, by2 + 10), max(0, bx1 - 12) : min(w, bx2 + 12)] = 255
                reach = cv2.bitwise_and(reach, owner_gate)

        touched = {int(v) for v in np.unique(b_arr[reach > 0]) if int(v) > 0}
        item_masks.append((m, owner_gate))
        item_blue_ids.append(touched)

    n_items = len(segel_items)
    visited = [False] * n_items
    merged_out: list[dict[str, Any]] = []

    for i in range(n_items):
        if visited[i]:
            continue
        visited[i] = True
        if not item_blue_ids[i]:
            merged_out.append(segel_items[i])
            continue

        group_idx = [i]
        group_bids = set(item_blue_ids[i])
        changed = True
        while changed:
            changed = False
            for j in range(n_items):
                if not visited[j] and item_blue_ids[j] and (group_bids & item_blue_ids[j]):
                    visited[j] = True
                    group_idx.append(j)
                    group_bids |= item_blue_ids[j]
                    changed = True

        union_m = np.zeros((h, w), dtype=np.uint8)
        union_gate = np.zeros((h, w), dtype=np.uint8)
        has_gate = False
        for idx in group_idx:
            m_i, gate_i = item_masks[idx]
            union_m = cv2.bitwise_or(union_m, m_i)
            if gate_i is not None:
                union_gate = cv2.bitwise_or(union_gate, gate_i)
                has_gate = True

        lut = np.zeros(n_b, dtype=np.uint8)
        for bid in group_bids:
            lut[bid] = 255
        matched_blue = np.take(lut, b_arr)
        if has_gate:
            matched_blue = cv2.bitwise_and(matched_blue, union_gate)

        combined = cv2.morphologyEx(cv2.bitwise_or(union_m, matched_blue), cv2.MORPH_CLOSE, _K_CLOSE_11)
        ext_cnts, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(combined)
        if ext_cnts:
            cv2.drawContours(filled, ext_cnts, -1, 255, thickness=cv2.FILLED)
        if allowed is not None:
            filled = cv2.bitwise_and(filled, allowed)

        polys = contours_to_polygons(
            filled,
            min_area=SEAL_MIN_CLIPPED_AREA,
            simplify_ratio=0.0014,
            sub_min_ratio=0.5,
        )
        if not polys:
            for idx in group_idx:
                merged_out.append(segel_items[idx])
            continue

        best_base = max((segel_items[idx] for idx in group_idx), key=lambda d: float(d.get("confidence", 0.0)))
        merged_out.append(make_polygon_detection(LABEL, float(best_base.get("confidence", 0.0)), polys, base=best_base))

    return merged_out


def detect_open_seal_gap(
    bgr_image,
    cardboard_boxes,
    cardboard_mask,
    cardboard_hull=None,
    yolo_items=None,
    hsv_items=None,
    blue_mask=None,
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
    has_bmask = isinstance(blue_mask, np.ndarray) and blue_mask.shape[:2] == (target_h, target_w) and np.any(blue_mask)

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
        top_blue_px = (
            int(np.count_nonzero(blue_mask[max(0, by1_i - 16) : min(target_h, by1_i + int(bh * 0.60)), bx1_i:bx2_i]))
            if (has_bmask and blue_mask is not None)
            else 0
        )
        has_blue = (top_blue_px >= 240) or any(
            it.get("label") == BLUE_LABEL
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

        ry1, ry2 = by1_i, min(target_h, by1_i + int(bh * 0.45))
        cb_roi = cardboard_mask[by1_i:by2_i, bx1_i:bx2_i] > 0
        if ry2 <= ry1 + 18 or int(np.count_nonzero(cb_roi)) < 400:
            continue

        inner_hull = cv2.erode(hull[ry1:ry2, bx1_i:bx2_i], _K_ERODE_9)
        if not np.any(inner_hull):
            continue

        box_bgr = frame[by1_i:by2_i, bx1_i:bx2_i]
        top_h = ry2 - ry1
        box_lab_l = cv2.cvtColor(box_bgr[::2, ::2], cv2.COLOR_BGR2LAB)[:, :, 0]
        cb_sub = cb_roi[::2, ::2]
        if not np.any(cb_sub):
            continue
        med_L = float(np.median(box_lab_l[cb_sub]))

        top_bgr = box_bgr[:top_h, :]
        L_top = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        hsv_top = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        S_roi, V_roi = hsv_top[:, :, 1], hsv_top[:, :, 2]
        gray_top = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2GRAY)

        dL = med_L - L_top
        lap_roi = cv2.Laplacian(gray_top, cv2.CV_32F)

        # Hanya deteksi celah segel terbuka yang benar-benar gelap & akromatik (bukan logo, lakban, atau bayangan tipis)
        dark_gap = (
            (inner_hull > 0)
            & (dL >= 44.0)
            & (V_roi <= 84.0)
            & ((S_roi <= 90.0) | (V_roi <= 45.0))
        ).astype(np.uint8) * 255
        dark_gap = cv2.morphologyEx(cv2.morphologyEx(dark_gap, cv2.MORPH_CLOSE, _K_CLOSE_7), cv2.MORPH_OPEN, _K_OPEN_5)
        cnts, _ = cv2.findContours(dark_gap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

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
            mean_dL = float(np.mean(dL[in_cnt]))
            mean_V = float(np.mean(V_roi[in_cnt]))
            mean_S = float(np.mean(S_roi[in_cnt]))
            if mean_dL < 48.0 or mean_V > 78.0 or mean_S > 75.0:
                continue
            if float(lap_roi[in_cnt].var()) > 1600.0:
                continue

            c_score = float(np.clip((mean_dL - 44.0) / 66.0, 0.0, 1.0))
            d_score = float(np.clip((84.0 - mean_V) / 55.0, 0.0, 1.0))
            a_score = float(np.clip((area - float(min_area)) / 3600.0, 0.0, 1.0))
            conf = round(float(np.clip(0.46 + 0.26 * c_score + 0.16 * d_score + 0.10 * a_score, 0.0, 0.98)), 4)
            if conf < conf_floor:
                continue

            polys = contours_to_polygons(cm, offset_x=bx1_i, offset_y=ry1, min_area=float(min_area))
            if not polys:
                continue
            findings.append(make_polygon_detection(LABEL, conf, polys, source="seal_gap", area=float(area)))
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
    aux_blue_items: Optional[list[dict[str, Any]]] = None,
    enable_seal_gap: bool = True,
    min_confidence: float = 0.50,
    normal_confidence: float = 0.70,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    use_hull: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not raw_yolo_items and not (enable_seal_gap and cardboard_boxes):
        return [], []

    blue_sources = list(hsv_items or []) + list(aux_blue_items or []) + [
        it for it in (context_yolo_items or []) if it.get("label") == BLUE_LABEL
    ]
    blue_mask = build_box_blue_packaging_mask(
        base_640,
        cardboard_boxes=cardboard_boxes,
        cardboard_mask=cardboard_mask,
        blue_items=blue_sources,
    )
    has_blue_mask = bool(np.any(blue_mask))
    seal_hull = build_seal_hull(cardboard_mask, cardboard_hull, blue_mask) if use_hull else None
    eff_clip_mask = cv2.bitwise_or(clip_mask, blue_mask) if (has_blue_mask and np.any(clip_mask)) else clip_mask

    yolo_refined = (
        clip_box_masks(
            raw_yolo_items,
            eff_clip_mask,
            min_inside_ratio=min(float(min_inside_ratio), SEAL_MIN_INSIDE_RATIO),
            min_clipped_area=min(float(min_clipped_area), SEAL_MIN_CLIPPED_AREA),
            border_dilate_px=border_dilate_px,
            cardboard_hull=seal_hull if use_hull else None,
            erode_ksize=SEAL_ERODE_KSIZE,
            core_floor=SEAL_CORE_FLOOR,
            open_keep_ratio=SEAL_OPEN_KEEP_RATIO,
        )
        if (raw_yolo_items and np.any(eff_clip_mask))
        else []
    )
    if yolo_refined and has_blue_mask:
        yolo_refined = merge_same_area_blue_into_segel(
            yolo_refined,
            blue_mask=blue_mask,
            seal_hull=seal_hull if use_hull else eff_clip_mask,
            cardboard_boxes=cardboard_boxes,
            border_dilate_px=border_dilate_px,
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
            hsv_items=blue_sources,
            blue_mask=blue_mask,
            min_confidence=min_confidence,
            normal_confidence=normal_confidence,
        )
        if seal_items and has_blue_mask:
            seal_items = merge_same_area_blue_into_segel(
                seal_items,
                blue_mask=blue_mask,
                seal_hull=seal_hull if use_hull else eff_clip_mask,
                cardboard_boxes=cardboard_boxes,
                border_dilate_px=border_dilate_px,
            )
    return yolo_refined, seal_items

