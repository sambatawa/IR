import math
import cv2
import numpy as np

from YoloNCNN.postprocess import (
    DEFAULT_CLASS_CONF_THRESHOLDS,
    contours_to_polygons,
    edge_distance,
    get_ellipse_kernel,
    make_polygon_detection,
    overlap_over_small,
)

PASS_LABELS = {"Normal_PASS"}
MAX_CAMERA_BOXES = 2

_K3_ELLIPSE = get_ellipse_kernel(3)
_K5_ELLIPSE = get_ellipse_kernel(5)
_K9_ELLIPSE = get_ellipse_kernel(9)
_K11_RECT = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
_K11X13_RECT = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 13))


def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return float(inter) / float(area_a + area_b - inter)


def _box_center(bbox):
    return ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)


def _axis_overlap_ratio(a1, a2, b1, b2):
    inter = max(0, min(a2, b2) - max(a1, b1))
    small = max(1, min(a2 - a1, b2 - b1))
    return float(inter) / float(small)


def _should_merge_adjacent(box_a, box_b, max_gap_px=18.0, frame_size=(640, 640)):
    if edge_distance(box_a, box_b) > max_gap_px:
        return False
    x_ov = _axis_overlap_ratio(box_a[0], box_a[2], box_b[0], box_b[2])
    y_ov = _axis_overlap_ratio(box_a[1], box_a[3], box_b[1], box_b[3])
    if max(x_ov, y_ov) < 0.62:
        return False
    ux1, uy1 = min(box_a[0], box_b[0]), min(box_a[1], box_b[1])
    ux2, uy2 = max(box_a[2], box_b[2]), max(box_a[3], box_b[3])
    uw, uh = max(1, ux2 - ux1), max(1, uy2 - uy1)
    fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
    if (uw * uh) > int(fw * fh * 0.85):
        return False
    if (max(uw, uh) / float(min(uw, uh))) > 2.25:
        return False
    return True


def _merge_boxes(boxes, iou_thresh=0.35, contain_thresh=0.65, frame_size=(640, 640)):
    if len(boxes) <= 1:
        return list(boxes)
    merged = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out, used = [], [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = list(merged[i])
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                other = merged[j]
                if (
                    compute_iou(cur, other) >= iou_thresh
                    or overlap_over_small(cur, other) >= contain_thresh
                    or overlap_over_small(other, cur) >= contain_thresh
                    or _should_merge_adjacent(cur, other, frame_size=frame_size)
                ):
                    cur = [min(cur[0], other[0]), min(cur[1], other[1]), max(cur[2], other[2]), max(cur[3], other[3])]
                    used[j] = True
                    changed = True
            out.append(cur)
        merged = out
    merged.sort(key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))
    return merged


def _skin_pixel_mask(h, a_s, b_s, cr, cb):
    cr_d = cr.astype(np.int16) - 128
    cb_d = np.maximum(np.int16(1), np.int16(128) - cb.astype(np.int16))
    skin_warm = (
        (cr >= 136) & (cr <= 173) & (cb >= 77) & (cb <= 127)
        & (a_s >= 5) & ((h <= 16) | ((b_s - a_s) <= 7))
    )
    skin_pale = (
        (cr >= 136) & (cr <= 173) & (cb >= 111) & (cb <= 127)
        & (a_s >= 2) & (b_s <= 15) & ((cr_d * 100) >= (cb_d * 72))
    )
    return skin_warm | skin_pale


def _build_cardboard_masks(bgr, hsv, lab):
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    a_s = lab[:, :, 1].astype(np.int16) - 128
    b_s = lab[:, :, 2].astype(np.int16) - 128
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]

    not_skin = ~_skin_pixel_mask(h, a_s, b_s, cr, cb)
    not_skin_body = not_skin | (((b_s - a_s) >= 8) & (v >= 115) & (s >= 42) & (a_s <= 3))
    kraft = (
        (h >= 8) & (h <= 31) & (s >= 18) & (s <= 175) & (v >= 32) & (v <= 232)
        & (a_s >= -3) & (a_s <= 9) & (b_s >= 5) & (b_s <= 30) & ((b_s - a_s) >= 4) & not_skin
    ).astype(np.uint8) * 255
    body = (
        (h >= 8) & (h <= 32) & (s >= 16) & (s <= 180) & (v >= 26) & (v <= 234)
        & (a_s >= -3) & (a_s <= 9) & (b_s >= 4) & (b_s <= 31) & ((b_s - a_s) >= 3) & not_skin_body
    ).astype(np.uint8) * 255
    return kraft, body, ycrcb


def expand_box_body(seed_mask, body_closed, work_h, work_w, seed_touches, hsv=None, lab=None):
    sy_s, sx_s = np.nonzero(seed_mask)
    if sx_s.size == 0:
        return seed_mask
    sx1, sx2, sy1, sy2 = int(sx_s.min()), int(sx_s.max()), int(sy_s.min()), int(sy_s.max())
    seed_w, seed_h = max(1, sx2 - sx1 + 1), max(1, sy2 - sy1 + 1)

    pad_up = max(18, int(round(seed_h * 0.58)))
    pad_dn = max(18, int(round(seed_h * 0.65)))
    pad_lr = max(12, int(round(seed_w * 0.32)))

    zone = np.zeros((work_h, work_w), dtype=np.uint8)
    zone[
        max(0, sy1 - pad_up) : min(work_h, sy2 + pad_dn + 1),
        max(0, sx1 - pad_lr) : min(work_w, sx2 + pad_lr + 1),
    ] = 255

    body_in_zone = cv2.bitwise_and(body_closed, zone)
    body_union = cv2.bitwise_or(body_in_zone, seed_mask)
    n_cc, cc_lbl = cv2.connectedComponents(body_union, connectivity=8)
    cc_arr = np.asarray(cc_lbl, dtype=np.int32)
    seed_ids = np.unique(cc_arr[seed_mask > 0])
    seed_ids = seed_ids[seed_ids > 0]
    if seed_ids.size == 0:
        return seed_mask

    lut = np.zeros(n_cc, dtype=np.uint8)
    lut[seed_ids] = 255

    gap_lim = 14
    for cid_i in range(1, n_cc):
        if lut[cid_i] > 0:
            continue
        comp = cc_arr == cid_i
        if int(np.count_nonzero(comp)) < 28:
            continue
        cy_c, cx_c = np.nonzero(comp)
        cx1, cx2, cy1, cy2 = int(cx_c.min()), int(cx_c.max()), int(cy_c.min()), int(cy_c.max())
        x_ov = _axis_overlap_ratio(sx1, sx2 + 1, cx1, cx2 + 1)
        y_ov = _axis_overlap_ratio(sy1, sy2 + 1, cy1, cy2 + 1)
        dx_gap = max(0, max(sx1 - cx2, cx1 - sx2))
        dy_gap = max(0, max(sy1 - cy2, cy1 - sy2))
        if dy_gap <= gap_lim and x_ov >= 0.55 and cx1 >= (sx1 - 10) and cx2 <= (sx2 + 10):
            lut[cid_i] = 255
        elif dx_gap <= gap_lim and y_ov >= 0.55 and cy1 >= (sy1 - 10) and cy2 <= (sy2 + 10):
            lut[cid_i] = 255

    grown = np.take(lut, cc_arr)
    cnts, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return seed_mask

    filled = np.zeros((work_h, work_w), dtype=np.uint8)
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)

    seed_area = max(1, int(np.count_nonzero(seed_mask)))
    grown_area = int(np.count_nonzero(filled))
    if grown_area > int(work_h * work_w * 0.88) or grown_area > int(seed_area * 2.55):
        return seed_mask

    gy, gx = np.nonzero(filled)
    if gx.size == 0:
        return seed_mask
    if (int(gx.max()) - int(gx.min()) + 1) > int(seed_w * 1.65) or (int(gy.max()) - int(gy.min()) + 1) > int(seed_h * 1.95):
        return seed_mask

    grown_touches = int(int(gx.min()) <= 2) + int(int(gy.min()) <= 2) + int(int(gx.max()) >= work_w - 3) + int(int(gy.max()) >= work_h - 3)
    if seed_touches < 3 and grown_touches >= 3:
        return seed_mask

    if hsv is not None and lab is not None:
        gx1, gx2, gy1, gy2 = int(gx.min()), int(gx.max()), int(gy.min()), int(gy.max())
        gh = max(1, gy2 - gy1 + 1)
        ty1 = max(0, gy1 - max(18, int(round(gh * 0.42))))
        ty2 = min(work_h, gy1 + max(18, int(round(gh * 0.25))))
        tx1 = max(0, gx1 - 6)
        tx2 = min(work_w, gx2 + 6)
        if (ty2 - ty1) >= 8 and (tx2 - tx1) >= 12:
            v_c, s_c = hsv[ty1:ty2, tx1:tx2, 2], hsv[ty1:ty2, tx1:tx2, 1]
            a_c = lab[ty1:ty2, tx1:tx2, 1].astype(np.int16) - 128
            b_c = lab[ty1:ty2, tx1:tx2, 2].astype(np.int16) - 128
            flap_raw = ((v_c >= 30) & (v_c <= 118) & (s_c <= 95) & (a_c >= -6) & (a_c <= 10) & (b_c >= -4) & (b_c <= 22)).astype(np.uint8) * 255
            flap_raw = cv2.bitwise_and(flap_raw, cv2.bitwise_not(filled[ty1:ty2, tx1:tx2]))
            flap_cl = cv2.morphologyEx(cv2.morphologyEx(flap_raw, cv2.MORPH_OPEN, _K3_ELLIPSE), cv2.MORPH_CLOSE, _K5_ELLIPSE)
            rim = cv2.dilate(filled[ty1:ty2, tx1:tx2], _K9_ELLIPSE) > 0
            n_f, f_lbl = cv2.connectedComponents(flap_cl, connectivity=8)
            f_arr = np.asarray(f_lbl, dtype=np.int32)
            for fid in range(1, n_f):
                comp = f_arr == fid
                c_area = int(np.count_nonzero(comp))
                if c_area < 30 or c_area > int(grown_area * 0.25) or not np.any(comp & rim):
                    continue
                fy, fx = np.nonzero(comp)
                cy1, cy2 = int(fy.min()) + ty1, int(fy.max()) + ty1
                cx1, cx2 = int(fx.min()) + tx1, int(fx.max()) + tx1
                if cy1 <= 3 or cx1 <= 2 or cx2 >= work_w - 3 or cy1 >= gy1 or (cy2 - cy1) > int(gh * 0.45):
                    continue
                comp_u8 = comp.astype(np.uint8) * 255
                fcnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not fcnts or (float(c_area) / max(1.0, float(cv2.contourArea(cv2.convexHull(fcnts[0]))))) < 0.65:
                    continue
                halo = (cv2.dilate(comp_u8, _K5_ELLIPSE) > 0) & (~comp) & (filled[ty1:ty2, tx1:tx2] == 0)
                if not np.any(halo) or float(np.median(v_c[halo])) < (float(np.median(v_c[comp])) + 30.0):
                    continue
                filled[ty1:ty2, tx1:tx2][comp] = 255
    return filled


def _check_box_color(hsv_roi, lab_roi, ycrcb_roi, cnt_roi, kraft_roi, strict=True):
    cnt_area = int(np.count_nonzero(cnt_roi))
    k_pix = (cnt_roi > 0) & (kraft_roi > 0)
    k_cnt = int(np.count_nonzero(k_pix))
    if cnt_area <= 0 or k_cnt < 24 or (float(k_cnt) / float(cnt_area)) < (0.44 if strict else 0.30):
        return False

    ys, xs = np.nonzero(k_pix)
    step = max(1, len(ys) // 600)
    ys, xs = ys[::step], xs[::step]
    h_m = float(np.median(hsv_roi[ys, xs, 0]))
    s_m = float(np.median(hsv_roi[ys, xs, 1]))
    v_m = float(np.median(hsv_roi[ys, xs, 2]))
    a_m = float(np.median(lab_roi[ys, xs, 1].astype(np.float32) - 128.0))
    b_m = float(np.median(lab_roi[ys, xs, 2].astype(np.float32) - 128.0))

    ay, ax = np.nonzero(cnt_roi > 0)
    step2 = max(1, len(ay) // 600)
    ay, ax = ay[::step2], ax[::step2]
    all_h = hsv_roi[ay, ax, 0]
    all_a_i = lab_roi[ay, ax, 1].astype(np.int16) - 128
    all_b_i = lab_roi[ay, ax, 2].astype(np.int16) - 128
    all_cr = ycrcb_roi[ay, ax, 1]
    all_cb = ycrcb_roi[ay, ax, 2]
    skin_pix = _skin_pixel_mask(all_h, all_a_i, all_b_i, all_cr, all_cb)

    all_a = all_a_i.astype(np.float32)
    all_b = all_b_i.astype(np.float32)
    all_crcb = (all_cr.astype(np.float32) - 128.0) / np.maximum(1.0, 128.0 - all_cb.astype(np.float32))
    if float(np.median(all_b)) <= 15.0 and float(np.percentile(all_crcb, 75)) >= 0.76 and float(np.percentile(all_a, 75)) >= 2.5:
        return False

    h_lo, h_hi = (8.5, 26.5) if strict else (8.0, 28.0)
    s_lo, s_hi = (24.0, 160.0) if strict else (20.0, 170.0)
    v_lo, v_hi = (45.0, 224.0) if strict else (36.0, 232.0)
    a_lo, a_hi = (-2.5, 9.0) if strict else (-3.0, 9.5)
    b_lo, b_hi = (6.5, 26.0) if strict else (5.5, 28.0)
    if not (h_lo <= h_m <= h_hi and s_lo <= s_m <= s_hi and v_lo <= v_m <= v_hi and a_lo <= a_m <= a_hi and b_lo <= b_m <= b_hi):
        return False
    if (b_m - a_m) < (4.0 if strict else 3.0) or (a_m > 1.0 and (b_m / a_m) < (1.35 if strict else 1.25)):
        return False
    return float(np.mean(skin_pix)) <= (0.26 if strict else 0.34)


def _check_box_structure(gray, cnt_mask, cnt, x, y, w, h, touches=0):
    img_h, img_w = gray.shape[:2]
    rx1, ry1 = max(0, x - 2), max(0, y - 2)
    rx2, ry2 = min(img_w, x + w + 2), min(img_h, y + h + 2)
    g_s, m_s = gray[ry1:ry2, rx1:rx2], cnt_mask[ry1:ry2, rx1:rx2]
    in_bool = m_s > 0
    if g_s.size == 0 or int(np.count_nonzero(in_bool)) < 40:
        return False, 0.0, 0

    m_tight = cv2.dilate(m_s, _K5_ELLIPSE)
    lap_var = float(cv2.Laplacian(g_s, cv2.CV_32F)[in_bool].var())
    edges_in = cv2.bitwise_and(cv2.Canny(g_s, 45, 130), m_tight)
    if lap_var < 65.0 or float(np.mean(edges_in[m_tight > 0] > 0)) < 0.028:
        return False, lap_var, 0

    min_len = max(14, int(min(g_s.shape[:2]) * 0.16))
    lines = cv2.HoughLinesP(edges_in, 1, np.pi / 180.0, threshold=20, minLineLength=min_len, maxLineGap=max(4, int(min_len * 0.25)))
    if lines is None or len(lines) < 5:
        return False, lap_var, 0

    total_len, angles = 0.0, []
    for x1l, y1l, x2l, y2l in lines.reshape(-1, 4):
        seg = float(np.hypot(x2l - x1l, y2l - y1l))
        total_len += seg
        angles.append((float(np.degrees(np.arctan2(y2l - y1l, x2l - x1l))) % 180.0, seg))
    angles.sort(key=lambda t: -t[1])
    base_ang = angles[0][0]
    distinct = any(min(abs(a - base_ang), 180.0 - abs(a - base_ang)) >= 18.0 for a, _ in angles[1:])
    if not distinct or (total_len / max(1.0, 2.0 * (g_s.shape[0] + g_s.shape[1]))) < 0.36:
        return False, lap_var, len(angles)

    if touches >= 1 and not (touches == 1 and len(angles) >= 12 and lap_var >= 200.0):
        cnt_local = cnt - np.array([[[x, y]]], dtype=np.int32)
        eps = max(1.0, 0.014 * cv2.arcLength(cnt_local, True))
        approx_cnt = cv2.approxPolyDP(cnt_local, eps, True)
        cnt_edge = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cnt_edge, [approx_cnt], -1, 255, 1)
        c_lines = cv2.HoughLinesP(cnt_edge, 1, np.pi / 180.0, threshold=14, minLineLength=max(12, int(min(h, w) * 0.20)), maxLineGap=4)
        c_len = sum(float(np.hypot(x2l - x1l, y2l - y1l)) for x1l, y1l, x2l, y2l in c_lines.reshape(-1, 4)) if c_lines is not None else 0.0
        if (c_len / max(1.0, cv2.arcLength(approx_cnt, True))) < 0.20:
            return False, lap_var, len(angles)
    return True, lap_var, len(angles)


def _has_box_support(bbox, yolo_items, prev_boxes):
    for item in (yolo_items or []):
        lbl = str(item.get("label") or "")
        min_sup = min(0.40, float(DEFAULT_CLASS_CONF_THRESHOLDS.get(lbl, 0.40)))
        if float(item.get("confidence", 0.0)) >= min_sup:
            yb = [int(v) for v in item["bbox"]]
            if overlap_over_small(yb, bbox) >= 0.45 or overlap_over_small(bbox, yb) >= 0.45:
                return True
    for pb in (prev_boxes or []):
        if compute_iou(bbox, pb) >= 0.28 or overlap_over_small(bbox, pb) >= 0.55 or overlap_over_small(pb, bbox) >= 0.55:
            return True
    return False


def _select_locked_boxes(merged, prev_boxes, box_cap):
    if not merged or box_cap <= 0:
        return []
    locked = [list(pb) for pb in (prev_boxes or [])[:box_cap]]
    if not locked:
        return merged[:box_cap]

    pair_scores = []
    for p_idx, pb in enumerate(locked):
        px, py = _box_center(pb)
        for c_idx, cb in enumerate(merged):
            iou = compute_iou(pb, cb)
            ov = max(overlap_over_small(cb, pb), overlap_over_small(pb, cb))
            cx, cy = _box_center(cb)
            dist = math.hypot(px - cx, py - cy)
            if iou >= 0.05 or ov >= 0.30 or dist <= 165.0:
                pair_scores.append(((iou * 3.0) + ov - (dist / 640.0), p_idx, c_idx))

    pair_scores.sort(key=lambda item: -item[0])
    used_p, used_c = set(), set()
    selected = []
    for _, p_idx, c_idx in pair_scores:
        if p_idx in used_p or c_idx in used_c:
            continue
        used_p.add(p_idx)
        used_c.add(c_idx)
        selected.append(merged[c_idx])

    free_slots = max(0, box_cap - len(locked))
    if free_slots > 0:
        for c_idx, cb in enumerate(merged):
            if c_idx in used_c:
                continue
            selected.append(cb)
            free_slots -= 1
            if free_slots <= 0:
                break
    return selected


def detect_box_masks(frame_640, yolo_items=None, min_area=15000, max_boxes=MAX_CAMERA_BOXES, prev_boxes=None):
    img_h, img_w = frame_640.shape[:2]
    work_w, work_h = min(224, max(160, img_w // 2)), min(224, max(160, img_h // 2))
    sx, sy = float(img_w) / float(work_w), float(img_h) / float(work_h)
    min_work_area = float(min_area) / (sx * sy)
    min_side = 65 if min_area < 12000 else 85

    small = cv2.resize(frame_640, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    kraft_mask, body_raw, ycrcb = _build_cardboard_masks(small, hsv, lab)

    cleaned = cv2.morphologyEx(cv2.morphologyEx(kraft_mask, cv2.MORPH_OPEN, _K3_ELLIPSE), cv2.MORPH_CLOSE, _K11_RECT)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, _K3_ELLIPSE)
    body_closed = None

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    small_mask = np.zeros((work_h, work_w), dtype=np.uint8)
    has_kept = False

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (min_work_area * 0.55):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if (w * sx) < (min_side * 0.80) or (h * sy) < (min_side * 0.80):
            continue

        bbox_640 = [int(round(x * sx)), int(round(y * sy)), min(img_w, int(round((x + w) * sx))), min(img_h, int(round((y + h) * sy)))]
        strict = not _has_box_support(bbox_640, yolo_items, prev_boxes)
        if strict and (area < min_work_area or (w * sx) < min_side or (h * sy) < min_side):
            continue
        if (area / float(work_w * work_h)) > (0.85 if strict else 0.94):
            continue

        solidity = area / max(1.0, cv2.contourArea(cv2.convexHull(cnt)))
        if solidity < (0.48 if strict else 0.36):
            continue
        rw, rh = cv2.minAreaRect(cnt)[1]
        if rw <= 1.0 or rh <= 1.0 or (area / (rw * rh)) < (0.40 if strict else 0.32) or (max(rw, rh) / min(rw, rh)) > (2.8 if strict else 3.2):
            continue

        touches = int(x <= 2) + int(y <= 2) + int(x + w >= work_w - 2) + int(y + h >= work_h - 2)
        if strict and touches >= 3:
            continue

        cnt_mask = np.zeros((work_h, work_w), dtype=np.uint8)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, thickness=cv2.FILLED)
        if not _check_box_color(hsv[y : y + h, x : x + w], lab[y : y + h, x : x + w], ycrcb[y : y + h, x : x + w], cnt_mask[y : y + h, x : x + w], kraft_mask[y : y + h, x : x + w], strict=strict):
            continue
        if strict:
            ok_st, lap_v, n_l = _check_box_structure(gray, cnt_mask, cnt, x, y, w, h, touches=touches)
            if not ok_st or (solidity < 0.56 and (n_l < 6 or lap_v < 85.0)):
                continue

        if body_closed is None:
            b_open = cv2.morphologyEx(body_raw, cv2.MORPH_OPEN, _K3_ELLIPSE)
            body_closed = cv2.morphologyEx(b_open, cv2.MORPH_CLOSE, _K11X13_RECT)
        full_body = expand_box_body(cnt_mask, body_closed, work_h, work_w, touches, hsv=hsv, lab=lab)
        small_mask = cv2.bitwise_or(small_mask, full_body)
        has_kept = True

        gy, gx = np.nonzero(full_body)
        if gx.size > 0:
            full_bbox = [
                max(0, int(round(int(gx.min()) * sx)) - 6),
                max(0, int(round(int(gy.min()) * sy)) - 8),
                min(img_w, int(round((int(gx.max()) + 1) * sx)) + 6),
                min(img_h, int(round((int(gy.max()) + 1) * sy)) + 12),
            ]
        else:
            full_bbox = bbox_640

        candidates.append(full_bbox)

    cardboard_mask = cv2.resize(small_mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST) if has_kept else np.zeros((img_h, img_w), dtype=np.uint8)

    kraft_full = None
    for item in (yolo_items or []):
        if item.get("label") not in PASS_LABELS or float(item.get("confidence", 0.0)) < 0.45:
            continue
        nb = [int(v) for v in item["bbox"]]
        if any(overlap_over_small(nb, cb) >= 0.35 or overlap_over_small(cb, nb) >= 0.35 for cb in candidates):
            continue
        nw, nh = max(0, nb[2] - nb[0]), max(0, nb[3] - nb[1])
        if (nw * nh) < min_area or nw < min_side or nh < min_side:
            continue
        poly_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        polys = item.get("polygons") or ([item["polygon"]] if item.get("polygon") else [])
        valid_polys = [np.array(p, dtype=np.int32) for p in polys if p and len(p) >= 3]
        if valid_polys:
            cv2.fillPoly(poly_mask, valid_polys, 255)
        else:
            poly_mask[max(0, nb[1]) : min(img_h, nb[3]), max(0, nb[0]) : min(img_w, nb[2])] = 255
        p_area = int(np.count_nonzero(poly_mask))
        if p_area < (min_area * 0.5):
            continue
        if kraft_full is None:
            kraft_full = cv2.resize(kraft_mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        if (float(np.count_nonzero((poly_mask > 0) & (kraft_full > 0))) / float(p_area)) >= 0.32:
            candidates.append(nb)
            cardboard_mask = cv2.bitwise_or(cardboard_mask, poly_mask)

    merged = _merge_boxes(candidates, frame_size=(img_w, img_h))
    box_cap = max(1, int(max_boxes)) if max_boxes is not None else len(merged)
    selected = _select_locked_boxes(merged, prev_boxes, box_cap)
    if not selected:
        return [], np.zeros((img_h, img_w), dtype=np.uint8)
    if len(selected) < len(merged):
        cap_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        for bx1, by1, bx2, by2 in selected:
            cap_mask[max(0, by1) : min(img_h, by2), max(0, bx1) : min(img_w, bx2)] = 255
        cardboard_mask = cv2.bitwise_and(cardboard_mask, cap_mask)
    return selected, cardboard_mask


def build_cardboard_hull(cardboard_mask):
    contours, _ = cv2.findContours(cardboard_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_mask = cardboard_mask.copy()
    for cnt in contours:
        if cv2.contourArea(cnt) >= 1500.0:
            cv2.fillPoly(hull_mask, [cv2.convexHull(cnt)], 255)
    return hull_mask


def clip_box_masks(
    detections,
    cardboard_mask,
    min_inside_ratio=0.45,
    min_clipped_area=36.0,
    border_dilate_px=3,
    simplify_ratio=0.0014,
    base_frame=None,
    cardboard_hull=None,
    erode_ksize=9,
    core_floor=0.25,
    open_keep_ratio=0.35,
):
    del base_frame
    if not detections or cardboard_mask is None or not np.any(cardboard_mask):
        return []

    img_h, img_w = cardboard_mask.shape[:2]
    hull_mask = cardboard_hull if (isinstance(cardboard_hull, np.ndarray) and cardboard_hull.shape[:2] == (img_h, img_w) and np.any(cardboard_hull)) else build_cardboard_hull(cardboard_mask)
    allowed_pass, allowed_defect = cardboard_mask, hull_mask
    if border_dilate_px > 0:
        kern = get_ellipse_kernel((int(border_dilate_px) * 2) + 1)
        allowed_pass = cv2.dilate(cardboard_mask, kern)
        allowed_defect = cv2.dilate(hull_mask, kern)

    eroded_hull = cv2.erode(hull_mask, get_ellipse_kernel(int(erode_ksize)))
    if not np.any(eroded_hull):
        eroded_hull = hull_mask

    k3 = _K3_ELLIPSE
    req_inside = float(min_inside_ratio)
    req_area = float(min_clipped_area)
    c_floor = float(core_floor)
    o_keep = float(open_keep_ratio)
    clipped_items = []
    for det in detections:
        label = str(det.get("label") or "").strip()
        is_pass = label in PASS_LABELS
        conf = float(det.get("confidence", 0.0))

        bx1, by1, bx2, by2 = [int(v) for v in det["bbox"]]
        rx1, ry1 = max(0, min(img_w - 1, bx1)), max(0, min(img_h - 1, by1))
        rx2, ry2 = max(rx1 + 1, min(img_w, bx2)), max(ry1 + 1, min(img_h, by2))
        if (rx2 - rx1) <= 1 or (ry2 - ry1) <= 1:
            continue

        polys = det.get("polygons") or ([det["polygon"]] if det.get("polygon") else [])
        valid_polys = [p for p in polys if p and len(p) >= 3]
        det_roi = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
        if valid_polys:
            offset = np.array([[rx1, ry1]], dtype=np.int32)
            cv2.fillPoly(det_roi, [np.array(p, dtype=np.int32) - offset for p in valid_polys], 255)
        else:
            det_roi[:, :] = 255

        det_area = int(np.count_nonzero(det_roi))
        if det_area < 16:
            continue

        allowed_roi = (allowed_pass if is_pass else allowed_defect)[ry1:ry2, rx1:rx2]
        inter_roi = cv2.bitwise_and(det_roi, allowed_roi)
        inter_area = int(np.count_nonzero(inter_roi))
        if inter_area < req_area or (float(inter_area) / float(det_area)) < req_inside:
            continue

        if (not is_pass) and conf < 0.70:
            core_area = int(np.count_nonzero(cv2.bitwise_and(det_roi, eroded_hull[ry1:ry2, rx1:rx2])))
            if (float(core_area) / float(det_area)) < c_floor:
                continue

        closed_roi = cv2.morphologyEx(inter_roi, cv2.MORPH_CLOSE, k3)
        opened_roi = cv2.morphologyEx(closed_roi, cv2.MORPH_OPEN, k3)
        c_nz = int(np.count_nonzero(closed_roi))
        cleaned = opened_roi if (c_nz > 0 and int(np.count_nonzero(opened_roi)) >= int(c_nz * o_keep)) else closed_roi
        if int(np.count_nonzero(cleaned)) < req_area:
            cleaned = inter_roi

        new_polys = contours_to_polygons(cleaned, offset_x=rx1, offset_y=ry1, min_area=req_area, simplify_ratio=simplify_ratio)
        if not new_polys:
            continue
        clipped_items.append(make_polygon_detection(label, conf, new_polys, base=det))
    return clipped_items


def create_box_tracker(
    source_fps=30.0,
    exit_timeout_sec=0.85,
    min_seen_frames=3,
    max_match_distance=280.0,
    defect_margin_px=0.0,
    miss_hold_sec=0.45,
    max_boxes=MAX_CAMERA_BOXES,
):
    exit_gap = max(4, int(round(source_fps * exit_timeout_sec)))
    return {
        "next_key": 1,
        "active": {},
        "exit_frame_gap": exit_gap,
        "miss_hold_frames": max(3, min(exit_gap - 1, int(round(source_fps * miss_hold_sec)))),
        "min_seen_frames": max(1, int(min_seen_frames)),
        "max_match_distance": float(max_match_distance),
        "defect_margin_px": float(defect_margin_px),
        "max_boxes": max(1, int(max_boxes)),
    }


def smooth_box_bbox(prev_box, new_box, track=None, frame_size=(640, 640)):
    fw, fh = max(2, int(frame_size[0])), max(2, int(frame_size[1]))
    max_x_edge, max_y_edge = float(fw - 2), float(fh - 2)
    px1, py1, px2, py2 = [float(v) for v in prev_box]
    nx1, ny1, nx2, ny2 = [float(v) for v in new_box]
    dx1, dy1, dx2, dy2 = nx1 - px1, ny1 - py1, nx2 - px2, ny2 - py2

    pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
    ncx, ncy = (nx1 + nx2) * 0.5, (ny1 + ny2) * 0.5
    pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
    nw, nh = max(1.0, nx2 - nx1), max(1.0, ny2 - ny1)
    prev_area, new_area = pw * ph, nw * nh

    center_shift = math.hypot(ncx - pcx, ncy - pcy)
    max_edge_delta = max(abs(dx1), abs(dy1), abs(dx2), abs(dy2))

    if dx1 * dx2 > 0.0:
        trans_x = min(abs(dx1), abs(dx2))
    elif new_area >= (prev_area * 0.72) and (
        (px1 <= 2.0 and nx1 <= 2.0 and abs(dx2) >= 8.0)
        or (px2 >= max_x_edge and nx2 >= max_x_edge and abs(dx1) >= 8.0)
    ):
        trans_x = abs(dx2) if (px1 <= 2.0 and nx1 <= 2.0) else abs(dx1)
    else:
        trans_x = 0.0

    if dy1 * dy2 > 0.0:
        trans_y = min(abs(dy1), abs(dy2))
    elif new_area >= (prev_area * 0.72) and (
        (py1 <= 2.0 and ny1 <= 2.0 and abs(dy2) >= 8.0)
        or (py2 >= max_y_edge and ny2 >= max_y_edge and abs(dy1) >= 8.0)
    ):
        trans_y = abs(dy2) if (py1 <= 2.0 and ny1 <= 2.0) else abs(dy1)
    else:
        trans_y = 0.0
    true_trans = math.hypot(trans_x, trans_y)

    if max_edge_delta <= 4.5 and center_shift <= 3.0:
        if track is not None:
            track["shrink_streak"] = 0
        return [int(round(px1)), int(round(py1)), int(round(px2)), int(round(py2))]

    border_pinned_slide = (
        (px2 >= max_x_edge and nx2 >= max_x_edge and dx1 >= 14.0)
        or (px1 <= 2.0 and nx1 <= 2.0 and dx2 <= -14.0)
        or (py2 >= max_y_edge and ny2 >= max_y_edge and dy1 >= 14.0)
        or (py1 <= 2.0 and ny1 <= 2.0 and dy2 <= -14.0)
    )
    contained_ratio = overlap_over_small([int(nx1), int(ny1), int(nx2), int(ny2)], [int(px1), int(py1), int(px2), int(py2)])
    is_shrinking_fragment = (new_area < (prev_area * 0.85)) and (contained_ratio >= 0.70) and (true_trans < 8.0)
    if is_shrinking_fragment:
        streak = int(track.get("shrink_streak", 0)) + 1 if track is not None else 1
        if track is not None:
            track["shrink_streak"] = streak
        hold_limit = 2 if border_pinned_slide else 12
        alpha = (0.04 if border_pinned_slide else 0.02) if streak <= hold_limit else (0.50 if border_pinned_slide else 0.10)
        x1 = px1 + alpha * dx1
        y1 = py1 + alpha * dy1
        x2 = px2 + alpha * dx2
        y2 = py2 + alpha * dy2
    else:
        if track is not None:
            track["shrink_streak"] = 0

        is_forward_zoom = (
            (dx1 <= -6.0 and dx2 >= 6.0)
            or (dy1 <= -6.0 and dy2 >= 6.0)
            or (new_area >= (prev_area * 1.18) and max(abs(dx1), abs(dx2), abs(dy1), abs(dy2)) >= 10.0)
        )

        if true_trans >= 8.0:
            pa = 0.78 if true_trans >= 22.0 else 0.55
            sa = 0.55 if is_forward_zoom else (0.28 if new_area >= prev_area else 0.08)
            cx = (1.0 - pa) * pcx + pa * ncx
            cy = (1.0 - pa) * pcy + pa * ncy
            w = (1.0 - sa) * pw + sa * nw
            h = (1.0 - sa) * ph + sa * nh
            x1, y1, x2, y2 = cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h
        else:
            if is_forward_zoom:
                exp_a, shr_a = 0.65, 0.20
            elif max_edge_delta <= 14.0 and center_shift <= 6.5:
                exp_a, shr_a = 0.10, 0.04
            else:
                exp_a, shr_a = (0.34 if (new_area <= prev_area * 2.2) else 0.45), 0.06
            x1 = px1 + (exp_a if dx1 < 0 else shr_a) * dx1
            y1 = py1 + (exp_a if dy1 < 0 else shr_a) * dy1
            x2 = px2 + (exp_a if dx2 > 0 else shr_a) * dx2
            y2 = py2 + (exp_a if dy2 > 0 else shr_a) * dy2

    ix1, iy1 = max(0, min(fw - 1, int(round(x1)))), max(0, min(fh - 1, int(round(y1))))
    return [ix1, iy1, max(ix1 + 1, min(fw, int(round(x2)))), max(iy1 + 1, min(fh, int(round(y2))))]


def assign_owner_track(bbox, active_tracks, margin_px=55.0):
    best_tid, best_ov = None, 0.0
    for tid, tr in active_tracks.items():
        ov = overlap_over_small(bbox, tr["bbox"])
        if ov > best_ov:
            best_ov, best_tid = ov, tid
    if best_tid is not None and best_ov >= 0.15:
        return best_tid

    nearest_tid, best_d = None, float(margin_px) + 1.0
    for tid, tr in active_tracks.items():
        d = edge_distance(bbox, tr["bbox"])
        if d < best_d:
            best_d, nearest_tid = d, tid
    return nearest_tid


def _is_confirmed(tr, min_seen):
    return int(tr.get("seen_frames", 0)) >= int(min_seen)


def commit_visible_track_status(tracker, visible_tracks, items, min_visible_ticks=2):
    if not visible_tracks or not items:
        return
    margin_px = float(tracker.get("defect_margin_px", 0.0))
    eligible = {
        int(tr["track_key"]): tr
        for tr in visible_tracks
        if int(tr.get("visible_ticks", 0)) >= int(min_visible_ticks)
    }
    if not eligible:
        return
    for item in items:
        lbl = str(item.get("label") or "").strip()
        if not lbl or lbl in PASS_LABELS:
            continue
        owner = assign_owner_track([int(v) for v in item["bbox"]], eligible, margin_px)
        if owner is None:
            continue
        tr = eligible[owner]
        tr["defects"].add(lbl)
        tr["status"] = "FAIL"
        tr["defect_locked"] = True


def update_box_tracker(tracker, frame_640, video_frame_idx, yolo_items, hsv_items, candidate_boxes=None, defer_status=False):
    frame_h, frame_w = frame_640.shape[:2]
    frame_size = (frame_w, frame_h)
    max_boxes = max(1, int(tracker.get("max_boxes", MAX_CAMERA_BOXES)))
    min_seen = tracker["min_seen_frames"]
    exit_gap = tracker["exit_frame_gap"]
    miss_hold = tracker.get("miss_hold_frames", 12)

    for tid in list(tracker["active"].keys()):
        tr = tracker["active"][tid]
        gap = max(0, video_frame_idx - tr["last_frame"])
        if gap >= exit_gap or ((not _is_confirmed(tr, min_seen)) and gap > 5):
            tracker["active"].pop(tid, None)

    prev_active_boxes = [list(tr["bbox"]) for tr in tracker["active"].values()][:max_boxes]
    if candidate_boxes is None:
        candidate_boxes, _ = detect_box_masks(frame_640, yolo_items=yolo_items, max_boxes=max_boxes, prev_boxes=prev_active_boxes)
    else:
        candidate_boxes = _select_locked_boxes(_merge_boxes(candidate_boxes, frame_size=frame_size), prev_active_boxes, max_boxes)

    pair_scores = []
    for tid, tr in tracker["active"].items():
        gap = max(1, video_frame_idx - tr["last_frame"])
        allowed_d = tracker["max_match_distance"] + min(180.0, gap * 8.0)
        tx, ty = _box_center(tr["bbox"])
        for c_idx, cb in enumerate(candidate_boxes):
            iou = compute_iou(tr["bbox"], cb)
            cx, cy = _box_center(cb)
            dist = math.hypot(tx - cx, ty - cy)
            if iou >= 0.03 or dist <= allowed_d:
                pair_scores.append(((iou * 2.5) - (dist / 640.0), tid, c_idx))

    pair_scores.sort(key=lambda item: -item[0])
    matched_tracks, matched_cands = set(), set()
    for _, tid, c_idx in pair_scores:
        if tid in matched_tracks or c_idx in matched_cands:
            continue
        matched_tracks.add(tid)
        matched_cands.add(c_idx)
        tr = tracker["active"][tid]
        old_b = tr["bbox"]
        pcx, pcy = _box_center(old_b)
        pw, ph = max(1.0, float(old_b[2] - old_b[0])), max(1.0, float(old_b[3] - old_b[1]))
        tr["bbox"] = smooth_box_bbox(old_b, candidate_boxes[c_idx], track=tr, frame_size=frame_size)
        ncx, ncy = _box_center(tr["bbox"])
        nw, nh = max(1.0, float(tr["bbox"][2] - tr["bbox"][0])), max(1.0, float(tr["bbox"][3] - tr["bbox"][1]))
        tr["shift"] = (ncx - pcx, ncy - pcy)
        tr["scale"] = (max(0.70, min(1.45, nw / pw)), max(0.70, min(1.45, nh / ph)))
        tr["prev_center"] = (pcx, pcy)
        tr["last_frame"] = video_frame_idx
        tr["seen_frames"] += 1

    for tid, tr in tracker["active"].items():
        if tid not in matched_tracks:
            tr["shift"] = (0.0, 0.0)
            tr["scale"] = (1.0, 1.0)
            tr["prev_center"] = _box_center(tr["bbox"])

    for c_idx, cb in enumerate(candidate_boxes):
        if c_idx in matched_cands or len(tracker["active"]) >= max_boxes:
            continue
        tk = tracker["next_key"]
        tracker["next_key"] += 1
        tracker["active"][tk] = {
            "track_key": tk,
            "bbox": list(cb),
            "shift": (0.0, 0.0),
            "scale": (1.0, 1.0),
            "prev_center": _box_center(cb),
            "shrink_streak": 0,
            "first_frame": video_frame_idx,
            "last_frame": video_frame_idx,
            "seen_frames": 1,
            "visible_ticks": 0,
            "status": "PASS",
            "defects": set(),
            "defect_locked": False,
        }
        matched_tracks.add(tk)

    visible_tracks = []
    for tid in sorted(tracker["active"].keys()):
        tr = tracker["active"][tid]
        if not _is_confirmed(tr, min_seen):
            continue
        bx1, by1, bx2, by2 = tr["bbox"]
        near_border = (bx1 <= 3) or (by1 <= 3) or (bx2 >= frame_w - 3) or (by2 >= frame_h - 3)
        exiting_edge = near_border and ((bx2 - bx1) < int(frame_w * 0.32) or (by2 - by1) < int(frame_h * 0.32))
        eff_hold = min(miss_hold, 3) if exiting_edge else miss_hold
        if tid in matched_tracks or (video_frame_idx - tr["last_frame"]) <= eff_hold:
            tr["visible_ticks"] = int(tr.get("visible_ticks", 0)) + 1
            visible_tracks.append(tr)

    visible_tracks = visible_tracks[:max_boxes]

    if not defer_status:
        commit_visible_track_status(tracker, visible_tracks, list(yolo_items) + list(hsv_items), min_visible_ticks=1)

    return visible_tracks


def get_banner_status(visible_tracks):
    if not visible_tracks:
        return ""
    if any(tr.get("status") in ("FAIL", "REJECT") or tr.get("defect_locked") for tr in visible_tracks):
        return "FAIL"
    return "PASS"

