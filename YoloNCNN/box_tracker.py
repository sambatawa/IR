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
_WORK_SIZE = (224, 224)

_K3_ELLIPSE = get_ellipse_kernel(3)
_K5_ELLIPSE = get_ellipse_kernel(5)
_K11_RECT = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
_K11X13_RECT = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 13))
_K_FLAP_RIM = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 29))
_LK_PARAMS = {
    "winSize": (17, 17),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 10, 0.04),
}


def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    if inter <= 0:
        return 0.0
    return float(inter) / float(max(1, (ax2 - ax1) * (ay2 - ay1)) + max(1, (bx2 - bx1) * (by2 - by1)) - inter)


def _box_center(bbox):
    return ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)


def _axis_overlap_ratio(a1, a2, b1, b2):
    return float(max(0, min(a2, b2) - max(a1, b1))) / float(max(1, min(a2 - a1, b2 - b1)))


def _clamp_box(x1, y1, x2, y2, fw, fh):
    ix1, iy1 = max(0, min(fw - 1, int(round(x1)))), max(0, min(fh - 1, int(round(y1))))
    return [ix1, iy1, max(ix1 + 1, min(fw, int(round(x2)))), max(iy1 + 1, min(fh, int(round(y2))))]


def _fill_item_mask(item, shape, offset=(0, 0)):
    h, w = shape[:2]
    ox, oy = int(offset[0]), int(offset[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    polys = item.get("polygons") or ([item["polygon"]] if item.get("polygon") else [])
    valid = [np.array(p, dtype=np.int32) - np.array([[ox, oy]], dtype=np.int32) for p in polys if p and len(p) >= 3]
    if valid:
        cv2.fillPoly(mask, valid, 255)
    elif "bbox" in item:
        bx1, by1, bx2, by2 = [int(v) for v in item["bbox"]]
        mask[max(0, by1 - oy) : min(h, by2 - oy), max(0, bx1 - ox) : min(w, bx2 - ox)] = 255
    return mask


def _match_greedy(pair_scores):
    pair_scores.sort(key=lambda item: -item[0])
    used_l, used_r, matched = set(), set(), []
    for _, lid, rid in pair_scores:
        if lid not in used_l and rid not in used_r:
            used_l.add(lid)
            used_r.add(rid)
            matched.append((lid, rid))
    return matched, used_l, used_r


def _merge_boxes(boxes, iou_thresh=0.30, contain_thresh=0.60, frame_size=(640, 640)):
    if len(boxes) <= 1:
        return [list(b) for b in boxes]
    fw, fh = max(1, int(frame_size[0])), max(1, int(frame_size[1]))
    merged, changed = [list(b) for b in boxes], True
    while changed:
        changed, out, used = False, [], [False] * len(merged)
        for i, cur in enumerate(merged):
            if used[i]:
                continue
            cur, used[i] = list(cur), True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                other = merged[j]
                ux1, uy1 = min(cur[0], other[0]), min(cur[1], other[1])
                ux2, uy2 = max(cur[2], other[2]), max(cur[3], other[3])
                uw, uh = max(1, ux2 - ux1), max(1, uy2 - uy1)
                adj = (
                    edge_distance(cur, other) <= 22.0
                    and max(_axis_overlap_ratio(cur[0], cur[2], other[0], other[2]), _axis_overlap_ratio(cur[1], cur[3], other[1], other[3])) >= 0.55
                    and (uw * uh) <= int(fw * fh * 0.88)
                    and (max(uw, uh) / float(min(uw, uh))) <= 2.4
                )
                if adj or compute_iou(cur, other) >= iou_thresh or overlap_over_small(cur, other) >= contain_thresh or overlap_over_small(other, cur) >= contain_thresh:
                    cur, used[j], changed = [ux1, uy1, ux2, uy2], True, True
            out.append(cur)
        merged = out
    merged.sort(key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))
    return merged


def _skin_pixel_mask(h, a_s, b_s, cr, cb):
    cr_d, cb_d = cr.astype(np.int16) - 128, np.maximum(np.int16(1), np.int16(128) - cb.astype(np.int16))
    warm = (cr >= 136) & (cr <= 173) & (cb >= 77) & (cb <= 127) & (a_s >= 5) & ((h <= 16) | (h >= 170) | ((b_s - a_s) <= 7))
    pale = (cr >= 135) & (cr <= 173) & (cb >= 108) & (cb <= 127) & (a_s >= 3) & (b_s <= 16) & ((h <= 17) | (h >= 170)) & ((b_s - a_s) <= 8) & ((cr_d * 100) >= (cb_d * 68))
    return warm | pale


def _kraft_color_mask(hsv, lab, mode="seed", exclude=None):
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    a_s, b_s = lab[:, :, 1].astype(np.int16) - 128, lab[:, :, 2].astype(np.int16) - 128
    # (h_lo, h_hi, s_lo, s_hi, v_lo, v_hi, a_lo, a_hi, b_lo, b_hi, ba_min)
    cfg = {
        "seed": (8, 31, 18, 175, 32, 232, -3, 9, 5, 30, 4),
        "body": (8, 32, 15, 185, 26, 240, -3, 9, 4, 32, 3),
        "flap": (7, 36, 10, 175, 55, 245, -4, 9, 2, 32, 2),
    }[mode]
    m = (h >= cfg[0]) & (h <= cfg[1]) & (s >= cfg[2]) & (s <= cfg[3]) & (v >= cfg[4]) & (v <= cfg[5]) & (a_s >= cfg[6]) & (a_s <= cfg[7]) & (b_s >= cfg[8]) & (b_s <= cfg[9]) & ((b_s - a_s) >= cfg[10])
    if exclude is not None:
        m &= ~exclude
    return m.astype(np.uint8) * 255


def _trim_border_limbs(mask_u8, gray):
    """Potong lengan/tangan halus dari tepi kiri/kanan frame tanpa memotong kardus."""
    ys, xs = np.nonzero(mask_u8)
    _, work_w = mask_u8.shape[:2]
    if xs.size < 400 or int(ys.min()) <= 3:
        return mask_u8
    x1, x2 = int(xs.min()), int(xs.max())
    bw = x2 - x1 + 1
    out = mask_u8.copy()
    col_h = np.count_nonzero(out > 0, axis=0)
    peak_h = int(col_h[x1 : x2 + 1].max())
    if bw < 40 or peak_h < 35:
        return mask_u8
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))

    for is_left in (True, False):
        if (is_left and x1 > 2) or ((not is_left) and x2 < work_w - 3):
            continue
        narrow = int(col_h[min(work_w - 1, x1 + 1) if is_left else max(0, x2 - 1)]) < int(peak_h * 0.48)
        cols = range(0, min(work_w, x1 + int(bw * 0.38))) if is_left else range(work_w - 1, max(-1, x2 - int(bw * 0.38)), -1)
        cut = 0 if is_left else work_w
        for cx in cols:
            c_pix = out[:, cx] > 0
            ch = int(np.count_nonzero(c_pix))
            if ch == 0:
                cut = cx + 1 if is_left else cx
                continue
            c_tex = float(np.mean(lap[c_pix, cx]))
            near = (cx < x1 + int(bw * 0.25)) if is_left else (cx > x2 - int(bw * 0.25))
            if ch < int(peak_h * 0.44) or (ch < int(peak_h * 0.56) and c_tex < 5.5) or (narrow and near and ch < int(peak_h * 0.66) and c_tex < 22.0):
                cut = cx + 1 if is_left else cx
            else:
                break
        if is_left and cut >= 6 and (x2 - cut + 1) >= 35:
            out[:, :cut] = 0
        elif (not is_left) and (work_w - cut) >= 6 and (cut - x1) >= 35:
            out[:, cut:] = 0
    return out if int(np.count_nonzero(out)) >= int(xs.size * 0.55) else mask_u8


def expand_box_body(seed_mask, body_closed, work_h, work_w, seed_touches, hsv=None, lab=None):
    """Perluas seed agar mencakup penuh atas (flap terbuka), bawah, samping & bagian tak sempurna kardus."""
    sy_s, sx_s = np.nonzero(seed_mask)
    if sx_s.size == 0:
        return seed_mask
    sx1, sx2, sy1, sy2 = int(sx_s.min()), int(sx_s.max()), int(sy_s.min()), int(sy_s.max())
    seed_w, seed_h = max(1, sx2 - sx1 + 1), max(1, sy2 - sy1 + 1)

    pad_up, pad_dn, pad_lr = max(24, int(round(seed_h * 0.72))), max(18, int(round(seed_h * 0.65))), max(8, int(round(seed_w * 0.16)))
    zone = np.zeros((work_h, work_w), dtype=np.uint8)
    zone[max(0, sy1 - pad_up) : min(work_h, sy2 + pad_dn + 1), max(0, sx1 - pad_lr) : min(work_w, sx2 + pad_lr + 1)] = 255

    n_cc, cc_lbl = cv2.connectedComponents(cv2.bitwise_or(cv2.bitwise_and(body_closed, zone), seed_mask), connectivity=8)
    cc_arr = np.asarray(cc_lbl, dtype=np.int32)
    seed_ids = np.unique(cc_arr[seed_mask > 0])
    seed_ids = seed_ids[seed_ids > 0]
    if seed_ids.size == 0:
        return seed_mask

    lut = np.zeros(n_cc, dtype=np.uint8)
    lut[seed_ids] = 255
    for cid in range(1, n_cc):
        if lut[cid] > 0:
            continue
        comp = cc_arr == cid
        if int(np.count_nonzero(comp)) < 24:
            continue
        cy_c, cx_c = np.nonzero(comp)
        cx1, cx2, cy1, cy2 = int(cx_c.min()), int(cx_c.max()), int(cy_c.min()), int(cy_c.max())
        x_ov, y_ov = _axis_overlap_ratio(sx1, sx2 + 1, cx1, cx2 + 1), _axis_overlap_ratio(sy1, sy2 + 1, cy1, cy2 + 1)
        dx_gap, dy_gap = max(0, max(sx1 - cx2, cx1 - sx2)), max(0, max(sy1 - cy2, cy1 - sy2))
        is_above = cy2 <= (sy1 + 12)
        if is_above and cy1 <= 2:
            continue
        if (dy_gap <= (22 if is_above else 16) and x_ov >= (0.35 if is_above else 0.50) and cx1 >= sx1 - 12 and cx2 <= sx2 + 12) or (dx_gap <= 14 and y_ov >= 0.52 and cy1 >= sy1 - 12 and cy2 <= sy2 + 12):
            lut[cid] = 255
    grown = np.take(lut, cc_arr)

    gy, gx = np.nonzero(grown)
    if hsv is not None and lab is not None and gx.size > 0:
        gx1, gx2, gy1, gy2 = int(gx.min()), int(gx.max()), int(gy.min()), int(gy.max())
        gh, grown_area = max(1, gy2 - gy1 + 1), max(1, int(gx.size))
        ty1, ty2 = max(0, gy1 - max(24, int(round(gh * 0.50)))), min(work_h, gy1 + max(16, int(round(gh * 0.22))))
        tx1, tx2 = max(0, gx1 - 8), min(work_w, gx2 + 8)
        if (ty2 - ty1) >= 8 and (tx2 - tx1) >= 12:
            flap_raw = cv2.bitwise_and(_kraft_color_mask(hsv[ty1:ty2, tx1:tx2], lab[ty1:ty2, tx1:tx2], "flap"), cv2.bitwise_not(grown[ty1:ty2, tx1:tx2]))
            flap_cl = cv2.morphologyEx(cv2.morphologyEx(flap_raw, cv2.MORPH_OPEN, _K3_ELLIPSE), cv2.MORPH_CLOSE, _K5_ELLIPSE)
            rim = cv2.dilate(grown[ty1:ty2, tx1:tx2], _K_FLAP_RIM) > 0
            n_f, f_lbl = cv2.connectedComponents(flap_cl, connectivity=8)
            f_arr = np.asarray(f_lbl, dtype=np.int32)
            for fid in range(1, n_f):
                comp = f_arr == fid
                c_area = int(np.count_nonzero(comp))
                if c_area < 16 or c_area > int(grown_area * 0.35) or not np.any(comp & rim):
                    continue
                fy, fx = np.nonzero(comp)
                cy1, cy2, cx1, cx2 = int(fy.min()) + ty1, int(fy.max()) + ty1, int(fx.min()) + tx1, int(fx.max()) + tx1
                if cy1 <= 6 or cx1 <= 2 or cx2 >= work_w - 3 or cy1 >= gy1 or (cy2 - cy1) > int(gh * 0.50):
                    continue
                fcnts, _ = cv2.findContours(comp.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if fcnts and (float(c_area) / max(1.0, float(cv2.contourArea(cv2.convexHull(fcnts[0]))))) >= 0.38:
                    grown[ty1:ty2, tx1:tx2][comp] = 255

    gy, gx = np.nonzero(grown)
    if gx.size == 0:
        return seed_mask
    filled = np.zeros((work_h, work_w), dtype=np.uint8)
    cv2.fillPoly(filled, [cv2.convexHull(np.column_stack((gx, gy)).astype(np.int32))], 255)
    seed_area, grown_area = max(1, int(np.count_nonzero(seed_mask))), int(np.count_nonzero(filled))
    touches = int(int(gx.min()) <= 2) + int(int(gy.min()) <= 2) + int(int(gx.max()) >= work_w - 3) + int(int(gy.max()) >= work_h - 3)
    if (
        grown_area > int(work_h * work_w * 0.88)
        or grown_area > int(seed_area * 2.95)
        or (int(gx.max()) - int(gx.min()) + 1) > int(seed_w * 1.65)
        or (int(gy.max()) - int(gy.min()) + 1) > int(seed_h * 2.15)
        or (seed_touches == 0 and touches >= 2)
        or (seed_touches < 3 and touches >= 3)
    ):
        return seed_mask
    return filled


def _check_box_color(hsv_roi, lab_roi, ycrcb_roi, cnt_roi, kraft_roi, strict=True):
    cnt_area = int(np.count_nonzero(cnt_roi))
    k_pix = (cnt_roi > 0) & (kraft_roi > 0)
    k_cnt = int(np.count_nonzero(k_pix))
    if cnt_area <= 0 or k_cnt < 24 or (float(k_cnt) / float(cnt_area)) < (0.44 if strict else 0.30):
        return False
    ys, xs = np.nonzero(k_pix)
    ys, xs = ys[:: max(1, len(ys) // 600)], xs[:: max(1, len(ys) // 600)]
    h_m, s_m, v_m = (float(np.median(hsv_roi[ys, xs, c])) for c in range(3))
    a_m, b_m = float(np.median(lab_roi[ys, xs, 1].astype(np.float32) - 128.0)), float(np.median(lab_roi[ys, xs, 2].astype(np.float32) - 128.0))

    ay, ax = np.nonzero(cnt_roi > 0)
    ay, ax = ay[:: max(1, len(ay) // 600)], ax[:: max(1, len(ay) // 600)]
    all_h, all_a_i, all_b_i = hsv_roi[ay, ax, 0], lab_roi[ay, ax, 1].astype(np.int16) - 128, lab_roi[ay, ax, 2].astype(np.int16) - 128
    all_cr, all_cb = ycrcb_roi[ay, ax, 1], ycrcb_roi[ay, ax, 2]
    all_crcb = (all_cr.astype(np.float32) - 128.0) / np.maximum(1.0, 128.0 - all_cb.astype(np.float32))
    if float(np.median(all_b_i)) <= 15.0 and float(np.percentile(all_crcb, 75)) >= 0.76 and float(np.percentile(all_a_i, 75)) >= (3.5 if strict else 4.5) and (float(np.median(all_h)) <= 17.5 or float(np.percentile(all_a_i, 75)) >= 5.0):
        return False

    bounds = ((8.5, 26.5), (24.0, 160.0), (45.0, 224.0), (-2.5, 9.0), (6.5, 26.0)) if strict else ((8.0, 28.0), (20.0, 170.0), (36.0, 232.0), (-3.0, 9.5), (5.5, 28.0))
    if not all(lo <= val <= hi for val, (lo, hi) in zip((h_m, s_m, v_m, a_m, b_m), bounds)):
        return False
    if (b_m - a_m) < (4.0 if strict else 3.0) or (a_m > 1.0 and (b_m / a_m) < (1.35 if strict else 1.25)):
        return False
    return float(np.mean(_skin_pixel_mask(all_h, all_a_i, all_b_i, all_cr, all_cb))) <= (0.26 if strict else 0.34)


def _check_box_structure(gray, cnt_mask, cnt, x, y, w, h, touches=0):
    img_h, img_w = gray.shape[:2]
    rx1, ry1, rx2, ry2 = max(0, x - 2), max(0, y - 2), min(img_w, x + w + 2), min(img_h, y + h + 2)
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
    angles = sorted(((float(np.degrees(np.arctan2(y2l - y1l, x2l - x1l))) % 180.0, float(np.hypot(x2l - x1l, y2l - y1l))) for x1l, y1l, x2l, y2l in lines.reshape(-1, 4)), key=lambda t: -t[1])
    base_ang = angles[0][0]
    if not any(min(abs(a - base_ang), 180.0 - abs(a - base_ang)) >= 18.0 for a, _ in angles[1:]) or (sum(s for _, s in angles) / max(1.0, 2.0 * (g_s.shape[0] + g_s.shape[1]))) < 0.36:
        return False, lap_var, len(angles)
    if touches >= 1 and not (touches == 1 and len(angles) >= 12 and lap_var >= 200.0):
        cnt_local = cnt - np.array([[[x, y]]], dtype=np.int32)
        approx = cv2.approxPolyDP(cnt_local, max(1.0, 0.014 * cv2.arcLength(cnt_local, True)), True)
        cnt_edge = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cnt_edge, [approx], -1, 255, 1)
        c_lines = cv2.HoughLinesP(cnt_edge, 1, np.pi / 180.0, threshold=14, minLineLength=max(12, int(min(h, w) * 0.20)), maxLineGap=4)
        c_len = sum(float(np.hypot(x2l - x1l, y2l - y1l)) for x1l, y1l, x2l, y2l in c_lines.reshape(-1, 4)) if c_lines is not None else 0.0
        if (c_len / max(1.0, cv2.arcLength(approx, True))) < 0.20:
            return False, lap_var, len(angles)
    return True, lap_var, len(angles)


def _has_box_support(bbox, yolo_items, prev_boxes):
    for item in (yolo_items or []):
        if float(item.get("confidence", 0.0)) >= min(0.40, float(DEFAULT_CLASS_CONF_THRESHOLDS.get(str(item.get("label") or ""), 0.40))):
            yb = [int(v) for v in item["bbox"]]
            if overlap_over_small(yb, bbox) >= 0.45 or overlap_over_small(bbox, yb) >= 0.45:
                return True
    return any(compute_iou(bbox, pb) >= 0.28 or overlap_over_small(bbox, pb) >= 0.55 or overlap_over_small(pb, bbox) >= 0.55 for pb in (prev_boxes or []))


def _select_locked_boxes(merged, prev_boxes, box_cap):
    if not merged or box_cap <= 0:
        return []
    locked = [list(pb) for pb in (prev_boxes or [])[:box_cap]]
    if not locked:
        return merged[:box_cap]
    scores = []
    for p_idx, pb in enumerate(locked):
        px, py = _box_center(pb)
        for c_idx, cb in enumerate(merged):
            iou, ov = compute_iou(pb, cb), max(overlap_over_small(cb, pb), overlap_over_small(pb, cb))
            dist = math.hypot(px - _box_center(cb)[0], py - _box_center(cb)[1])
            if iou >= 0.05 or ov >= 0.30 or dist <= 185.0:
                scores.append(((iou * 3.0) + ov - (dist / 640.0), p_idx, c_idx))
    matched, _, used_c = _match_greedy(scores)
    selected = [merged[c_idx] for _, c_idx in matched]
    free = max(0, box_cap - len(locked))
    if free > 0:
        selected.extend([cb for i, cb in enumerate(merged) if i not in used_c][:free])
    return selected[:box_cap]


def detect_box_masks(frame_640, yolo_items=None, min_area=15000, max_boxes=MAX_CAMERA_BOXES, prev_boxes=None):
    img_h, img_w = frame_640.shape[:2]
    work_w, work_h = min(224, max(160, img_w // 2)), min(224, max(160, img_h // 2))
    sx, sy = float(img_w) / float(work_w), float(img_h) / float(work_h)
    min_work_area, min_side = float(min_area) / (sx * sy), (65 if min_area < 12000 else 85)

    small = cv2.resize(frame_640, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
    hsv, lab, ycrcb, gray = cv2.cvtColor(small, cv2.COLOR_BGR2HSV), cv2.cvtColor(small, cv2.COLOR_BGR2LAB), cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb), cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    raw_skin = _skin_pixel_mask(hsv[:, :, 0], lab[:, :, 1].astype(np.int16) - 128, lab[:, :, 2].astype(np.int16) - 128, ycrcb[:, :, 1], ycrcb[:, :, 2]).astype(np.uint8) * 255
    kraft_mask = _kraft_color_mask(hsv, lab, "seed", exclude=cv2.dilate(cv2.morphologyEx(raw_skin, cv2.MORPH_OPEN, _K3_ELLIPSE), _K5_ELLIPSE) > 0)
    body_raw = _kraft_color_mask(hsv, lab, "body", exclude=raw_skin > 0)
    cleaned = cv2.morphologyEx(cv2.morphologyEx(cv2.morphologyEx(kraft_mask, cv2.MORPH_OPEN, _K3_ELLIPSE), cv2.MORPH_CLOSE, _K11_RECT), cv2.MORPH_OPEN, _K3_ELLIPSE)

    body_closed, candidates, small_mask, has_kept = None, [], np.zeros((work_h, work_w), dtype=np.uint8), False
    for cnt in cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        if area < (min_work_area * 0.55) or (w * sx) < (min_side * 0.80) or (h * sy) < (min_side * 0.80):
            continue
        bbox_640 = [int(round(x * sx)), int(round(y * sy)), min(img_w, int(round((x + w) * sx))), min(img_h, int(round((y + h) * sy)))]
        strict = not _has_box_support(bbox_640, yolo_items, prev_boxes)
        if (strict and (area < min_work_area or (w * sx) < min_side or (h * sy) < min_side)) or (area / float(work_w * work_h)) > (0.85 if strict else 0.94):
            continue
        solidity, (rw, rh) = area / max(1.0, cv2.contourArea(cv2.convexHull(cnt))), cv2.minAreaRect(cnt)[1]
        if solidity < (0.48 if strict else 0.36) or rw <= 1.0 or rh <= 1.0 or (area / (rw * rh)) < (0.40 if strict else 0.32) or (max(rw, rh) / min(rw, rh)) > (2.8 if strict else 3.2):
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
            body_closed = cv2.morphologyEx(cv2.morphologyEx(body_raw, cv2.MORPH_OPEN, _K3_ELLIPSE), cv2.MORPH_CLOSE, _K11X13_RECT)
        full_body = _trim_border_limbs(expand_box_body(_trim_border_limbs(cnt_mask, gray), body_closed, work_h, work_w, touches, hsv=hsv, lab=lab), gray)
        small_mask, has_kept = cv2.bitwise_or(small_mask, full_body), True
        gy, gx = np.nonzero(full_body)
        candidates.append(_clamp_box(int(gx.min()) * sx - 6, int(gy.min()) * sy - 8, (int(gx.max()) + 1) * sx + 6, (int(gy.max()) + 1) * sy + 10, img_w, img_h) if gx.size > 0 else bbox_640)

    cardboard_mask = cv2.resize(small_mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST) if has_kept else np.zeros((img_h, img_w), dtype=np.uint8)
    kraft_full = None
    for item in (yolo_items or []):
        lbl = str(item.get("label") or "")
        if float(item.get("confidence", 0.0)) < 0.45:
            continue
        nb = [int(v) for v in item["bbox"]]
        if lbl not in PASS_LABELS:
            if any(overlap_over_small(nb, cb) >= 0.45 for cb in candidates):
                cardboard_mask = cv2.bitwise_or(cardboard_mask, _fill_item_mask(item, (img_h, img_w)))
                candidates.append(nb)
            continue
        nw, nh = max(0, nb[2] - nb[0]), max(0, nb[3] - nb[1])
        if (nw * nh) < min_area or nw < min_side or nh < min_side or any(overlap_over_small(nb, cb) >= 0.35 or overlap_over_small(cb, nb) >= 0.35 for cb in candidates):
            continue
        poly_mask = _fill_item_mask(item, (img_h, img_w))
        p_area = int(np.count_nonzero(poly_mask))
        if p_area < (min_area * 0.5):
            continue
        if kraft_full is None:
            kraft_full = cv2.resize(kraft_mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
        if (float(np.count_nonzero((poly_mask > 0) & (kraft_full > 0))) / float(p_area)) >= 0.32:
            candidates.append(nb)
            cardboard_mask = cv2.bitwise_or(cardboard_mask, poly_mask)

    merged = _merge_boxes(candidates, frame_size=(img_w, img_h))
    selected = _select_locked_boxes(merged, prev_boxes, max(1, int(max_boxes)) if max_boxes is not None else len(merged))
    if not selected:
        return [], np.zeros((img_h, img_w), dtype=np.uint8)
    if len(selected) < len(merged):
        cap_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        for bx1, by1, bx2, by2 in selected:
            cap_mask[max(0, by1) : min(img_h, by2), max(0, bx1) : min(img_w, bx2)] = 255
        cardboard_mask = cv2.bitwise_and(cardboard_mask, cap_mask)
    return selected, cardboard_mask


def build_cardboard_hull(cardboard_mask):
    hull_mask = cardboard_mask.copy()
    for cnt in cv2.findContours(cardboard_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(cnt) >= 1500.0:
            cv2.fillPoly(hull_mask, [cv2.convexHull(cnt)], 255)
    return hull_mask


def clip_box_masks(
    detections, cardboard_mask, min_inside_ratio=0.45, min_clipped_area=36.0, border_dilate_px=3,
    simplify_ratio=0.0014, base_frame=None, cardboard_hull=None, erode_ksize=9, core_floor=0.25, open_keep_ratio=0.35,
):
    del base_frame
    if not detections or cardboard_mask is None or not np.any(cardboard_mask):
        return []
    img_h, img_w = cardboard_mask.shape[:2]
    hull_mask = cardboard_hull if (isinstance(cardboard_hull, np.ndarray) and cardboard_hull.shape[:2] == (img_h, img_w) and np.any(cardboard_hull)) else build_cardboard_hull(cardboard_mask)
    allowed_pass, allowed_defect = cardboard_mask, hull_mask
    if border_dilate_px > 0:
        kern = get_ellipse_kernel((int(border_dilate_px) * 2) + 1)
        allowed_pass, allowed_defect = cv2.dilate(cardboard_mask, kern), cv2.dilate(hull_mask, kern)
    eroded_hull = cv2.erode(hull_mask, get_ellipse_kernel(int(erode_ksize)))
    if not np.any(eroded_hull):
        eroded_hull = hull_mask

    clipped = []
    for det in detections:
        label, conf = str(det.get("label") or "").strip(), float(det.get("confidence", 0.0))
        is_pass = label in PASS_LABELS
        bx1, by1, bx2, by2 = [int(v) for v in det["bbox"]]
        rx1, ry1 = max(0, min(img_w - 1, bx1)), max(0, min(img_h - 1, by1))
        rx2, ry2 = max(rx1 + 1, min(img_w, bx2)), max(ry1 + 1, min(img_h, by2))
        if (rx2 - rx1) <= 1 or (ry2 - ry1) <= 1:
            continue
        det_roi = _fill_item_mask(det, (ry2 - ry1, rx2 - rx1), offset=(rx1, ry1))
        det_area = int(np.count_nonzero(det_roi))
        if det_area < 16:
            continue
        inter_roi = cv2.bitwise_and(det_roi, (allowed_pass if is_pass else allowed_defect)[ry1:ry2, rx1:rx2])
        inter_area = int(np.count_nonzero(inter_roi))
        if inter_area < float(min_clipped_area) or (float(inter_area) / float(det_area)) < float(min_inside_ratio):
            continue
        if (not is_pass) and conf < 0.70 and (float(np.count_nonzero(cv2.bitwise_and(det_roi, eroded_hull[ry1:ry2, rx1:rx2]))) / float(det_area)) < float(core_floor):
            continue
        closed = cv2.morphologyEx(inter_roi, cv2.MORPH_CLOSE, _K3_ELLIPSE)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, _K3_ELLIPSE)
        c_nz = int(np.count_nonzero(closed))
        cleaned = opened if (c_nz > 0 and int(np.count_nonzero(opened)) >= int(c_nz * float(open_keep_ratio))) else closed
        if int(np.count_nonzero(cleaned)) < float(min_clipped_area):
            cleaned = inter_roi
        new_polys = contours_to_polygons(cleaned, offset_x=rx1, offset_y=ry1, min_area=float(min_clipped_area), simplify_ratio=simplify_ratio)
        if new_polys:
            clipped.append(make_polygon_detection(label, conf, new_polys, base=det))
    return clipped


def _to_work_gray(frame_bgr, work_size=_WORK_SIZE):
    return cv2.cvtColor(cv2.resize(frame_bgr, work_size, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)


def _estimate_box_motion(prev_gray, curr_gray, bbox, frame_size):
    """Hitung perpindahan (dx, dy, scale) kardus dari optical flow piksel permukaan kardus."""
    if prev_gray is None or curr_gray is None:
        return 0.0, 0.0, 1.0, False
    fw, fh = max(1.0, float(frame_size[0])), max(1.0, float(frame_size[1]))
    wh, ww = prev_gray.shape[:2]
    sx_w, sy_w = float(ww) / fw, float(wh) / fh
    x1, y1, x2, y2 = bbox[0] * sx_w, bbox[1] * sy_w, bbox[2] * sx_w, bbox[3] * sy_w
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    ix, iy = min(bw * 0.08, max(0.0, (bw - 14.0) * 0.5)), min(bh * 0.08, max(0.0, (bh - 14.0) * 0.5))
    rx1, ry1, rx2, ry2 = max(0, int(round(x1 + ix))), max(0, int(round(y1 + iy))), min(ww, int(round(x2 - ix))), min(wh, int(round(y2 - iy)))
    if (rx2 - rx1) < 10 or (ry2 - ry1) < 10:
        return 0.0, 0.0, 1.0, False

    pts = cv2.goodFeaturesToTrack(prev_gray[ry1:ry2, rx1:rx2], maxCorners=32, qualityLevel=0.01, minDistance=4, blockSize=5)
    if pts is None or len(pts) < 4:
        return 0.0, 0.0, 1.0, False
    p0 = pts.astype(np.float32) + np.array([[[float(rx1), float(ry1)]]], dtype=np.float32)
    p1, st_f, err_f = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **_LK_PARAMS)
    p0_b, st_b, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, **_LK_PARAMS) if p1 is not None else (None, None, None)
    if p1 is None or st_f is None or err_f is None or p0_b is None or st_b is None:
        return 0.0, 0.0, 1.0, False

    p0_xy, p1_xy, pb_xy = p0.reshape(-1, 2), p1.reshape(-1, 2), p0_b.reshape(-1, 2)
    valid = (st_f.reshape(-1) == 1) & (st_b.reshape(-1) == 1) & (err_f.reshape(-1) < 15.0) & (np.linalg.norm(p0_xy - pb_xy, axis=1) <= 2.0) & (p1_xy[:, 0] >= 0) & (p1_xy[:, 0] < ww) & (p1_xy[:, 1] >= 0) & (p1_xy[:, 1] < wh)
    if int(np.sum(valid)) < 4:
        return 0.0, 0.0, 1.0, False

    vp0, vp1 = p0_xy[valid], p1_xy[valid]
    deltas = vp1 - vp0
    moving = np.linalg.norm(deltas, axis=1) >= 0.35
    if int(np.sum(moving)) >= max(4, int(len(deltas) * 0.25)):
        md = np.median(deltas[moving], axis=0)
        if float(np.median(np.linalg.norm(deltas[moving] - md, axis=1))) <= max(1.8, 0.45 * float(np.linalg.norm(md))):
            vp0, vp1 = vp0[moving], vp1[moving]

    dx_w, dy_w, sc = float(np.median(vp1[:, 0] - vp0[:, 0])), float(np.median(vp1[:, 1] - vp0[:, 1])), 1.0
    m2x3, inl = cv2.estimateAffinePartial2D(vp0, vp1, method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=80, confidence=0.96)
    if m2x3 is not None and inl is not None and int(np.sum(inl)) >= 4:
        cand_sc = math.hypot(float(m2x3[0, 0]), float(m2x3[1, 0]))
        if 0.90 <= cand_sc <= 1.12 and abs(math.degrees(math.atan2(float(m2x3[1, 0]), float(m2x3[0, 0])))) <= 15.0:
            c0 = np.mean(vp0[inl.reshape(-1).astype(bool)], axis=0)
            c1 = (m2x3[:2, :2] @ c0) + m2x3[:2, 2]
            dx_w, dy_w, sc = float(c1[0] - c0[0]), float(c1[1] - c0[1]), cand_sc

    dx, dy = dx_w / sx_w, dy_w / sy_w
    if math.hypot(dx, dy) > (max(fw, fh) * 0.35):
        return 0.0, 0.0, 1.0, False
    if math.hypot(dx, dy) < 1.5 and abs(sc - 1.0) < 0.012:
        return 0.0, 0.0, 1.0, True
    return dx, dy, max(0.92, min(1.08, sc)), True


def _shift_scale_box(bbox, dx, dy, scale, frame_size):
    fw, fh = max(2, int(frame_size[0])), max(2, int(frame_size[1]))
    cx, cy = _box_center(bbox)
    w, h = max(8.0, float(bbox[2] - bbox[0]) * float(scale)), max(8.0, float(bbox[3] - bbox[1]) * float(scale))
    return _clamp_box(cx + dx - 0.5 * w, cy + dy - 0.5 * h, cx + dx + 0.5 * w, cy + dy + 0.5 * h, fw, fh)


def _fuse_motion_with_detection(pred_box, det_box, flow_ok, frame_size):
    """Prioritaskan arah gerak kardus (pred_box) dan koreksi drift/ukuran penuh secara halus."""
    fw, fh = max(2, int(frame_size[0])), max(2, int(frame_size[1]))
    if max(abs(det_box[i] - pred_box[i]) for i in range(4)) <= 4.0:
        return list(pred_box)
    pcx, pcy = _box_center(pred_box)
    dcx, dcy = _box_center(det_box)
    pw, ph = max(1.0, float(pred_box[2] - pred_box[0])), max(1.0, float(pred_box[3] - pred_box[1]))
    dw, dh = max(1.0, float(det_box[2] - det_box[0])), max(1.0, float(det_box[3] - det_box[1]))
    pos_a = 0.24 if flow_ok else 0.48
    cx, cy = pcx + pos_a * (dcx - pcx), pcy + pos_a * (dcy - pcy)
    pinned_x = (pred_box[0] <= 2 and det_box[0] <= 2) or (pred_box[2] >= fw - 2 and det_box[2] >= fw - 2)
    pinned_y = (pred_box[1] <= 2 and det_box[1] <= 2) or (pred_box[3] >= fh - 2 and det_box[3] >= fh - 2)
    wa = 0.34 if dw >= pw else (0.35 if pinned_x else (0.05 if flow_ok else 0.12))
    ha = 0.34 if dh >= ph else (0.35 if pinned_y else (0.05 if flow_ok else 0.12))
    w, h = pw + wa * (dw - pw), ph + ha * (dh - ph)
    return _clamp_box(cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h, fw, fh)


def create_box_tracker(source_fps=30.0, exit_timeout_sec=0.85, min_seen_frames=3, max_match_distance=280.0, defect_margin_px=0.0, miss_hold_sec=0.45, max_boxes=MAX_CAMERA_BOXES):
    exit_gap = max(4, int(round(source_fps * exit_timeout_sec)))
    return {
        "next_key": 1, "active": {}, "prev_gray": None, "prev_frame_idx": 0,
        "exit_frame_gap": exit_gap,
        "miss_hold_frames": max(3, min(exit_gap - 1, int(round(source_fps * miss_hold_sec)))),
        "min_seen_frames": max(1, int(min_seen_frames)),
        "max_match_distance": float(max_match_distance),
        "defect_margin_px": float(defect_margin_px),
        "max_boxes": max(1, int(max_boxes)),
    }


def assign_owner_track(bbox, active_tracks, margin_px=55.0):
    best_tid, best_ov = max(((tid, overlap_over_small(bbox, tr["bbox"])) for tid, tr in active_tracks.items()), key=lambda x: x[1], default=(None, 0.0))
    if best_tid is not None and best_ov >= 0.15:
        return best_tid
    nearest_tid, best_d = min(((tid, edge_distance(bbox, tr["bbox"])) for tid, tr in active_tracks.items()), key=lambda x: x[1], default=(None, float(margin_px) + 1.0))
    return nearest_tid if best_d <= float(margin_px) else None


def commit_visible_track_status(tracker, visible_tracks, items, min_visible_ticks=2):
    if not visible_tracks or not items:
        return
    eligible = {int(tr["track_key"]): tr for tr in visible_tracks if int(tr.get("visible_ticks", 0)) >= int(min_visible_ticks)}
    if not eligible:
        return
    margin_px = float(tracker.get("defect_margin_px", 0.0))
    for item in items:
        lbl = str(item.get("label") or "").strip()
        if not lbl or lbl in PASS_LABELS:
            continue
        owner = assign_owner_track([int(v) for v in item["bbox"]], eligible, margin_px)
        if owner is not None:
            tr = eligible[owner]
            tr["defects"].add(lbl)
            tr["status"], tr["defect_locked"] = "FAIL", True


def update_box_tracker(tracker, frame_640, video_frame_idx, yolo_items, hsv_items, candidate_boxes=None, defer_status=False):
    frame_h, frame_w = frame_640.shape[:2]
    frame_size = (frame_w, frame_h)
    max_boxes, min_seen = max(1, int(tracker.get("max_boxes", MAX_CAMERA_BOXES))), int(tracker["min_seen_frames"])
    exit_gap, miss_hold = int(tracker["exit_frame_gap"]), int(tracker.get("miss_hold_frames", 12))

    for tid in list(tracker["active"].keys()):
        tr = tracker["active"][tid]
        gap = max(0, video_frame_idx - tr["last_frame"])
        if gap >= exit_gap or (int(tr.get("seen_frames", 0)) < min_seen and gap > 5):
            tracker["active"].pop(tid, None)

    curr_gray, prev_gray = _to_work_gray(frame_640), tracker.get("prev_gray")
    dt = max(1, video_frame_idx - int(tracker.get("prev_frame_idx", video_frame_idx - 1)))
    predicted = {}
    for tid, tr in tracker["active"].items():
        dx, dy, sc, flow_ok = _estimate_box_motion(prev_gray, curr_gray, tr["bbox"], frame_size)
        vx, vy = tr.get("vel", (0.0, 0.0))
        if flow_ok:
            tr["vel"] = (0.50 * vx + 0.50 * (dx / float(dt)), 0.50 * vy + 0.50 * (dy / float(dt)))
            pred_b = _shift_scale_box(tr["bbox"], dx, dy, sc, frame_size)
        else:
            tr["vel"] = (vx * 0.65, vy * 0.65)
            pred_b = _shift_scale_box(tr["bbox"], tr["vel"][0] * dt, tr["vel"][1] * dt, 1.0, frame_size)
        predicted[tid] = (pred_b, flow_ok)

    pred_active = [predicted[tid][0] for tid in tracker["active"]][:max_boxes]
    if candidate_boxes is None:
        candidate_boxes, _ = detect_box_masks(frame_640, yolo_items=list(yolo_items or []) + list(hsv_items or []), max_boxes=max_boxes, prev_boxes=pred_active)
    else:
        candidate_boxes = _select_locked_boxes(_merge_boxes(candidate_boxes, frame_size=frame_size), pred_active, max_boxes)

    scores = []
    for tid, tr in tracker["active"].items():
        pred_b, _ = predicted[tid]
        allowed_d = tracker["max_match_distance"] + min(180.0, max(1, video_frame_idx - tr["last_frame"]) * 8.0)
        tx, ty = _box_center(pred_b)
        for c_idx, cb in enumerate(candidate_boxes):
            iou, dist = compute_iou(pred_b, cb), math.hypot(tx - _box_center(cb)[0], ty - _box_center(cb)[1])
            if iou >= 0.03 or dist <= allowed_d:
                scores.append(((iou * 2.5) - (dist / 640.0), tid, c_idx))

    matched_pairs, matched_tracks, matched_cands = _match_greedy(scores)
    for tid, c_idx in matched_pairs:
        tr, old_b = tracker["active"][tid], tracker["active"][tid]["bbox"]
        pred_b, flow_ok = predicted[tid]
        new_b = _fuse_motion_with_detection(pred_b, candidate_boxes[c_idx], flow_ok, frame_size)
        pcx, pcy = _box_center(old_b)
        ncx, ncy = _box_center(new_b)
        pw, ph = max(1.0, float(old_b[2] - old_b[0])), max(1.0, float(old_b[3] - old_b[1]))
        nw, nh = max(1.0, float(new_b[2] - new_b[0])), max(1.0, float(new_b[3] - new_b[1]))
        tr.update({"bbox": new_b, "shift": (ncx - pcx, ncy - pcy), "scale": (max(0.75, min(1.35, nw / pw)), max(0.75, min(1.35, nh / ph))), "prev_center": (pcx, pcy), "last_frame": video_frame_idx, "seen_frames": int(tr["seen_frames"]) + 1})

    for tid, tr in tracker["active"].items():
        if tid not in matched_tracks:
            old_b, pred_b = tr["bbox"], predicted[tid][0]
            pcx, pcy = _box_center(old_b)
            ncx, ncy = _box_center(pred_b)
            tr.update({"bbox": pred_b, "shift": (ncx - pcx, ncy - pcy), "scale": (1.0, 1.0), "prev_center": (pcx, pcy)})

    for c_idx, cb in enumerate(candidate_boxes):
        if c_idx in matched_cands or len(tracker["active"]) >= max_boxes:
            continue
        if any(compute_iou(cb, tr["bbox"]) >= 0.30 or overlap_over_small(cb, tr["bbox"]) >= 0.45 for tr in tracker["active"].values()):
            continue
        tk = tracker["next_key"]
        tracker["next_key"] += 1
        tracker["active"][tk] = {
            "track_key": tk, "bbox": list(cb), "vel": (0.0, 0.0), "shift": (0.0, 0.0), "scale": (1.0, 1.0),
            "prev_center": _box_center(cb), "first_frame": video_frame_idx, "last_frame": video_frame_idx,
            "seen_frames": 1, "visible_ticks": 0, "status": "PASS", "defects": set(), "defect_locked": False,
        }
        matched_tracks.add(tk)

    tracker["prev_gray"], tracker["prev_frame_idx"] = curr_gray, video_frame_idx

    visible_tracks = []
    for tid in sorted(tracker["active"].keys()):
        tr = tracker["active"][tid]
        if int(tr.get("seen_frames", 0)) < min_seen:
            continue
        bx1, by1, bx2, by2 = tr["bbox"]
        near_border = (bx1 <= 3) or (by1 <= 3) or (bx2 >= frame_w - 3) or (by2 >= frame_h - 3)
        eff_hold = min(miss_hold, 3) if (near_border and ((bx2 - bx1) < int(frame_w * 0.32) or (by2 - by1) < int(frame_h * 0.32))) else miss_hold
        if tid in matched_tracks or (video_frame_idx - tr["last_frame"]) <= eff_hold:
            tr["visible_ticks"] = int(tr.get("visible_ticks", 0)) + 1
            visible_tracks.append(tr)

    visible_tracks = visible_tracks[:max_boxes]
    if not defer_status:
        commit_visible_track_status(tracker, visible_tracks, list(yolo_items) + list(hsv_items), min_visible_ticks=1)
    return visible_tracks


class BoxMotionFollower:
    """Propagasi gerak box secara real-time di setiap frame display di antara siklus inferensi."""

    def __init__(self, model_size=(640, 640)):
        self.model_size = (int(model_size[0]), int(model_size[1]))
        self._prev_gray, self._last_infer, self._tracks = None, -1, []

    def update(self, frame_bgr, state_tracks, infer_count):
        curr_gray = _to_work_gray(frame_bgr)
        if self._prev_gray is not None and self._tracks:
            for tr in self._tracks:
                dx, dy, sc, ok = _estimate_box_motion(self._prev_gray, curr_gray, tr["bbox"], self.model_size)
                if ok and (dx != 0.0 or dy != 0.0 or sc != 1.0):
                    tr["bbox"] = _shift_scale_box(tr["bbox"], dx, dy, sc, self.model_size)
        if int(infer_count) != self._last_infer:
            old_by_key = {int(t.get("track_key", 0)): t["bbox"] for t in self._tracks if int(t.get("track_key", 0)) > 0}
            self._last_infer, next_tracks = int(infer_count), []
            for tr in (state_tracks or []):
                tkey = int(tr.get("track_key", 0))
                copy_tr = dict(tr)
                copy_tr["bbox"] = list(tr["bbox"])
                copy_tr["defects"] = set(tr.get("defects", ()))
                prev_b = old_by_key.get(tkey)
                if prev_b is not None:
                    copy_tr["bbox"] = _fuse_motion_with_detection(prev_b, copy_tr["bbox"], flow_ok=True, frame_size=self.model_size)
                next_tracks.append(copy_tr)
            self._tracks = next_tracks
        self._prev_gray = curr_gray
        return self._tracks


def get_banner_status(visible_tracks):
    if not visible_tracks:
        return ""
    return "FAIL" if any(tr.get("status") in ("FAIL", "REJECT") or tr.get("defect_locked") for tr in visible_tracks) else "PASS"
