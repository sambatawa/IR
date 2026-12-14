from datetime import datetime
import os
import re
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from YoloNCNN.box_tracker import MAX_CAMERA_BOXES
from YoloNCNN.postprocess import (
    contours_to_polygons,
    get_detection_polygons,
    get_ellipse_kernel,
    make_polygon_detection,
    scale_detections,
    to_int,
)

WINDOW_NAME = "Inspection Monitor"
DASHBOARD_WIDTH, DASHBOARD_HEIGHT = 720, 720

PASS_COLOR = (50, 170, 65)
FAIL_COLOR = (45, 55, 220)
INSPECT_COLOR = (210, 140, 45)
LIVE_DOT_COLOR = (248, 189, 56)
DEFECT_MASK_PINK = (190, 60, 220)
HUD_DARK_BG = (22, 24, 28)
HUD_BORDER_COLOR = (95, 102, 114)
TEXT_WHITE = (244, 246, 250)
TEXT_MUTED = (205, 210, 218)

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "Kemasan Biru_FAIL": DEFECT_MASK_PINK,
    "Kemasan Bocor_FAIL": DEFECT_MASK_PINK,
    "Kemasan Robek_FAIL": DEFECT_MASK_PINK,
    "Normal_PASS": PASS_COLOR,
    "Segel Cacat_FAIL": DEFECT_MASK_PINK,
}
STATUS_THEME_COLORS: dict[str, tuple[int, int, int]] = {
    "PASS": PASS_COLOR,
    "FAIL": FAIL_COLOR,
}

_WINDOW_INITIALIZED = False
_ROUNDED_CARD_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
_FONT_CACHE: dict[tuple[int, bool], Any] = {}
_TEXT_MASK_CACHE: dict[tuple[str, int, bool], np.ndarray] = {}


def _get_text_mask(text: str, size: int, bold: bool = False) -> np.ndarray:
    key = (text, int(size), bool(bold))
    cached = _TEXT_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_TEXT_MASK_CACHE) > 512:
        _TEXT_MASK_CACHE.clear()

    fkey = (int(size), bool(bold))
    font_obj = _FONT_CACHE.get(fkey)
    if font_obj is None:
        fp = "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"
        font_obj = ImageFont.truetype(fp, int(size)) if os.path.exists(fp) else ImageFont.load_default()
        _FONT_CACHE[fkey] = font_obj

    left, top, right, bottom = (to_int(float(v)) for v in font_obj.getbbox(text))
    pil_img = Image.new("L", (max(1, right - left + 4), max(1, bottom - top + 4)), 0)
    ImageDraw.Draw(pil_img).text((2 - left, 2 - top), text, fill=255, font=font_obj)
    mask = np.array(pil_img, dtype=np.uint8)
    _TEXT_MASK_CACHE[key] = mask
    return mask


def _draw_text(img: np.ndarray, text: str, x: int, y: int, size: int, color: tuple[int, int, int], bold: bool = False) -> None:
    if not text:
        return
    mask = _get_text_mask(text, size, bold)
    mh, mw = mask.shape[:2]
    ih, iw = img.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(iw, x1 + mw), min(ih, y1 + mh)
    if x2 <= x1 or y2 <= y1:
        return
    sub = mask[: y2 - y1, : x2 - x1]
    if not np.any(sub):
        return
    roi = img[y1:y2, x1:x2]
    alpha = sub.astype(np.uint16)[..., np.newaxis]
    fg = np.array(color, dtype=np.uint16).reshape(1, 1, 3)
    img[y1:y2, x1:x2] = np.where(alpha > 0, ((roi.astype(np.uint16) * (255 - alpha) + fg * alpha) // 255).astype(np.uint8), roi)


def _get_card_masks(width: int, height: int, radius: int) -> tuple[np.ndarray, np.ndarray]:
    r = max(2, min(int(radius), min(width, height) // 2))
    key = (int(width), int(height), r)
    cached = _ROUNDED_CARD_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_ROUNDED_CARD_CACHE) > 256:
        _ROUNDED_CARD_CACHE.clear()

    w2, h2, r2 = width * 2, height * 2, r * 2
    fill_pil = Image.new("L", (w2, h2), 0)
    ImageDraw.Draw(fill_pil).rounded_rectangle([0, 0, w2 - 1, h2 - 1], radius=r2, fill=255)
    fill_m = np.array(fill_pil.resize((width, height), Image.Resampling.BILINEAR), dtype=np.uint8)

    border_pil = Image.new("L", (w2, h2), 0)
    ImageDraw.Draw(border_pil).rounded_rectangle([1, 1, w2 - 2, h2 - 2], radius=r2, outline=255, width=2)
    border_m = np.array(border_pil.resize((width, height), Image.Resampling.BILINEAR), dtype=np.uint8)
    _ROUNDED_CARD_CACHE[key] = (fill_m, border_m)
    return fill_m, border_m


def _short_label(raw_label: Any) -> str:
    return str(raw_label or "").strip().replace("_FAIL", "").replace("_PASS", "").strip().upper()


def _merge_nearby_masks(detections: list[dict[str, Any]], image_shape: tuple[int, int]) -> list[dict[str, Any]]:
    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    valid = [d for d in detections if _short_label(d.get("label"))]
    if not valid or img_h <= 0 or img_w <= 0:
        return []

    scale_ref = min(img_h, img_w)
    gap_k = max(3, to_int(scale_ref * 0.036) | 1)
    bridge_k = max(5, to_int(scale_ref * 0.014) | 1)
    min_area = max(24.0, float(scale_ref) * 0.04)
    dilate_kern = get_ellipse_kernel(gap_k)
    bridge_kern = get_ellipse_kernel(bridge_k)

    result: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = {}
    for det in valid:
        lbl = str(det["label"]).strip()
        if lbl == "Normal_PASS":
            continue
        groups.setdefault(lbl, []).append(det)

    for lbl, group in groups.items():
        if len(group) == 1:
            result.append(group[0])
            continue
        entries: list[tuple[np.ndarray, float]] = []
        for det in group:
            conf = float(det.get("confidence", 0.0))
            for p in get_detection_polygons(det):
                pts = np.array(p, dtype=np.int32)
                if pts.ndim == 2 and pts.shape[0] >= 3:
                    pts[:, 0] = np.clip(pts[:, 0], 0, img_w - 1)
                    pts[:, 1] = np.clip(pts[:, 1], 0, img_h - 1)
                    entries.append((pts, conf))
        if not entries:
            continue

        all_pts = np.vstack([pts for pts, _ in entries])
        margin = max(gap_k, bridge_k) + 4
        gx1, gy1 = max(0, int(np.min(all_pts[:, 0])) - margin), max(0, int(np.min(all_pts[:, 1])) - margin)
        gx2, gy2 = min(img_w, int(np.max(all_pts[:, 0])) + margin + 1), min(img_h, int(np.max(all_pts[:, 1])) + margin + 1)
        if (gx2 - gx1) <= 1 or (gy2 - gy1) <= 1:
            continue

        raw_m = np.zeros((gy2 - gy1, gx2 - gx1), dtype=np.uint8)
        conf_m = np.zeros((gy2 - gy1, gx2 - gx1), dtype=np.float32)
        off = np.array([[gx1, gy1]], dtype=np.int32)
        for pts, conf in entries:
            lp = pts - off
            cv2.fillPoly(raw_m, [lp], 255)
            tmp = np.zeros_like(raw_m)
            cv2.fillPoly(tmp, [lp], 255)
            conf_m[tmp > 0] = np.maximum(conf_m[tmp > 0], conf)

        n_comp, comp_lbl = cv2.connectedComponents(cv2.dilate(raw_m, dilate_kern), connectivity=8)
        comp_arr = np.asarray(comp_lbl, dtype=np.int32)
        for cid in range(1, n_comp):
            cm = np.where((comp_arr == cid) & (raw_m > 0), 255, 0).astype(np.uint8)
            ys, xs = np.nonzero(cm)
            if xs.size == 0:
                continue
            pad_c = bridge_k + 2
            cx1, cy1 = max(0, int(xs.min()) - pad_c), max(0, int(ys.min()) - pad_c)
            cx2, cy2 = min(gx2 - gx1, int(xs.max()) + pad_c + 1), min(gy2 - gy1, int(ys.max()) + pad_c + 1)
            sub = cm[cy1:cy2, cx1:cx2]
            best_conf = float(np.max(conf_m[cy1:cy2, cx1:cx2][sub > 0]))
            n_sub, _ = cv2.connectedComponents(sub, connectivity=8)
            sub_f = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, bridge_kern) if n_sub > 2 else sub
            polys = contours_to_polygons(sub_f, offset_x=gx1 + cx1, offset_y=gy1 + cy1, min_area=min_area, simplify_ratio=0.0012, sub_min_ratio=0.5)
            if not polys:
                continue
            result.append(make_polygon_detection(lbl, best_conf, polys))
    return result


def draw_detections(
    bgr_image: np.ndarray,
    detections: list[dict[str, Any]],
    in_place: bool = False,
    skip_merge: bool = False,
) -> np.ndarray:
    annotated = bgr_image if in_place else bgr_image.copy()
    if not detections:
        return annotated

    img_h, img_w = annotated.shape[:2]
    render_dets = [d for d in (detections if skip_merge else _merge_nearby_masks(detections, (img_h, img_w))) if str(d.get("label") or "").strip() != "Normal_PASS"]
    for det in render_dets:
        lbl = str(det["label"]).strip()
        color = CLASS_COLORS.get(lbl, DEFECT_MASK_PINK)
        polys = get_detection_polygons(det)
        if not polys:
            continue
        pts_list = [np.array(p, dtype=np.int32) for p in polys]
        all_pts = np.vstack(pts_list)
        px1, py1 = max(0, int(np.min(all_pts[:, 0])) - 2), max(0, int(np.min(all_pts[:, 1])) - 2)
        px2, py2 = min(img_w, int(np.max(all_pts[:, 0])) + 3), min(img_h, int(np.max(all_pts[:, 1])) + 3)
        if px2 <= px1 or py2 <= py1:
            continue

        roi = annotated[py1:py2, px1:px2]
        roi_m = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        cv2.fillPoly(roi_m, [pts - np.array([[px1, py1]], dtype=np.int32) for pts in pts_list], 255, lineType=cv2.LINE_AA)
        if roi_m.shape[0] >= 5 and roi_m.shape[1] >= 5:
            roi_m = cv2.GaussianBlur(roi_m, (3, 3), 0.65)
        nz = roi_m > 0
        if np.any(nz):
            a_px = ((roi_m[nz].astype(np.uint16) * 107) >> 8)[..., None]
            inv_px = 255 - a_px
            fg = np.array(color, dtype=np.uint16).reshape(1, 3)
            roi[nz] = ((roi[nz].astype(np.uint16) * inv_px + fg * a_px) // 255).astype(np.uint8)

    placed: list[tuple[int, int, int, int]] = []
    for det in render_dets:
        lbl = str(det["label"]).strip()
        clean = _short_label(lbl)
        polys = get_detection_polygons(det)
        if not clean or not polys:
            continue
        color = CLASS_COLORS.get(lbl, DEFECT_MASK_PINK)
        pts_list = [np.array(p, dtype=np.int32) for p in polys]
        cv2.polylines(annotated, pts_list, isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

        x1, _, x2, _ = det["bbox"]
        all_pts = np.vstack(pts_list)
        anchor_y = int(all_pts[int(np.argmin(all_pts[:, 1]))][1])
        text = f"{clean} {to_int(float(det.get('confidence', 0.0)) * 100)}%"
        lh, lw = _get_text_mask(text, 13, True).shape[:2]
        bw, bh = lw + 28, lh + 10
        lx = max(4, min(((x1 + x2) // 2) - bw // 2, img_w - bw - 4))
        by1 = anchor_y - bh - 6 if anchor_y - bh - 6 >= 4 else min(img_h - bh - 4, max(4, anchor_y + 6))

        for _ in range(6):
            by2 = by1 + bh
            hit = next((r for r in placed if lx < r[2] + 2 and (lx + bw) > r[0] - 2 and by1 < r[3] + 2 and by2 > r[1] - 2), None)
            if hit is None:
                break
            by1 = min(img_h - bh - 4, hit[3] + 4)

        by2 = by1 + bh
        placed.append((lx, by1, lx + bw, by2))
        rx1, ry1, rx2, ry2 = max(0, lx), max(0, by1), min(img_w, lx + bw), min(img_h, by2)
        if rx2 > rx1 and ry2 > ry1:
            rw, rh = rx2 - rx1, ry2 - ry1
            p_m, _ = _get_card_masks(rw, rh, radius=max(4, min(rh // 2, 10)))
            a_u16 = ((p_m.astype(np.uint16) * 199) >> 8)[..., None]
            roi = annotated[ry1:ry2, rx1:rx2].astype(np.uint16)
            fg_pill = np.array((20, 22, 26), dtype=np.uint16).reshape(1, 1, 3)
            annotated[ry1:ry2, rx1:rx2] = ((roi * (255 - a_u16) + fg_pill * a_u16) // 255).astype(np.uint8)
            cv2.circle(annotated, (rx1 + 10, ry1 + (rh // 2)), 4, color, -1, cv2.LINE_AA)
            _draw_text(annotated, text, rx1 + 19, ry1 + 5, 13, TEXT_WHITE, True)
    return annotated


def _format_camera_label(camera_label: str, pass_label: str = "") -> str:
    cam_parts = [p.strip() for p in str(camera_label).split(" - ") if p.strip()]
    base = cam_parts[0] if cam_parts else "CAM01_STATION1"
    pass_parts = [p.strip() for p in str(pass_label).split(" - ") if p.strip()]
    prefix = pass_parts[0] if pass_parts else "LIVE"
    extra = " - ".join(cam_parts[1:] + pass_parts[1:])

    up = base.upper()
    m = re.search(r"(?:STATION|STASIUN|ST)[\s_-]*([1-4])", up)
    if m:
        st = int(m.group(1))
        cam_n = 2 if (any(k in up for k in ("RIGHT", "KANAN", "BOT_R", "CAM2", "CAM02", "B")) or up.endswith("_R")) else 1
        core = f"CAM {cam_n} STASIUN {st}"
        head = f"{prefix} - {core}"
    else:
        head = f"{base} - {prefix}"
    return f"{head} - {extra}" if extra else head


def _draw_hud_box(
    img: np.ndarray,
    text: str,
    pos: tuple[int, int],
    font_scale: float = 0.65,
    text_color: tuple[int, int, int] = TEXT_WHITE,
    bg_color: tuple[int, int, int] = HUD_DARK_BG,
    alpha: float = 0.72,
    pad: int = 10,
    align: str = "left",
    radius: int = 12,
    accent_dot: Optional[tuple[int, int, int]] = None,
    bold: bool = True,
    border_color: Optional[tuple[int, int, int]] = HUD_BORDER_COLOR,
) -> tuple[int, int, int, int]:
    if not text:
        return (0, 0, 0, 0)
    fpx = max(12, min(22, to_int(float(font_scale) * 24.0)))
    th, tw = _get_text_mask(str(text), fpx, bold).shape[:2]
    px, py = max(10, int(pad) + 4), max(6, int(pad) - 1)
    dot_w = 15 if accent_dot is not None else 0
    bw, bh = tw + dot_w + px * 2, th + py * 2
    ih, iw = img.shape[:2]

    ax, ay = int(pos[0]), int(pos[1])
    x1 = ax - bw if align == "right" else (ax - bw // 2 if align == "center" else ax)
    x1 = max(12, min(x1, max(12, iw - bw - 12)))
    y1 = max(10, min(ay - bh + py, max(10, ih - bh - 10)))
    x2, y2 = min(iw, x1 + bw), min(ih, y1 + bh)
    rw, rh = x2 - x1, y2 - y1
    if rw <= 2 or rh <= 2:
        return (0, 0, 0, 0)

    fm, bm = _get_card_masks(rw, rh, radius=radius)
    a_fill = ((fm.astype(np.uint16) * max(0, min(255, int(round(alpha * 255.0))))) >> 8)[..., None]
    roi_u16 = img[y1:y2, x1:x2].astype(np.uint16)
    bg_u16 = np.array(bg_color, dtype=np.uint16).reshape(1, 1, 3)
    blended = (roi_u16 * (255 - a_fill) + bg_u16 * a_fill) // 255
    if border_color is not None:
        a_bdr = ((bm.astype(np.uint16) * 107) >> 8)[..., None]
        bdr_u16 = np.array(border_color, dtype=np.uint16).reshape(1, 1, 3)
        blended = (blended * (255 - a_bdr) + bdr_u16 * a_bdr) // 255
    img[y1:y2, x1:x2] = blended.astype(np.uint8)

    tx = x1 + px
    if accent_dot is not None:
        cv2.circle(img, (x1 + px + 4, y1 + rh // 2), 4, accent_dot, -1, cv2.LINE_AA)
        tx += dot_w
    _draw_text(img, str(text), tx, y1 + max(0, (rh - th) // 2), fpx, text_color, bold)
    return (x1, y1, x2, y2)


_LOCKED_TRACK_DEFECT_CONFS: dict[int, dict[str, float]] = {}


def build_diagnosis(banner_status, yolo_items, visible_tracks):
    valid = [it for it in (yolo_items or []) if _short_label(it.get("label"))]
    fails = [it for it in valid if it.get("label") != "Normal_PASS"]
    tracks = list(visible_tracks or [])

    active_keys = {int(tr.get("track_key", 0)) for tr in tracks if int(tr.get("track_key", 0)) > 0}
    for old_k in list(_LOCKED_TRACK_DEFECT_CONFS.keys()):
        if old_k not in active_keys:
            _LOCKED_TRACK_DEFECT_CONFS.pop(old_k, None)

    best: dict[str, float] = {}
    for it in fails:
        lbl = str(it.get("label") or "").strip()
        conf = float(it.get("confidence", 0.0))
        if lbl and conf > 0.0 and conf > best.get(lbl, -1.0):
            best[lbl] = conf

    track_has_fail = False
    for tr in tracks:
        tkey = int(tr.get("track_key", 0))
        is_fail = tr.get("status") in ("FAIL", "REJECT") or bool(tr.get("defect_locked"))
        if is_fail:
            track_has_fail = True
            if tkey > 0 and best:
                saved = _LOCKED_TRACK_DEFECT_CONFS.setdefault(tkey, {})
                for lbl, conf in best.items():
                    if conf > saved.get(lbl, -1.0):
                        saved[lbl] = conf
        elif tkey > 0:
            _LOCKED_TRACK_DEFECT_CONFS.pop(tkey, None)

    if not best and track_has_fail:
        for tr in tracks:
            tkey = int(tr.get("track_key", 0))
            for lbl, conf in _LOCKED_TRACK_DEFECT_CONFS.get(tkey, {}).items():
                if conf > best.get(lbl, -1.0):
                    best[lbl] = conf

    if best:
        parts = [f"{lbl} ({conf:.0%})" for lbl, conf in sorted(best.items(), key=lambda item: -item[1])]
        return "DIAGNOSIS: " + ", ".join(parts[:3]), FAIL_COLOR

    if track_has_fail:
        return "", None

    if banner_status == "PASS" or tracks or any(it.get("label") == "Normal_PASS" for it in valid):
        return "DIAGNOSIS: Kemasan Normal (PASS)", PASS_COLOR
    return "", None


def render_inspection_frame(
    base_frame: np.ndarray,
    yolo_items,
    visible_tracks,
    banner_status: str,
    elapsed_ms: float,
    pass_label: str = "",
    display_frame: Optional[np.ndarray] = None,
    fps: float = 0.0,
    camera_label: str = "CAM01_STATION1",
) -> np.ndarray:
    src = display_frame if display_frame is not None else base_frame
    sh, sw = src.shape[:2]
    if sw <= 1280 and sh <= 720:
        canvas = src.copy()
    else:
        sc = min(1280.0 / float(sw), 720.0 / float(sh))
        canvas = cv2.resize(src, (max(2, to_int(sw * sc)), max(2, to_int(sh * sc))), interpolation=cv2.INTER_LINEAR)

    h_d, w_d = canvas.shape[:2]
    ms = (base_frame.shape[1], base_frame.shape[0])
    merged_model = _merge_nearby_masks(yolo_items or [], (ms[1], ms[0]))
    scaled = scale_detections(merged_model, (h_d, w_d), model_size=ms)
    draw_detections(canvas, scaled, in_place=True, skip_merge=True)

    det_boxes = [d["bbox"] for d in scaled if "bbox" in d]
    sx, sy = w_d / float(ms[0]), h_d / float(ms[1])
    active_tracks = list(visible_tracks or [])[:MAX_CAMERA_BOXES]
    for tr in active_tracks:
        st = "FAIL" if (tr.get("status") in ("FAIL", "REJECT") or tr.get("defect_locked")) else "PASS"
        bx1, by1, bx2, by2 = tr["bbox"]
        x1, y1 = max(1, min(w_d - 2, to_int(bx1 * sx))), max(1, min(h_d - 2, to_int(by1 * sy)))
        x2, y2 = max(x1 + 1, min(w_d - 2, to_int(bx2 * sx))), max(y1 + 1, min(h_d - 2, to_int(by2 * sy)))
        accent = STATUS_THEME_COLORS.get(st, PASS_COLOR)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), accent, 2, cv2.LINE_AA)

        overlaps = any(abs(y1 - dy1) <= 34 and x1 < dx2 and x2 > dx1 for dx1, dy1, dx2, _ in det_boxes)
        tag_y = y1 - 6 if (y1 >= 38 and not overlaps) else (y2 + 26 if y2 + 30 < h_d else max(32, y1 - 6))
        _draw_hud_box(canvas, f"KARDUS - {st}", (x1 + 2, tag_y), font_scale=0.54, alpha=0.76, pad=6, radius=9, accent_dot=accent)

    source_tag = _format_camera_label(camera_label, pass_label)
    _draw_hud_box(canvas, source_tag, (16, 38), font_scale=0.60, pad=8, accent_dot=LIVE_DOT_COLOR if source_tag.startswith("LIVE") else INSPECT_COLOR)
    _draw_hud_box(canvas, f"FPS: {float(fps):.1f} ({float(elapsed_ms):.0f} ms)", (w_d - 16, 38), font_scale=0.58, pad=8, align="right")

    box_rect = _draw_hud_box(canvas, f"BOX DI KAMERA: {len(active_tracks)}", (16, h_d - 16), font_scale=0.60, alpha=0.76, pad=9)
    diag_text, diag_bg = build_diagnosis(banner_status, yolo_items, active_tracks)
    diag_rect = (
        _draw_hud_box(canvas, diag_text, (w_d - 16, h_d - 16), font_scale=0.62, bg_color=diag_bg, alpha=0.82, pad=9, align="right", border_color=None)
        if (diag_text and diag_bg is not None)
        else (0, 0, 0, 0)
    )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ts_w = _get_text_mask(now_str, to_int(0.56 * 24.0), False).shape[1] + 26
    ts_l, ts_r = (w_d - ts_w) // 2, (w_d + ts_w) // 2
    collides = (box_rect[2] > 0 and ts_l < box_rect[2] + 8) or (diag_rect[2] > 0 and ts_r > diag_rect[0] - 8)
    ts_y = max(48, min(r[1] for r in (box_rect, diag_rect) if r[2] > 0) - 8) if collides else h_d - 16
    _draw_hud_box(canvas, now_str, (w_d // 2, ts_y), font_scale=0.56, text_color=TEXT_MUTED, alpha=0.74, pad=9, align="center", bold=False)
    return canvas


def show_preview(
    display_frame: np.ndarray,
    wait_ms: int = 1,
    window_name: str = WINDOW_NAME,
    fullscreen: bool = True,
    allow_station_keys: bool = False,
) -> str:
    global _WINDOW_INITIALIZED
    if not _WINDOW_INITIALIZED:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(window_name, DASHBOARD_WIDTH, DASHBOARD_HEIGHT)
        _WINDOW_INITIALIZED = True

    cv2.imshow(window_name, display_frame)
    key = cv2.waitKey(max(1, int(wait_ms))) & 0xFF
    try:
        closed = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except Exception:
        closed = True
    if key == 27 or closed:
        close_windows()
        return "quit"
    if allow_station_keys and ord("1") <= key <= ord("4"):
        return f"station:{chr(key)}"
    return "continue"


def close_windows() -> None:
    global _WINDOW_INITIALIZED
    _WINDOW_INITIALIZED = False
    cv2.destroyAllWindows()
    try:
        cv2.waitKey(1)
    except Exception:
        pass

