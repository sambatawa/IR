import math
import cv2
import numpy as np

PASS_LABELS = {"Normal_PASS"}

BOX_STATUS_COLORS = {
    "INSPECTING": (30, 165, 230),
    "REJECT": (40, 50, 220),
    "PASS": (40, 180, 60),
    "IDLE": (95, 95, 95),
}


def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0

    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return float(inter) / float(area_a + area_b - inter)


def compute_overlap_over_small(small_box, container_box):
    """Proporsi area defect (small_box) yang berada di dalam container_box."""
    sx1, sy1, sx2, sy2 = small_box
    cx1, cy1, cx2, cy2 = container_box

    ix1 = max(sx1, cx1)
    iy1 = max(sy1, cy1)
    ix2 = min(sx2, cx2)
    iy2 = min(sy2, cy2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    small_area = max(1, (sx2 - sx1) * (sy2 - sy1))
    return float(inter) / float(small_area)


def box_center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def center_distance(box_a, box_b):
    ax, ay = box_center(box_a)
    bx, by = box_center(box_b)
    return math.hypot(ax - bx, ay - by)


def box_edge_distance(box_a, box_b):
    """Jarak terpendek antara dua bounding box (0 jika saling bersentuhan/overlap)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    dx = max(0, max(ax1 - bx2, bx1 - ax2))
    dy = max(0, max(ay1 - by2, by1 - ay2))
    return math.hypot(dx, dy)


def detect_box_regions(frame_640, yolo_items=None, min_area=12000):
    """Deteksi kandidat posisi tiap kardus di frame 640x640 (mendukung multi-kardus)."""
    hsv = cv2.cvtColor(frame_640, cv2.COLOR_BGR2HSV)
    mask_cardboard = cv2.inRange(
        hsv,
        np.array([0, 32, 35], dtype=np.uint8),
        np.array([180, 255, 245], dtype=np.uint8),
    )

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    cleaned = cv2.morphologyEx(mask_cardboard, cv2.MORPH_OPEN, k_open)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 50 or h < 50:
            continue
        candidates.append([int(x), int(y), int(x + w), int(y + h)])

    # Tambahkan kandidat dari deteksi Normal_PASS jika belum tercakup kontur warna
    if yolo_items:
        for item in yolo_items:
            if item["label"] in PASS_LABELS:
                nb = item["bbox"]
                already_covered = any(compute_iou(nb, cb) >= 0.25 for cb in candidates)
                if not already_covered:
                    candidates.append(list(nb))

    candidates.sort(key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))
    return candidates


def create_box_tracker(
    source_fps=30.0,
    exit_timeout_sec=0.5,
    min_seen_frames=2,
    max_match_distance=260.0,
    defect_margin_px=65.0,
):
    exit_frame_gap = max(2, int(round(source_fps * exit_timeout_sec)))
    return {
        "next_id": 1,
        "active": {},
        "completed": [],
        "exit_frame_gap": exit_frame_gap,
        "min_seen_frames": max(1, int(min_seen_frames)),
        "max_match_distance": float(max_match_distance),
        "defect_margin_px": float(defect_margin_px),
    }


def _collect_frame_defects(yolo_items, hsv_items):
    """Kumpulkan defect terkonfirmasi (mengabaikan label Normal_PASS)."""
    defects = []
    for item in yolo_items:
        label = item["label"]
        if label in PASS_LABELS:
            continue
        defects.append({
            "label": label,
            "bbox": list(item["bbox"]),
        })

    for item in hsv_items:
        x, y, w, h = item["bbox"]
        defects.append({
            "label": item["label"],
            "bbox": [int(x), int(y), int(x + w), int(y + h)],
        })

    return defects


def _assign_defect_to_track(defect_bbox, active_tracks, margin_px):
    """Cari ID kardus yang paling cocok memiliki defect_bbox ini."""
    best_tid = None
    best_overlap = 0.0

    for tid, tr in active_tracks.items():
        ov = compute_overlap_over_small(defect_bbox, tr["bbox"])
        if ov > best_overlap:
            best_overlap = ov
            best_tid = tid

    if best_tid is not None and best_overlap >= 0.15:
        return best_tid

    # Fallback: cari kardus terdekat dalam jarak margin_px dari tepi defect
    best_dist = margin_px + 1.0
    nearest_tid = None
    for tid, tr in active_tracks.items():
        d = box_edge_distance(defect_bbox, tr["bbox"])
        if d < best_dist:
            best_dist = d
            nearest_tid = tid

    return nearest_tid


def _finalize_track(tracker, tid):
    tr = tracker["active"].pop(tid)
    if tr["defect_locked"]:
        final_status = "REJECT"
    elif tr["seen_frames"] >= tracker["min_seen_frames"]:
        final_status = "PASS"
    else:
        return None

    record = {
        "box_id": tr["box_id"],
        "status": final_status,
        "defects": sorted(tr["defects"]),
        "first_frame": tr["first_frame"],
        "last_frame": tr["last_frame"],
    }
    tracker["completed"].append(record)
    return record


def update_box_tracker(
    tracker,
    frame_640,
    video_frame_idx,
    yolo_items,
    hsv_items,
    leak_result,
    candidate_boxes=None,
):
    """Perbarui sesi pelacakan kardus pada frame saat ini."""
    if candidate_boxes is None:
        candidate_boxes = detect_box_regions(frame_640, yolo_items=yolo_items)

    defects = _collect_frame_defects(yolo_items, hsv_items)

    # Jika ada defect tapi area kardus tidak terdeteksi oleh warna, buat kandidat sekitar defect
    for d in defects:
        covered = any(
            compute_overlap_over_small(d["bbox"], cb) >= 0.15
            or box_edge_distance(d["bbox"], cb) <= tracker["defect_margin_px"]
            for cb in candidate_boxes
        )
        if not covered:
            candidate_boxes.append(list(d["bbox"]))

    active_ids = list(tracker["active"].keys())
    pair_scores = []
    for tid in active_ids:
        tr = tracker["active"][tid]
        frame_gap = max(1, video_frame_idx - tr["last_frame"])
        # Toleransi jarak sedikit lebih lebar jika ada frame yang dilewati (mode real-time)
        allowed_dist = tracker["max_match_distance"] + min(140.0, frame_gap * 6.0)

        for c_idx, cb in enumerate(candidate_boxes):
            iou = compute_iou(tr["bbox"], cb)
            dist = center_distance(tr["bbox"], cb)
            if iou >= 0.05 or dist <= allowed_dist:
                score = (iou * 2.0) - (dist / 640.0)
                pair_scores.append((score, tid, c_idx))

    pair_scores.sort(key=lambda item: -item[0])

    matched_tracks = set()
    matched_cands = set()
    for _, tid, c_idx in pair_scores:
        if tid in matched_tracks or c_idx in matched_cands:
            continue
        matched_tracks.add(tid)
        matched_cands.add(c_idx)

        tr = tracker["active"][tid]
        tr["bbox"] = candidate_boxes[c_idx]
        tr["last_frame"] = video_frame_idx
        tr["seen_frames"] += 1

    # Kandidat baru yang tidak cocok dengan track lama -> buka sesi kardus baru
    for c_idx, cb in enumerate(candidate_boxes):
        if c_idx in matched_cands:
            continue
        box_id = tracker["next_id"]
        tracker["next_id"] += 1
        tracker["active"][box_id] = {
            "box_id": box_id,
            "bbox": cb,
            "first_frame": video_frame_idx,
            "last_frame": video_frame_idx,
            "seen_frames": 1,
            "status": "INSPECTING",
            "defects": set(),
            "defect_locked": False,
        }
        matched_tracks.add(box_id)

    # Pasangkan setiap defect terkonfirmasi ke kardus pemiliknya dan kunci REJECT
    current_active = {tid: tracker["active"][tid] for tid in matched_tracks if tid in tracker["active"]}
    for d in defects:
        owner_tid = _assign_defect_to_track(d["bbox"], current_active, tracker["defect_margin_px"])
        if owner_tid is not None:
            tr = tracker["active"][owner_tid]
            tr["defects"].add(d["label"])
            tr["status"] = "REJECT"
            tr["defect_locked"] = True

    if leak_result.get("is_leak") and current_active:
        for tr in current_active.values():
            tr["defects"].add("Kemasan Bocor_PatchCore")
            tr["status"] = "REJECT"
            tr["defect_locked"] = True

    # Finalisasi kardus yang sudah keluar dari frame melewati batas exit_frame_gap
    newly_completed = []
    for tid in list(tracker["active"].keys()):
        tr = tracker["active"][tid]
        if video_frame_idx - tr["last_frame"] >= tracker["exit_frame_gap"]:
            rec = _finalize_track(tracker, tid)
            if rec is not None:
                newly_completed.append(rec)

    visible_tracks = [tracker["active"][tid] for tid in sorted(matched_tracks) if tid in tracker["active"]]
    return visible_tracks, newly_completed


def finalize_remaining_boxes(tracker):
    """Finalisasi semua sesi kardus yang masih aktif saat stream/video berakhir."""
    newly_completed = []
    for tid in sorted(list(tracker["active"].keys())):
        rec = _finalize_track(tracker, tid)
        if rec is not None:
            newly_completed.append(rec)
    return newly_completed


def get_box_totals(tracker):
    pass_count = sum(1 for b in tracker["completed"] if b["status"] == "PASS")
    reject_count = sum(1 for b in tracker["completed"] if b["status"] == "REJECT")
    return {
        "total": len(tracker["completed"]),
        "PASS": pass_count,
        "REJECT": reject_count,
    }


def get_live_banner_status(visible_tracks):
    """Status HUD saat ini: IDLE jika tidak ada kardus, REJECT jika ada kardus cacat, selain itu INSPECTING."""
    if not visible_tracks:
        return "IDLE"
    if any(tr["defect_locked"] for tr in visible_tracks):
        return "REJECT"
    return "INSPECTING"


def draw_tracked_boxes(bgr_image, visible_tracks):
    """Gambar kotak sesi pelacakan & status per-kardus (Box #1, Box #2, dst)."""
    canvas = bgr_image.copy()
    for tr in visible_tracks:
        x1, y1, x2, y2 = tr["bbox"]
        status = tr["status"]
        color = BOX_STATUS_COLORS.get(status, (200, 200, 200))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        tag = f"Box #{tr['box_id']}: {status}"
        if tr["defects"]:
            tag = tag + " (" + ", ".join(sorted(tr["defects"])) + ")"

        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        tag_y = max(y1 + th + 6, 56 + th) if y1 < 54 else y1 - 6
        tag_x = min(max(0, x1), max(0, canvas.shape[1] - tw - 8))

        cv2.rectangle(
            canvas,
            (tag_x, tag_y - th - 4),
            (tag_x + tw + 8, tag_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            tag,
            (tag_x + 4, tag_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas
