from typing import Any, Collection, Optional

import cv2
import numpy as np

DEFAULT_IOU_THRESHOLD = 0.80
DEFAULT_CLASS_CONF_THRESHOLDS: dict[str, float] = {
    "Kemasan Biru_FAIL": 0.70,
    "Kemasan Bocor_FAIL": 0.70,
    "Kemasan Robek_FAIL": 0.30,
    "Normal_PASS": 0.80,
    "Segel Cacat_FAIL": 0.70,
}
DEFAULT_CONTINUATION_CONF_THRESHOLDS: dict[str, float] = {
    "Kemasan Bocor_FAIL": 0.42,
    "Kemasan Robek_FAIL": 0.15,
    "Segel Cacat_FAIL": 0.65,
}
DEFAULT_MASK_THRESHOLDS: dict[str, float] = {
    "Kemasan Robek_FAIL": 0.20,
    "Segel Cacat_FAIL": 0.50,
}
DEFAULT_CLASS_NAMES: dict[int, str] = {
    idx: name for idx, name in enumerate(DEFAULT_CLASS_CONF_THRESHOLDS.keys())
}

_ELLIPSE_KERNEL_CACHE: dict[int, np.ndarray] = {}


def get_ellipse_kernel(ksize: int) -> np.ndarray:
    k = max(1, int(ksize))
    kern = _ELLIPSE_KERNEL_CACHE.get(k)
    if kern is None:
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        _ELLIPSE_KERNEL_CACHE[k] = kern
    return kern


_K3_ELLIPSE = get_ellipse_kernel(3)
_K5_ELLIPSE = get_ellipse_kernel(5)


def make_polygon_detection(
    label: str,
    confidence: float,
    polygons: list[list[list[int]]],
    base: Optional[dict[str, Any]] = None,
    **extra: Any,
) -> dict[str, Any]:
    xs = [pt[0] for poly in polygons for pt in poly]
    ys = [pt[1] for poly in polygons for pt in poly]
    item: dict[str, Any] = dict(base) if base is not None else {}
    item.update({
        "label": str(label),
        "confidence": round(float(confidence), 4),
        "bbox": [min(xs), min(ys), max(xs), max(ys)],
        "polygon": polygons[0],
        "polygons": polygons,
        "mask_points": sum(len(p) for p in polygons),
    })
    if extra:
        item.update(extra)
    return item

def to_int(val: float) -> int:
    return int(val + 0.5) if val >= 0 else int(val - 0.5)


def resize(bgr_image: np.ndarray, size: tuple[int, int] = (640, 640), copy_if_same: bool = False) -> np.ndarray:
    target_w, target_h = size
    if bgr_image.shape[1] == target_w and bgr_image.shape[0] == target_h:
        return bgr_image.copy() if copy_if_same else bgr_image
    return cv2.resize(bgr_image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

def get_detection_polygons(det: dict[str, Any]) -> list[list[list[int]]]:
    polys = det.get("polygons")
    if polys:
        valid = [p for p in polys if p and len(p) >= 3]
        if valid:
            return valid
    poly = det.get("polygon")
    return [poly] if (poly and len(poly) >= 3) else []

def scale_detections(
    detections: list[dict[str, Any]],
    src_shape: tuple[int, ...],
    model_size: tuple[int, int] = (640, 640),
) -> list[dict[str, Any]]:
    src_h, src_w = src_shape[:2]
    model_w, model_h = model_size
    if src_w == model_w and src_h == model_h:
        return detections

    sx, sy = src_w / float(model_w), src_h / float(model_h)
    scaled: list[dict[str, Any]] = []
    for det in detections:
        item = dict(det)
        x1, y1, x2, y2 = det["bbox"]
        item["bbox"] = [
            max(0, min(src_w, to_int(x1 * sx))),
            max(0, min(src_h, to_int(y1 * sy))),
            max(0, min(src_w, to_int(x2 * sx))),
            max(0, min(src_h, to_int(y2 * sy))),
        ]
        polys = get_detection_polygons(det)
        if polys:
            mapped = [
                [[max(0, min(src_w - 1, to_int(px * sx))), max(0, min(src_h - 1, to_int(py * sy)))] for px, py in poly]
                for poly in polys
            ]
            item["polygons"] = mapped
            item["polygon"] = mapped[0]
            item["mask_points"] = sum(len(p) for p in mapped)
        scaled.append(item)
    return scaled

def smooth_polygon_chaikin(pts: np.ndarray, iterations: int = 1) -> np.ndarray:
    arr = pts.astype(np.float32)
    for _ in range(max(0, int(iterations))):
        n = len(arr)
        if n < 4 or n > 120:
            break
        nxt = np.roll(arr, -1, axis=0)
        out = np.empty((n * 2, 2), dtype=np.float32)
        out[0::2] = (0.75 * arr) + (0.25 * nxt)
        out[1::2] = (0.25 * arr) + (0.75 * nxt)
        arr = out
    return np.rint(arr).astype(np.int32)

def contours_to_polygons(
    mask_u8: np.ndarray,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    min_area: float = 24.0,
    simplify_ratio: float = 0.0014,
    sub_min_ratio: float = 1.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    limit_w: Optional[int] = None,
    limit_h: Optional[int] = None,
    smooth: bool = True,
) -> list[list[list[int]]]:
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    scored = sorted(((cv2.contourArea(c), c) for c in contours), key=lambda item: -item[0])
    if sum(a for a, _ in scored) < min_area or scored[0][0] < (min_area * sub_min_ratio):
        return []

    keep_floor = max(min_area * sub_min_ratio, scored[0][0] * 0.08)
    polygons: list[list[list[int]]] = []
    for area, cnt in scored:
        if area < keep_floor or len(cnt) < 3:
            continue
        cnt_i32 = cnt.astype(np.int32).reshape(-1, 1, 2)
        eps = max(0.55, float(simplify_ratio) * cv2.arcLength(cnt_i32, True))
        approx = cv2.approxPolyDP(cnt_i32, eps, True)
        pts = approx.reshape(-1, 2) if len(approx) >= 3 else cnt.reshape(-1, 2)
        if smooth and len(pts) >= 4:
            pts = smooth_polygon_chaikin(pts, iterations=2 if len(pts) <= 60 else 1)
        if len(pts) < 3:
            continue
        poly: list[list[int]] = []
        for pt in pts:
            gx = to_int((float(pt[0]) + offset_x) * scale_x)
            gy = to_int((float(pt[1]) + offset_y) * scale_y)
            if limit_w is not None:
                gx = max(0, min(limit_w - 1, gx))
            if limit_h is not None:
                gy = max(0, min(limit_h - 1, gy))
            poly.append([gx, gy])
        polygons.append(poly)
    return polygons

def decode_mask_protos(
    mask_coeff: np.ndarray,
    protos: np.ndarray,
    bbox_int: list[int],
    model_size: tuple[int, int] = (640, 640),
    mask_threshold: float = 0.50,
) -> list[list[list[int]]]:
    model_w, model_h = model_size
    proto_h, proto_w = protos.shape[1], protos.shape[2]
    x1 = max(0, min(model_w - 1, int(bbox_int[0])))
    y1 = max(0, min(model_h - 1, int(bbox_int[1])))
    x2 = max(x1 + 1, min(model_w, int(bbox_int[2])))
    y2 = max(y1 + 1, min(model_h, int(bbox_int[3])))

    sx, sy = proto_w / float(model_w), proto_h / float(model_h)
    px1, py1 = max(0, int(np.floor(x1 * sx)) - 1), max(0, int(np.floor(y1 * sy)) - 1)
    px2, py2 = min(proto_w, int(np.ceil(x2 * sx)) + 1), min(proto_h, int(np.ceil(y2 * sy)) + 1)
    if px2 <= px1 or py2 <= py1:
        return []

    logits = np.tensordot(mask_coeff.astype(np.float32), protos[:, py1:py2, px1:px2].astype(np.float32), axes=(0, 0))
    prob_roi = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))

    mx1, my1 = to_int(px1 / sx), to_int(py1 / sy)
    mx2, my2 = min(model_w, max(mx1 + 1, to_int(px2 / sx))), min(model_h, max(my1 + 1, to_int(py2 / sy)))
    prob_up = cv2.resize(prob_roi, (mx2 - mx1, my2 - my1), interpolation=cv2.INTER_CUBIC)
    if prob_up.shape[0] >= 8 and prob_up.shape[1] >= 8:
        sigma = 0.80 if mask_threshold < 0.48 else 1.05
        prob_up = cv2.GaussianBlur(prob_up, (0, 0), sigmaX=sigma, sigmaY=sigma)

    rx1, ry1 = max(0, x1 - mx1), max(0, y1 - my1)
    rx2, ry2 = min(prob_up.shape[1], x2 - mx1), min(prob_up.shape[0], y2 - my1)
    if rx2 <= rx1 or ry2 <= ry1:
        return []

    roi_mask = (prob_up[ry1:ry2, rx1:rx2] > mask_threshold).astype(np.uint8) * 255
    if not np.any(roi_mask):
        return []
    bh, bw = roi_mask.shape[:2]
    if min(bw, bh) >= 12:
        k = _K5_ELLIPSE if min(bw, bh) >= 32 else _K3_ELLIPSE
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, k)
        if min(bw, bh) >= 24:
            opened = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, k)
            raw_nz = int(np.count_nonzero(roi_mask))
            if raw_nz > 0 and int(np.count_nonzero(opened)) >= int(raw_nz * 0.55):
                roi_mask = opened
    return contours_to_polygons(roi_mask, offset_x=x1, offset_y=y1, min_area=16.0 if mask_threshold < 0.48 else 24.0)

def overlap_over_small(small_box: list[int], container_box: list[int]) -> float:
    sx1, sy1, sx2, sy2 = small_box
    cx1, cy1, cx2, cy2 = container_box
    inter = max(0, min(sx2, cx2) - max(sx1, cx1)) * max(0, min(sy2, cy2) - max(sy1, cy1))
    return float(inter) / float(max(1, (sx2 - sx1) * (sy2 - sy1)))

def edge_distance(box_a: list[int], box_b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    dx = max(0, max(ax1 - bx2, bx1 - ax2))
    dy = max(0, max(ay1 - by2, by1 - ay2))
    return float((dx * dx + dy * dy) ** 0.5)

def suppress_normal_fail(
    detections: list[dict[str, Any]],
    extra_fail_boxes: Optional[list[list[int]]] = None,
    margin_px: float = 65.0,
) -> list[dict[str, Any]]:
    fail_boxes = [det["bbox"] for det in detections if det.get("label") != "Normal_PASS"]
    if extra_fail_boxes:
        fail_boxes.extend(extra_fail_boxes)
    if not fail_boxes:
        return detections

    filtered: list[dict[str, Any]] = []
    for det in detections:
        if det.get("label") != "Normal_PASS":
            filtered.append(det)
            continue
        nb = det["bbox"]
        if not any(
            overlap_over_small(fb, nb) >= 0.10 or overlap_over_small(nb, fb) >= 0.10 or edge_distance(fb, nb) <= margin_px
            for fb in fail_boxes
        ):
            filtered.append(det)
    return filtered

def resolve_class_thresholds(
    conf_threshold: Optional[float] = None,
    class_thresholds: Optional[dict[str, float]] = None,
    allowed_labels: Optional[Collection[str]] = None,
) -> dict[str, float]:
    if class_thresholds is not None:
        thresholds = {str(k): float(v) for k, v in class_thresholds.items()}
    elif conf_threshold is None:
        thresholds = dict(DEFAULT_CLASS_CONF_THRESHOLDS)
    else:
        thresholds = {k: float(conf_threshold) for k in DEFAULT_CLASS_CONF_THRESHOLDS}

    if allowed_labels is not None:
        allowed_set = {str(lbl) for lbl in allowed_labels}
        thresholds = {k: v for k, v in thresholds.items() if k in allowed_set}
    return thresholds


def postprocess_ncnn_outputs(
    out0: Optional[np.ndarray],
    protos: Optional[np.ndarray],
    class_names: dict[int, str],
    model_size: tuple[int, int] = (640, 640),
    conf_threshold: Optional[float] = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    include_polygons: bool = True,
    suppress_normal_on_fail: bool = True,
    class_thresholds: Optional[dict[str, float]] = None,
    allowed_labels: Optional[Collection[str]] = None,
    src_shape: Optional[tuple[int, ...]] = None,
    map_to_original: bool = False,
    continuation_boxes_by_label: Optional[dict[str, list[list[int]]]] = None,
) -> list[dict[str, Any]]:
    if out0 is None or out0.ndim != 2 or out0.shape[1] == 0:
        return []

    model_w, model_h = model_size
    num_classes = len(class_names)
    primary_thresholds = resolve_class_thresholds(
        conf_threshold=conf_threshold,
        class_thresholds=class_thresholds,
        allowed_labels=allowed_labels,
    )
    if not primary_thresholds:
        return []

    cont_map = continuation_boxes_by_label or {}
    scan_thresholds = dict(primary_thresholds)
    if conf_threshold is None and cont_map:
        for lbl, boxes in cont_map.items():
            if boxes and lbl in scan_thresholds and lbl in DEFAULT_CONTINUATION_CONF_THRESHOLDS:
                scan_thresholds[lbl] = min(scan_thresholds[lbl], DEFAULT_CONTINUATION_CONF_THRESHOLDS[lbl])

    cls_scores = out0[4 : 4 + num_classes, :]
    thresh_vec = np.array(
        [float(scan_thresholds.get(str(class_names.get(cid, f"class_{cid}")), 2.0)) for cid in range(num_classes)],
        dtype=np.float32,
    )[:, None]

    cls_kept, anchor_kept = np.nonzero(cls_scores >= thresh_vec)
    if anchor_kept.size == 0:
        return []

    cx, cy, bw, bh = out0[0, anchor_kept], out0[1, anchor_kept], out0[2, anchor_kept], out0[3, anchor_kept]
    x1_arr = np.clip(cx - bw * 0.5, 0.0, float(model_w))
    y1_arr = np.clip(cy - bh * 0.5, 0.0, float(model_h))
    x2_arr = np.clip(cx + bw * 0.5, 0.0, float(model_w))
    y2_arr = np.clip(cy + bh * 0.5, 0.0, float(model_h))
    conf_kept = cls_scores[cls_kept, anchor_kept]

    nms_boxes = [
        [
            float(x1_arr[i]) + float(cls_kept[i]) * 4096.0,
            float(y1_arr[i]) + float(cls_kept[i]) * 4096.0,
            max(1.0, float(x2_arr[i] - x1_arr[i])),
            max(1.0, float(y2_arr[i] - y1_arr[i])),
        ]
        for i in range(anchor_kept.size)
    ]
    nms_res = cv2.dnn.NMSBoxes(
        nms_boxes,
        conf_kept.astype(float).tolist(),
        float(min(scan_thresholds.values())),
        float(iou_threshold),
    )
    if len(nms_res) == 0:
        return []

    mask_coeffs = out0[4 + num_classes :, anchor_kept] if protos is not None else None
    detections: list[dict[str, Any]] = []
    for idx in np.asarray(nms_res).reshape(-1).tolist():
        label = str(class_names.get(int(cls_kept[idx]), f"class_{int(cls_kept[idx])}"))
        conf_val = float(conf_kept[idx])
        bbox_int = [
            to_int(float(x1_arr[idx])),
            to_int(float(y1_arr[idx])),
            to_int(float(x2_arr[idx])),
            to_int(float(y2_arr[idx])),
        ]
        primary_thr = float(primary_thresholds.get(label, 2.0))
        if conf_val < primary_thr:
            ref_boxes = cont_map.get(label) or []
            near_prev = any(
                overlap_over_small(bbox_int, rb) >= 0.12
                or overlap_over_small(rb, bbox_int) >= 0.12
                or edge_distance(bbox_int, rb) <= 55.0
                for rb in ref_boxes
            )
            if not near_prev:
                continue

        m_thr = float(DEFAULT_MASK_THRESHOLDS.get(label, 0.50))
        polys = (
            decode_mask_protos(mask_coeffs[:, idx], protos, bbox_int, model_size=model_size, mask_threshold=m_thr)
            if (include_polygons and protos is not None and mask_coeffs is not None)
            else []
        )
        item: dict[str, Any] = {
            "label": label,
            "confidence": to_int(conf_val * 10000) / 10000.0,
            "bbox": bbox_int,
            "mask_points": sum(len(p) for p in polys),
        }
        if include_polygons:
            item["polygon"] = polys[0] if polys else []
            item["polygons"] = polys
        detections.append(item)

    if suppress_normal_on_fail:
        detections = suppress_normal_fail(detections)
    if map_to_original and src_shape is not None:
        detections = scale_detections(detections, src_shape, model_size=model_size)
    return detections

