import cv2
import numpy as np
from ultralytics import YOLO

DEFAULT_CLASS_CONF_THRESHOLDS = {
    "Kemasan Biru_FAIL": 0.70,
    "Kemasan Bocor_FAIL": 0.70,
    "Kemasan Robek_FAIL": 0.70,
    "Normal_PASS": 0.70,
    "Segel Cacat_FAIL": 0.50,
}

CLASS_COLORS = {
    "Kemasan Biru_FAIL": (255, 80, 30),
    "Kemasan Bocor_FAIL": (220, 200, 0),
    "Kemasan Robek_FAIL": (40, 60, 240),
    "Normal_PASS": (60, 190, 75),
    "Segel Cacat_FAIL": (190, 60, 190),
}


def load_ncnn_model(model_path):
    model = YOLO(model_path, task="segment")
    return model


def resize(bgr_image, size=(640, 640), pad_color=(114, 114, 114)):
    """Resize dengan letterbox agar rasio aspek tetap terjaga (tidak gepeng)."""
    target_w, target_h = size
    src_h, src_w = bgr_image.shape[:2]
    if src_w == target_w and src_h == target_h:
        return bgr_image.copy()

    scale = min(target_w / float(src_w), target_h / float(src_h))
    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))

    resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if new_w == target_w and new_h == target_h:
        return resized

    canvas = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas


def draw_detections(bgr_image, detections):
    """Gambar hanya deteksi yang lolos filter (mask + bbox + label)."""
    annotated = bgr_image.copy()
    mask_overlay = bgr_image.copy()
    has_any_mask = False

    for det in detections:
        label = det["label"]
        color = CLASS_COLORS.get(label, (0, 200, 255))
        polygon = det.get("polygon")
        if polygon and len(polygon) >= 3:
            pts = np.array(polygon, dtype=np.int32)
            cv2.fillPoly(mask_overlay, [pts], color)
            has_any_mask = True

    if has_any_mask:
        annotated = cv2.addWeighted(mask_overlay, 0.35, annotated, 0.65, 0)

    for det in detections:
        label = det["label"]
        conf = det["confidence"]
        x1, y1, x2, y2 = det["bbox"]
        color = CLASS_COLORS.get(label, (0, 200, 255))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        text = f"{label} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        text_y = max(y1 - 6, th + 6)
        cv2.rectangle(
            annotated,
            (x1, text_y - th - 4),
            (x1 + tw + 6, text_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            text,
            (x1 + 3, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def predict_ncnn(
    model,
    bgr_image,
    conf_threshold=0.45,
    class_conf_thresholds=None,
    include_polygons=False,
    draw=True,
):
    resized = resize(bgr_image)

    if class_conf_thresholds is not None:
        thresholds = dict(class_conf_thresholds)
    else:
        thresholds = {
            k: max(conf_threshold, v)
            for k, v in DEFAULT_CLASS_CONF_THRESHOLDS.items()
        }

    min_conf = min([conf_threshold] + list(thresholds.values()))
    results = model.predict(source=resized, imgsz=640, conf=min_conf, verbose=False)

    detections = []
    if len(results) == 0:
        return detections, resized.copy()

    result = results[0]
    if result.boxes is None:
        return detections, resized.copy()

    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    names = result.names

    has_masks = result.masks is not None
    polygons = result.masks.xy if has_masks else []

    for idx in range(len(boxes)):
        class_id = int(classes[idx])
        label = names[class_id]
        score = float(confs[idx])

        required_conf = thresholds.get(label, conf_threshold)
        if score < required_conf:
            continue

        x1, y1, x2, y2 = boxes[idx].tolist()

        poly_points = []
        if has_masks and idx < len(polygons):
            poly_points = polygons[idx].astype(int).tolist()

        item = {
            "label": label,
            "confidence": round(score, 4),
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "mask_points": len(poly_points),
        }
        if include_polygons:
            item["polygon"] = poly_points

        detections.append(item)

    annotated = draw_detections(resized, detections) if draw else resized.copy()
    return detections, annotated
