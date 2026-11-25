import os
import json
import time
import cv2

from ncnn_infer import load_ncnn_model, predict_ncnn
from hsv_detector import create_hsv_config, detect_blue_hsv
from leak_detector import load_leak_bank, check_leak_patchcore


PASS_LABELS = {"Normal_PASS"}


def decide_status(yolo_items, hsv_items, leak_result):
    defect_yolo_items = [item for item in yolo_items if item["label"] not in PASS_LABELS]
    total_issues = len(defect_yolo_items) + len(hsv_items)
    if leak_result["is_leak"]:
        total_issues = total_issues + 1

    if total_issues > 0:
        return "REJECT"
    return "PASS"


def run_single_inspection(image_path, ncnn_model, hsv_config, leak_state, output_dir="hasil_uji"):
    start = time.perf_counter()

    if not os.path.exists(image_path):
        return {"status": "ERROR", "message": "File gambar tidak ditemukan"}

    frame = cv2.imread(image_path)
    if frame is None:
        return {"status": "ERROR", "message": "Gagal membaca gambar"}

    yolo_items, annotated = predict_ncnn(ncnn_model, frame, conf_threshold=0.45)
    hsv_items, blue_mask = detect_blue_hsv(frame, hsv_config)
    leak_result = check_leak_patchcore(frame, leak_state)

    status = decide_status(yolo_items, hsv_items, leak_result)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.basename(image_path)
    stem, _ = os.path.splitext(base_name)

    annotated_file = os.path.join(output_dir, stem + "_annotated.jpg")
    mask_file = os.path.join(output_dir, stem + "_mask.png")
    cv2.imwrite(annotated_file, annotated)
    cv2.imwrite(mask_file, blue_mask)

    return {
        "status": status,
        "image": base_name,
        "elapsed_ms": elapsed_ms,
        "yolo_detections": yolo_items,
        "hsv_detections": hsv_items,
        "leak_check": leak_result,
        "saved_files": {
            "annotated": annotated_file,
            "blue_mask": mask_file
        }
    }


if __name__ == "__main__":
    NCNN_FOLDER = "runs/segment/train/weights/best_ncnn_model"
    SAMPLE_IMAGE = "dataset/test/images/sample.jpg"

    model = load_ncnn_model(NCNN_FOLDER)
    hsv_cfg = create_hsv_config(min_area=350)
    leak_cfg = load_leak_bank("patchcore_normal_bank.npz", threshold=0.65)

    output = run_single_inspection(SAMPLE_IMAGE, model, hsv_cfg, leak_cfg)
    print(json.dumps(output, indent=2))