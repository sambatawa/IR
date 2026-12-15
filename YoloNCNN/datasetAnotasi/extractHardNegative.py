import os
import argparse
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results

BASE_ANOTASI_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DETECTION_DIR = os.path.dirname(BASE_ANOTASI_DIR)
BASE_VISION_DIR = os.path.dirname(BASE_DETECTION_DIR)
PROJECT_ROOT_DIR = os.path.dirname(BASE_VISION_DIR)

DEFAULT_NCNN_MODEL = os.path.join(BASE_DETECTION_DIR, "datasetTraining", "segmentation_custom", "weights", "best_ncnn_model")
DEFAULT_VIDEO_PATH = os.path.join(PROJECT_ROOT_DIR, "datasetMentah", "videoUji", "VID.mp4")
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT_DIR, "datasetMentah", "hard_negatives")

def to_numpy(value):
    if isinstance(value, np.ndarray):
        return value
    return value.detach().cpu().numpy()

def extract_hard_negatives(
    video_path,
    model_path,
    output_dir,
    target_class="Kemasan Robek_FAIL",
    conf=0.30,
    min_gap=8,
    
    max_frames=40,
):
    """Ekstrak frame video tempat kelas target salah terdeteksi (hard negative) untuk retraining."""
    if not os.path.exists(video_path):
        print("Video tidak ditemukan: " + video_path)
        return 0

    os.makedirs(output_dir, exist_ok=True)
    model = YOLO(model_path, task="segment")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Gagal membuka video: " + video_path)
        return 0

    video_stem = os.path.splitext(os.path.basename(video_path))[0]
    saved = 0
    frame_idx = 0
    last_saved_idx = -min_gap

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if frame_idx - last_saved_idx >= min_gap:
            res = next(iter(model.predict(source=frame, imgsz=640, conf=conf, verbose=False)), None)
            if isinstance(res, Results) and res.boxes is not None and len(res.boxes) > 0:
                classes = to_numpy(res.boxes.cls).astype(int)
                confs = to_numpy(res.boxes.conf)
                names = res.names

                target_scores = [
                    float(sc)
                    for cid, sc in zip(classes, confs)
                    if names[int(cid)] == target_class
                ]
                if target_scores:
                    max_sc = max(target_scores)
                    out_name = f"{video_stem}_f{frame_idx:04d}_fp_{max_sc:.2f}.jpg"
                    out_path = os.path.join(output_dir, out_name)
                    cv2.imwrite(out_path, frame)
                    saved += 1
                    last_saved_idx = frame_idx
                    if saved >= max_frames:
                        break

        frame_idx += 1

    cap.release()
    print(f"Selesai! Tersimpan {saved} frame hard-negative ke: {output_dir}")
    return saved


def parse_args():
    parser = argparse.ArgumentParser(description="Ekstrak frame false positive untuk dataset retraining")
    parser.add_argument("--video", type=str, default=DEFAULT_VIDEO_PATH, help="Path video uji tanpa kelas target")
    parser.add_argument("--model", type=str, default=DEFAULT_NCNN_MODEL, help="Folder model NCNN (default: best_ncnn_model)")
    parser.add_argument("--out", type=str, default=DEFAULT_OUTPUT_DIR, help="Folder tujuan simpan frame JPG")
    parser.add_argument("--target-class", type=str, default="Kemasan Robek_FAIL", help="Nama kelas FP yang dicari")
    parser.add_argument("--conf", type=float, default=0.30, help="Ambang batas deteksi kandidat FP")
    parser.add_argument("--min-gap", type=int, default=8, help="Jarak minimal antar frame yang disimpan")
    parser.add_argument("--max-frames", type=int, default=40, help="Maksimal jumlah frame yang diekstrak")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extract_hard_negatives(
        video_path=args.video,
        model_path=args.model,
        output_dir=args.out,
        target_class=args.target_class,
        conf=args.conf,
        min_gap=args.min_gap,
        max_frames=args.max_frames,
    )
