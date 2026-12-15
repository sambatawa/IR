"""
Skrip training ulang YOLOv8s-Seg khusus memperbaiki generalisasi & segmentasi mask
kelas Segel Cacat_FAIL (serta Kemasan Robek_FAIL), lalu otomatis ekspor ke NCNN.

Perbaikan dibanding training sebelumnya di trainingYOLO.ipynb:
1. Augmentasi orientasi nyata (rotasi -25..+25 derajat, perspektif, skala 0.78..1.22, flip)
   agar model tidak menghafal bentuk/sudut kaku dari foto training.
2. Penyeimbangan ulang kelas Segel Cacat_FAIL & Normal_PASS (hard-negative kardus utuh)
   supaya false positive di segel normal turun drastis.
3. Optimizer AdamW dengan lr0=0.0012 + cosine LR schedule (sebelumnya lr0=0.01 terlalu tinggi
   untuk AdamW sehingga seg_loss berfluktuasi) + copy_paste=0.15 + 80 epoch.
4. Ekspor otomatis best.pt -> best_ncnn_model siap pakai oleh VISION/main.py.

Cara jalankan:
    .venv/Scripts/python.exe VISION/YoloNCNN/datasetAnotasi/train_seg_improved.py
"""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import albumentations as A
import cv2
import numpy as np
import yaml
from ultralytics import YOLO


ANOTASI_DIR = Path(__file__).resolve().parent
YOLO_NCNN_DIR = ANOTASI_DIR.parent
VISION_DIR = YOLO_NCNN_DIR.parent
DEFAULT_DATASET_DIR = ANOTASI_DIR / "InspectionVisionModule.v6i.yolov8"
DEFAULT_AUG_DIR = YOLO_NCNN_DIR / "datasetAugV2"
DEFAULT_PROJECT_DIR = YOLO_NCNN_DIR / "datasetTraining"


def read_yolo_seg(lbl_path: Path) -> list[tuple[int, list[tuple[float, float]]]]:
    polys = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        cid = int(float(parts[0]))
        coords = [max(0.0, min(1.0, float(x))) for x in parts[1:]]
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        pts = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
        if len(pts) >= 3:
            polys.append((cid, pts))
    return polys


def polys_to_masks(polys, h: int, w: int):
    masks = []
    cids = []
    for cid, pts in polys:
        mask = np.zeros((h, w), dtype=np.uint8)
        pixel_pts = np.array([[int(px * w + 0.5), int(py * h + 0.5)] for px, py in pts], dtype=np.int32)
        cv2.fillPoly(mask, [pixel_pts], 1)
        if int(mask.sum()) >= 16:
            masks.append(mask)
            cids.append(cid)
    return masks, cids


def masks_to_yolo_lines(masks, cids, h: int, w: int) -> list[str]:
    lines = []
    for mask, cid in zip(masks, cids):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 20.0 or len(largest) < 3:
            continue
        eps = 0.002 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, eps, True)
        pts = approx[:, 0, :] if len(approx) >= 3 else largest[:, 0, :]
        if len(pts) < 3:
            continue
        coords = []
        for pt in pts:
            nx = max(0.0, min(1.0, float(pt[0]) / float(w)))
            ny = max(0.0, min(1.0, float(pt[1]) / float(h)))
            coords.append(f"{nx:.6f} {ny:.6f}")
        lines.append(f"{cid} {' '.join(coords)}")
    return lines


def build_diverse_transform(seed_val: int):
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.15),
            A.Affine(
                scale=(0.80, 1.20),
                translate_percent=(-0.08, 0.08),
                rotate=(-25, 25),
                shear=(-6, 6),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.80,
            ),
            A.Perspective(scale=(0.02, 0.06), keep_size=True, p=0.40),
            A.RandomBrightnessContrast(brightness_limit=0.22, contrast_limit=0.22, p=0.60),
            A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=16, val_shift_limit=18, p=0.45),
            A.OneOf(
                [
                    A.MotionBlur(blur_limit=(3, 5), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                ],
                p=0.25,
            ),
        ],
        seed=seed_val,
    )


def prepare_augmented_dataset(dataset_dir: Path, aug_dir: Path, target_total: int = 1600, seed: int = 42) -> Path:
    src_img_dir = dataset_dir / "train" / "images"
    src_lbl_dir = dataset_dir / "train" / "labels"
    dst_img_dir = aug_dir / "images"
    dst_lbl_dir = aug_dir / "labels"

    if aug_dir.exists():
        shutil.rmtree(aug_dir)
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    records = []
    class_totals: Counter[int] = Counter()
    for img_path in sorted(src_img_dir.glob("*.*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        if img is None or not lbl_path.exists():
            continue
        polys = read_yolo_seg(lbl_path)
        records.append((img_path, lbl_path, img, polys))
        for cid, _ in polys:
            class_totals[cid] += 1

    if not records:
        raise FileNotFoundError(f"Tidak ada gambar training ditemukan di: {src_img_dir}")

    # Beri bobot ekstra bagi Segel Cacat_FAIL (id=4), Normal_PASS (id=3), & Kemasan Robek_FAIL (id=2)
    priority_boost = {0: 1.0, 1: 1.3, 2: 1.5, 3: 1.8, 4: 1.9}
    max_c = max(class_totals.values()) if class_totals else 1
    raw_weights = []
    for _, _, _, polys in records:
        if not polys:
            raw_weights.append(1.5)
            continue
        best_w = max(
            ((max_c / max(1, class_totals[cid])) ** 0.60) * priority_boost.get(cid, 1.0)
            for cid, _ in polys
        )
        raw_weights.append(best_w)

    desired_aug = max(0, int(target_total) - len(records))
    weight_sum = max(1e-6, sum(raw_weights))
    copies_per_img = [max(2, min(10, int(desired_aug * (w / weight_sum) + 0.5))) for w in raw_weights]

    final_counts: Counter[int] = Counter()
    total_out = 0

    for idx, (img_path, lbl_path, img, polys) in enumerate(records):
        h, w = img.shape[:2]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        cv2.imwrite(str(dst_img_dir / f"{img_path.stem}.jpg"), img)
        (dst_lbl_dir / f"{img_path.stem}.txt").write_text(lbl_path.read_text(encoding="utf-8"), encoding="utf-8")
        total_out += 1
        for cid, _ in polys:
            final_counts[cid] += 1

        masks, cids = polys_to_masks(polys, h, w)
        for aug_i in range(copies_per_img[idx]):
            transform = build_diverse_transform(seed + idx * 100 + aug_i)
            if masks:
                res = transform(image=img_rgb, masks=masks)
                aug_masks = res["masks"]
            else:
                res = transform(image=img_rgb)
                aug_masks = []

            aug_bgr = cv2.cvtColor(res["image"], cv2.COLOR_RGB2BGR)
            lines = masks_to_yolo_lines(aug_masks, cids, h, w)
            for line in lines:
                final_counts[int(line.split()[0])] += 1

            out_name = f"{img_path.stem}_aug{aug_i}"
            cv2.imwrite(str(dst_img_dir / f"{out_name}.jpg"), aug_bgr)
            (dst_lbl_dir / f"{out_name}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
            total_out += 1

    orig_yaml = yaml.safe_load((dataset_dir / "data.yaml").read_text(encoding="utf-8"))
    new_yaml = {
        "train": str(dst_img_dir.resolve()).replace("\\", "/"),
        "val": str((dataset_dir / "valid" / "images").resolve()).replace("\\", "/"),
        "test": str((dataset_dir / "test" / "images").resolve()).replace("\\", "/"),
        "nc": int(orig_yaml["nc"]),
        "names": list(orig_yaml["names"]),
    }
    yaml_out = aug_dir / "data_v2.yaml"
    yaml_out.write_text(yaml.safe_dump(new_yaml, sort_keys=False), encoding="utf-8")
    print(f"[AUG] Selesai: {total_out} gambar -> {yaml_out}")
    print("[AUG] Distribusi kelas:", dict(sorted(final_counts.items())))
    return yaml_out


def main():
    parser = argparse.ArgumentParser(description="Train ulang YOLOv8s-Seg (generalization + Segel Cacat mask) & ekspor NCNN")
    parser.add_argument("--epochs", type=int, default=60, help="Jumlah epoch training (default: 60)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8 untuk GTX 1050 3GB)")
    parser.add_argument("--device", type=str, default="0", help="GPU device id atau 'cpu' (default: 0)")
    parser.add_argument("--name", type=str, default="segmentation_custom_v2", help="Nama folder output run")
    parser.add_argument("--target-aug", type=int, default=1600, help="Target total gambar augmentasi")
    parser.add_argument("--skip-aug", action="store_true", help="Gunakan datasetAugV2/data_v2.yaml yang sudah ada")
    parser.add_argument("--replace-active", action="store_true", help="Salin hasil best_ncnn_model ke segmentation_custom/weights/best_ncnn_model")
    args = parser.parse_args()

    yaml_path = DEFAULT_AUG_DIR / "data_v2.yaml"
    if not args.skip_aug or not yaml_path.exists():
        yaml_path = prepare_augmented_dataset(DEFAULT_DATASET_DIR, DEFAULT_AUG_DIR, target_total=args.target_aug)

    model = YOLO(str(VISION_DIR.parent / "yolov8s-seg.pt"))
    model.train(
        data=str(yaml_path),
        device=args.device,
        epochs=int(args.epochs),
        imgsz=640,
        batch=int(args.batch),
        optimizer="AdamW",
        lr0=0.0012,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        degrees=18.0,
        translate=0.12,
        scale=0.5,
        shear=4.0,
        perspective=0.0005,
        flipud=0.15,
        fliplr=0.5,
        mosaic=1.0,
        copy_paste=0.15,
        close_mosaic=15,
        patience=25,
        retina_masks=True,
        project=str(DEFAULT_PROJECT_DIR),
        name=args.name,
        workers=4,
    )

    best_pt = DEFAULT_PROJECT_DIR / args.name / "weights" / "best.pt"
    if best_pt.exists():
        export_model = YOLO(str(best_pt))
        ncnn_dir = Path(
            export_model.export(
                format="ncnn",
                imgsz=640,
                dynamic=False,
                simplify=True,
                half=False,
            )
        )
        print(f"[EXPORT] Model NCNN siap di: {ncnn_dir}")
        if args.replace_active:
            active_dir = DEFAULT_PROJECT_DIR / "segmentation_custom" / "weights" / "best_ncnn_model"
            backup_dir = DEFAULT_PROJECT_DIR / "segmentation_custom" / "weights" / "best_ncnn_model_backup"
            if active_dir.exists() and not backup_dir.exists():
                shutil.copytree(active_dir, backup_dir)
            if active_dir.exists():
                shutil.rmtree(active_dir)
            shutil.copytree(ncnn_dir, active_dir)
            print(f"[ACTIVE] Model aktif diperbarui: {active_dir} (backup di {backup_dir})")


if __name__ == "__main__":
    main()
