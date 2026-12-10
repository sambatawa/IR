import atexit
import importlib
import os
import threading
from typing import Any, Collection, Optional, cast

import numpy as np
import yaml

from YoloNCNN.postprocess import (
    DEFAULT_CLASS_CONF_THRESHOLDS,
    DEFAULT_CLASS_NAMES,
    DEFAULT_IOU_THRESHOLD,
    contours_to_polygons,
    decode_mask_protos,
    edge_distance,
    get_detection_polygons,
    overlap_over_small,
    postprocess_ncnn_outputs,
    resize,
    resolve_class_thresholds,
    scale_detections,
    smooth_polygon_chaikin,
    suppress_normal_fail,
    to_int,
)

ncnn: Any = cast(Any, importlib.import_module("ncnn"))

_VULKAN_LOCK = threading.Lock()
_VULKAN_GPU_CREATED = False
_NATIVE_MODELS: list["NativeNCNNSegmentModel"] = []
_ATEXIT_REGISTERED = False


def cleanup_vulkan() -> None:
    global _VULKAN_GPU_CREATED
    for model in list(_NATIVE_MODELS):
        model.close()
    _NATIVE_MODELS.clear()
    with _VULKAN_LOCK:
        if _VULKAN_GPU_CREATED:
            ncnn.destroy_gpu_instance()
            _VULKAN_GPU_CREATED = False


def parse_metadata(model_dir: str) -> tuple[dict[int, str], tuple[int, int]]:
    meta_path = os.path.join(model_dir, "metadata.yaml")
    names = dict(DEFAULT_CLASS_NAMES)
    imgsz = (640, 640)
    if not os.path.isfile(meta_path):
        return names, imgsz

    with open(meta_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    raw_names = data.get("names")
    if isinstance(raw_names, dict) and raw_names:
        names = {int(k): str(v) for k, v in raw_names.items()}
    elif isinstance(raw_names, list) and raw_names:
        names = {idx: str(v) for idx, v in enumerate(raw_names)}

    raw_imgsz = data.get("imgsz")
    if isinstance(raw_imgsz, (list, tuple)) and len(raw_imgsz) >= 2:
        imgsz = (int(raw_imgsz[1]), int(raw_imgsz[0]))
    elif isinstance(raw_imgsz, int):
        imgsz = (int(raw_imgsz), int(raw_imgsz))
    return names, imgsz


def parse_ncnn_io(param_path: str) -> tuple[str, list[str]]:
    input_name = "in0"
    output_names: list[str] = []
    with open(param_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            if parts[0] == "Input":
                input_name = parts[4]
            else:
                bottom_n, top_n = int(parts[2]), int(parts[3])
                for blob in parts[4 + bottom_n : 4 + bottom_n + top_n]:
                    if blob.startswith("out"):
                        output_names.append(blob)
    if len(output_names) < 2:
        output_names = ["out0", "out1"]
    return input_name, output_names[:2]


class NativeNCNNSegmentModel:

    def __init__(self, model_path: str, use_vulkan: bool = True, num_threads: Optional[int] = None) -> None:
        global _VULKAN_GPU_CREATED, _ATEXIT_REGISTERED

        self.model_path = model_path
        self.param_file = os.path.join(model_path, "model.ncnn.param")
        self.bin_file = os.path.join(model_path, "model.ncnn.bin")
        self.names, self.model_size = parse_metadata(model_path)
        self.num_classes = len(self.names)
        self.input_blob, self.output_blobs = parse_ncnn_io(self.param_file)
        self.lock = threading.Lock()
        self.closed = False
        self.use_vulkan = False
        self.num_threads = int(num_threads if num_threads is not None else max(1, min(4, os.cpu_count() or 4)))
        self.backend_label = f"CPU ({self.num_threads}T)"

        self.net = ncnn.Net()
        self.net.opt.num_threads = self.num_threads
        self.net.opt.use_fp16_packed = True
        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_arithmetic = False

        if use_vulkan:
            with _VULKAN_LOCK:
                if not _VULKAN_GPU_CREATED:
                    ncnn.create_gpu_instance()
                    _VULKAN_GPU_CREATED = True
            if int(ncnn.get_gpu_count()) > 0:
                gpu_idx = int(ncnn.get_default_gpu_index())
                self.net.opt.use_vulkan_compute = True
                self.net.set_vulkan_device(gpu_idx)
                self.use_vulkan = True
                g_attr = getattr(ncnn.get_gpu_info(gpu_idx), "device_name", "")
                gpu_name = str(g_attr() if callable(g_attr) else g_attr).strip()
                self.backend_label = f"Vulkan GPU:{gpu_idx} ({gpu_name})" if gpu_name else f"Vulkan GPU:{gpu_idx}"

        if self.net.load_param(self.param_file) != 0 or self.net.load_model(self.bin_file) != 0:
            self.close()
            raise RuntimeError(f"Gagal memuat parameter/bobot NCNN dari: {model_path}")

        with _VULKAN_LOCK:
            _NATIVE_MODELS.append(self)
            if not _ATEXIT_REGISTERED:
                atexit.register(cleanup_vulkan)
                _ATEXIT_REGISTERED = True

    def forward(self, resized_bgr: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
        if self.closed:
            raise RuntimeError("NativeNCNNSegmentModel sudah ditutup.")

        h, w = resized_bgr.shape[:2]
        mat_in = ncnn.Mat.from_pixels(np.ascontiguousarray(resized_bgr), ncnn.Mat.PixelType.PIXEL_BGR2RGB, w, h)
        mat_in.substract_mean_normalize([], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])

        with self.lock:
            ex = self.net.create_extractor()
            ex.input(self.input_blob, mat_in)
            _, out0 = ex.extract(self.output_blobs[0])
            arr0 = np.array(out0, copy=True)
            arr1: Optional[np.ndarray] = None
            if len(self.output_blobs) >= 2:
                _, out1 = ex.extract(self.output_blobs[1])
                arr1 = np.array(out1, copy=True)

        if arr1 is not None and arr0.ndim == 3 and arr1.ndim == 2:
            arr0, arr1 = arr1, arr0
        return arr0, arr1

    def close(self) -> None:
        if self.closed:
            return
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.net.clear()
        with _VULKAN_LOCK:
            if self in _NATIVE_MODELS:
                _NATIVE_MODELS.remove(self)


def load_ncnn_model(model_path: str, use_vulkan: bool = True) -> NativeNCNNSegmentModel:
    param_file = os.path.join(model_path, "model.ncnn.param")
    bin_file = os.path.join(model_path, "model.ncnn.bin")
    if not (os.path.isdir(model_path) and os.path.isfile(param_file) and os.path.isfile(bin_file)):
        raise FileNotFoundError(
            f"Folder model NCNN tidak valid (wajib berisi model.ncnn.param & model.ncnn.bin): {model_path}"
        )
    native = NativeNCNNSegmentModel(model_path, use_vulkan=use_vulkan)
    print(f"[NCNN] {native.backend_label} aktif")
    return native


def infer_ncnn_raw(
    model: NativeNCNNSegmentModel,
    bgr_image: np.ndarray,
) -> tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    resized = resize(bgr_image, size=model.model_size, copy_if_same=False)
    out0, protos = model.forward(resized)
    return out0, protos, resized


def predict_ncnn(
    model: NativeNCNNSegmentModel,
    bgr_image: np.ndarray,
    conf_threshold: Optional[float] = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    include_polygons: bool = True,
    map_to_original: bool = False,
    suppress_normal_on_fail: bool = True,
    class_thresholds: Optional[dict[str, float]] = None,
    allowed_labels: Optional[Collection[str]] = None,
    continuation_boxes_by_label: Optional[dict[str, list[list[int]]]] = None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    out0, protos, resized = infer_ncnn_raw(model, bgr_image)
    detections = postprocess_ncnn_outputs(
        out0=out0,
        protos=protos,
        class_names=model.names,
        model_size=model.model_size,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        include_polygons=include_polygons,
        suppress_normal_on_fail=suppress_normal_on_fail,
        class_thresholds=class_thresholds,
        allowed_labels=allowed_labels,
        src_shape=bgr_image.shape[:2] if map_to_original else None,
        map_to_original=map_to_original,
        continuation_boxes_by_label=continuation_boxes_by_label,
    )
    if map_to_original:
        return detections, bgr_image.copy()
    return detections, resized


__all__ = [
    "DEFAULT_CLASS_CONF_THRESHOLDS",
    "DEFAULT_CLASS_NAMES",
    "DEFAULT_IOU_THRESHOLD",
    "NativeNCNNSegmentModel",
    "cleanup_vulkan",
    "contours_to_polygons",
    "decode_mask_protos",
    "edge_distance",
    "get_detection_polygons",
    "infer_ncnn_raw",
    "load_ncnn_model",
    "overlap_over_small",
    "parse_metadata",
    "parse_ncnn_io",
    "postprocess_ncnn_outputs",
    "predict_ncnn",
    "resize",
    "resolve_class_thresholds",
    "scale_detections",
    "smooth_polygon_chaikin",
    "suppress_normal_fail",
    "to_int",
]

