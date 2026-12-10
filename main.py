from http.server import BaseHTTPRequestHandler, HTTPServer
import argparse
from datetime import datetime
import json
import math
import os
import queue
import sys
import threading
import time
from typing import Any, Collection, Optional, Union

import cv2
import numpy as np

BASE_VISION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT_DIR = os.path.dirname(BASE_VISION_DIR)
if BASE_VISION_DIR not in sys.path:
    sys.path.insert(0, BASE_VISION_DIR)

from YoloNCNN.box_tracker import (
    assign_owner_track,
    build_cardboard_hull,
    commit_visible_track_status,
    create_box_tracker,
    detect_box_masks,
    get_banner_status,
    update_box_tracker,
)
from YoloNCNN.capture import DEFAULT_CAPTURE_DIR, FailCaptureManager
from YoloNCNN.motion_tracker import MaskMotionTracker
from YoloNCNN.ncnn_infer import load_ncnn_model, predict_ncnn
from YoloNCNN.postprocess import (
    DEFAULT_CLASS_CONF_THRESHOLDS,
    contours_to_polygons,
    get_ellipse_kernel,
    make_polygon_detection,
    suppress_normal_fail,
)
from YoloNCNN.postprocessors import create_hsv_config, postprocess_by_defect_class
from interface_gui import close_windows, render_inspection_frame, show_preview
from station_config import (
    DEFAULT_VISION_STATIONS,
    VISION_STATION_MAP,
    VisionStationSpec,
    crop_station_roi,
    format_station_summary,
    get_station_spec,
)

DEFAULT_MODEL_PATH = os.path.join(
    BASE_VISION_DIR,
    "YoloNCNN",
    "datasetTraining",
    "segmentation_custom",
    "weights",
    "best_ncnn_model",
)
def _make_default_record_path() -> str:
    return os.path.join(
        PROJECT_ROOT_DIR,
        "recordings",
        f"webcam_capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
    )


def _apply_temporal_filter(detections: list[dict[str, Any]], filter_state: dict[str, Any]) -> list[dict[str, Any]]:
    min_map, streaks = filter_state["min_consecutive"], filter_state["streaks"]
    present = {d["label"] for d in detections}
    for lbl in min_map:
        streaks[lbl] = streaks.get(lbl, 0) + 1 if lbl in present else 0
    return [d for d in detections if min_map.get(d["label"], 1) <= 1 or streaks.get(d["label"], 0) >= min_map.get(d["label"], 1)]


def _apply_visual_temporal_filter(
    visual_items: list[dict[str, Any]],
    filter_state: dict[str, Any],
    min_oil_visual_frames: int = 2,
) -> list[dict[str, Any]]:
    streaks = filter_state["streaks"]
    has_oil_visual = any(d.get("source") == "oil_visual" for d in visual_items)
    key = "_oil_visual"
    streaks[key] = streaks.get(key, 0) + 1 if has_oil_visual else 0
    if streaks[key] >= max(1, int(min_oil_visual_frames)):
        return visual_items
    return [d for d in visual_items if d.get("source") != "oil_visual"]


def run_frame_detectors(
    frame_bgr: np.ndarray,
    ncnn_model: Any,
    hsv_config: dict[str, Any],
    conf_threshold: Optional[float] = None,
    enable_hsv: Optional[bool] = None,
    prev_boxes: Optional[list[list[int]]] = None,
    temporal_filter: Optional[dict[str, Any]] = None,
    station: Optional[Union[int, str, VisionStationSpec]] = None,
    enable_seal_gap: Optional[bool] = None,
    enable_leak_filter: Optional[bool] = None,
    allowed_labels: Optional[Collection[str]] = None,
    continuation_boxes_by_label: Optional[dict[str, list[list[int]]]] = None,
) -> dict[str, Any]:
    spec = get_station_spec(station)
    use_hsv = spec.enable_hsv if enable_hsv is None else bool(enable_hsv)
    use_seal_gap = spec.enable_seal_gap if enable_seal_gap is None else bool(enable_seal_gap)
    use_leak_filter = spec.enable_leak_filter if enable_leak_filter is None else bool(enable_leak_filter)
    active_labels = tuple(allowed_labels) if allowed_labels is not None else spec.allowed_labels

    raw_yolo, base_640 = predict_ncnn(
        ncnn_model,
        frame_bgr,
        conf_threshold=conf_threshold,
        include_polygons=True,
        allowed_labels=active_labels,
        continuation_boxes_by_label=continuation_boxes_by_label,
    )
    cardboard_boxes, cardboard_mask = detect_box_masks(
        base_640,
        yolo_items=raw_yolo,
        max_boxes=spec.max_boxes,
        prev_boxes=prev_boxes,
    )
    cardboard_hull = build_cardboard_hull(cardboard_mask) if np.any(cardboard_mask) else cardboard_mask

    clip_mask = cardboard_mask
    if (not cardboard_boxes) and raw_yolo and prev_boxes:
        fallback_mask = np.zeros(base_640.shape[:2], dtype=np.uint8)
        h_640, w_640 = base_640.shape[:2]
        for pb in prev_boxes[:spec.max_boxes]:
            x1, y1, x2, y2 = [int(v) for v in pb]
            fallback_mask[max(0, y1 - 8) : min(h_640, y2 + 8), max(0, x1 - 8) : min(w_640, x2 + 8)] = 255
        if np.any(fallback_mask):
            clip_mask = fallback_mask

    def _cls_thr(name: str) -> float:
        return float(conf_threshold) if conf_threshold is not None else float(DEFAULT_CLASS_CONF_THRESHOLDS.get(name, 0.40))

    refined_yolo, extra_visual_items = postprocess_by_defect_class(
        base_640=base_640,
        raw_yolo=raw_yolo,
        cardboard_boxes=cardboard_boxes,
        cardboard_mask=cardboard_mask,
        cardboard_hull=cardboard_hull,
        clip_mask=clip_mask,
        active_labels=active_labels,
        threshold_fn=_cls_thr,
        hsv_config=hsv_config,
        enable_hsv=use_hsv,
        enable_seal_gap=use_seal_gap,
        enable_leak_filter=use_leak_filter,
    )
    yolo_items = _apply_temporal_filter(refined_yolo, temporal_filter) if temporal_filter is not None else refined_yolo
    extra_visual_items = _apply_visual_temporal_filter(extra_visual_items, temporal_filter) if temporal_filter is not None else extra_visual_items
    return {
        "station_id": spec.station_id,
        "station_code": spec.code,
        "base_640": base_640,
        "cardboard_boxes": cardboard_boxes,
        "cardboard_mask": cardboard_mask,
        "cardboard_hull": cardboard_hull,
        "yolo_items": yolo_items,
        "extra_visual_items": extra_visual_items,
    }


class LatestFrameGrabber:

    def __init__(self, cap):
        self.cap = cap
        self._lock = threading.Lock()
        self._new_event = threading.Event()
        self._stop_event = threading.Event()
        self._frame = None
        self._seq = 0
        self._ended = False
        self._thread = threading.Thread(target=self._run, name="WebcamGrabber", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _run(self):
        while not self._stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret or frame is None:
                with self._lock:
                    self._ended = True
                self._new_event.set()
                break
            with self._lock:
                self._frame = frame
                self._seq += 1
            self._new_event.set()

    def get_latest(self, last_seq=0, timeout=1.0):
        deadline = time.perf_counter() + timeout
        while True:
            with self._lock:
                if self._seq > last_seq and self._frame is not None:
                    return True, self._frame, self._seq
                if self._ended:
                    return False, None, self._seq
                self._new_event.clear()
            rem = deadline - time.perf_counter()
            if rem <= 0:
                with self._lock:
                    return (True, self._frame, self._seq) if self._frame is not None else (False, None, self._seq)
            self._new_event.wait(timeout=min(0.05, rem))

    def stop(self):
        self._stop_event.set()
        self._new_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


class AsyncVideoWriter:

    def __init__(self, writer, maxsize=90):
        self._writer = writer
        self._queue: queue.Queue = queue.Queue(maxsize=max(8, int(maxsize)))
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="AsyncVideoWriter", daemon=True)
        self._thread.start()

    def write(self, frame, copies=1) -> int:
        if self._stop_event.is_set():
            return 0
        written = 0
        for _ in range(max(1, int(copies))):
            try:
                self._queue.put_nowait(frame)
                written += 1
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                    self._queue.put_nowait(frame)
                    written += 1
                except queue.Empty:
                    pass
                except queue.Full:
                    break
        return written

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            try:
                self._writer.write(item)
            finally:
                self._queue.task_done()

    def release(self):
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._writer.release()


class TemporalMaskStabilizer:

    _SHARP_DEFECT_LABELS = ("Kemasan Robek_FAIL", "Segel Cacat_FAIL")

    def __init__(
        self,
        model_size: tuple[int, int] = (640, 640),
        work_size: tuple[int, int] = (320, 320),
        hold_ticks: int = 12,
        hold_sec: float = 1.1,
    ):
        self.model_w, self.model_h = int(model_size[0]), int(model_size[1])
        self.work_w, self.work_h = int(work_size[0]), int(work_size[1])
        self.sx_to_work, self.sy_to_work = self.work_w / float(self.model_w), self.work_h / float(self.model_h)
        self.sx_to_model, self.sy_to_model = self.model_w / float(self.work_w), self.model_h / float(self.work_h)
        self.hold_ticks = max(4, int(hold_ticks))
        self.hold_sec = max(0.5, float(hold_sec))
        self._min_contour_area = max(4.5, 10.0 * float(self.work_w * self.work_h) / float(320 * 320))
        self._k3 = get_ellipse_kernel(3)
        self._k5 = get_ellipse_kernel(5)
        self._k_cb = get_ellipse_kernel(9)
        self._states: dict[tuple[int, str], dict[str, Any]] = {}
        self._last_update_t: Optional[float] = None

    def get_active_boxes(self) -> dict[str, list[list[int]]]:
        out: dict[str, list[list[int]]] = {}
        for (_oid, lbl), st in self._states.items():
            boxes = st.get("last_boxes")
            if boxes:
                out.setdefault(lbl, []).extend(list(b) for b in boxes)
        return out

    @staticmethod
    def _warp_array_scale_shift(
        arr: np.ndarray,
        sc_x: float,
        sc_y: float,
        piv_x: float,
        piv_y: float,
        dx_w: float,
        dy_w: float,
        is_bool: bool = False,
        border_val: float = 0.0,
    ) -> np.ndarray:
        h, w = arr.shape[:2]
        tx = piv_x + dx_w - (sc_x * piv_x)
        ty = piv_y + dy_w - (sc_y * piv_y)
        mat = np.array([[sc_x, 0.0, tx], [0.0, sc_y, ty]], dtype=np.float32)
        src = arr.astype(np.uint8) if is_bool else arr.astype(np.float32)
        interp = cv2.INTER_NEAREST if is_bool else cv2.INTER_LINEAR
        warped = cv2.warpAffine(
            src,
            mat,
            (w, h),
            flags=interp,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_val,
        )
        return (warped > 0) if is_bool else warped

    @staticmethod
    def _shift_array_int(arr: np.ndarray, dx_i: int, dy_i: int, fill_val: Any = 0.0) -> np.ndarray:
        if dx_i == 0 and dy_i == 0:
            return arr
        h, w = arr.shape[:2]
        out = np.full_like(arr, fill_val)
        if abs(dx_i) >= w or abs(dy_i) >= h:
            return out
        src_x1, src_x2 = (0, w - dx_i) if dx_i >= 0 else (-dx_i, w)
        dst_x1, dst_x2 = (dx_i, w) if dx_i >= 0 else (0, w + dx_i)
        src_y1, src_y2 = (0, h - dy_i) if dy_i >= 0 else (-dy_i, h)
        dst_y1, dst_y2 = (dy_i, h) if dy_i >= 0 else (0, h + dy_i)
        out[dst_y1:dst_y2, dst_x1:dst_x2] = arr[src_y1:src_y2, src_x1:src_x2]
        return out

    def _earned_hold(self, hits: np.ndarray, is_sharp: bool) -> np.ndarray:
        if is_sharp:
            return np.where(hits >= 2.0, self.hold_sec, np.where(hits >= 1.5, self.hold_sec * 0.65, min(0.60, self.hold_sec * 0.20)))
        return np.where(hits >= 2.5, self.hold_sec, np.where(hits >= 1.5, self.hold_sec * 0.55, min(0.45, self.hold_sec * 0.22)))

    def _store_state(
        self,
        key: tuple[int, str],
        prob: np.ndarray,
        age: np.ndarray,
        hits: np.ndarray,
        active_bin: np.ndarray,
        accum_dx: float,
        accum_dy: float,
        conf: float,
        miss_ticks: int,
        label_hits: float,
        last_boxes: list[list[int]],
    ) -> None:
        self._states[key] = {
            "prob": prob,
            "age": age,
            "hits": hits,
            "active_bin": active_bin,
            "accum_dx": accum_dx,
            "accum_dy": accum_dy,
            "conf": conf,
            "miss_ticks": miss_ticks,
            "label_hits": label_hits,
            "last_boxes": last_boxes,
        }

    def _build_owner_clip(self, tr: dict[str, Any], cb_hull_work: Optional[np.ndarray], lbl: str) -> np.ndarray:
        bx1, by1, bx2, by2 = [int(v) for v in tr["bbox"]]
        pad_up = 24 if lbl == "Kemasan Biru_FAIL" else 6
        wx1 = max(0, int(round(bx1 * self.sx_to_work)) - 4)
        wy1 = max(0, int(round(by1 * self.sy_to_work)) - pad_up)
        wx2 = min(self.work_w, int(round(bx2 * self.sx_to_work)) + 4)
        wy2 = min(self.work_h, int(round(by2 * self.sy_to_work)) + 4)
        box_clip = np.zeros((self.work_h, self.work_w), dtype=np.float32)
        if wx2 > wx1 and wy2 > wy1:
            box_clip[wy1:wy2, wx1:wx2] = 1.0
        if cb_hull_work is not None and lbl != "Kemasan Biru_FAIL":
            box_area = max(1, (wx2 - wx1) * (wy2 - wy1))
            hull_in_box = int(np.count_nonzero((cb_hull_work > 0.5) & (box_clip > 0.5)))
            if (float(hull_in_box) / float(box_area)) >= 0.55:
                return box_clip * cb_hull_work
        return box_clip

    def _rasterize(self, items: list[dict[str, Any]], blur_sigma: float = 0.85) -> np.ndarray:
        canvas = np.zeros((self.work_h, self.work_w), dtype=np.uint8)
        for it in items:
            polys = it.get("polygons") or ([it["polygon"]] if it.get("polygon") else [])
            pts_list = [
                np.array(
                    [[max(0, min(self.work_w - 1, int(round(p[0] * self.sx_to_work)))), max(0, min(self.work_h - 1, int(round(p[1] * self.sy_to_work))))] for p in poly],
                    dtype=np.int32,
                )
                for poly in polys
                if poly and len(poly) >= 3
            ]
            if pts_list:
                cv2.fillPoly(canvas, pts_list, 255)
            else:
                x1, y1, x2, y2 = [int(v) for v in it["bbox"]]
                canvas[
                    max(0, int(round(y1 * self.sy_to_work))) : min(self.work_h, int(round(y2 * self.sy_to_work))),
                    max(0, int(round(x1 * self.sx_to_work))) : min(self.work_w, int(round(x2 * self.sx_to_work))),
                ] = 255
        soft = canvas.astype(np.float32) * (1.0 / 255.0)
        return cv2.GaussianBlur(soft, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma) if np.any(canvas) else soft

    def update(
        self,
        display_items: list[dict[str, Any]],
        visible_tracks: list[dict[str, Any]],
        cardboard_mask: Optional[np.ndarray] = None,
    ) -> list[dict[str, Any]]:
        now_t = time.perf_counter()
        dt = 0.10 if self._last_update_t is None else max(0.02, min(0.30, now_t - self._last_update_t))
        self._last_update_t = now_t

        if not visible_tracks:
            self._states.clear()
            return []

        tracks_by_id: dict[int, dict[str, Any]] = {}
        for idx, tr in enumerate(visible_tracks, start=1):
            oid = int(tr.get("track_key", 0)) or idx
            tracks_by_id[oid] = tr

        for key in list(self._states.keys()):
            if key[0] not in tracks_by_id:
                self._states.pop(key, None)

        grouped: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for it in display_items:
            lbl = str(it.get("label") or "").strip()
            if not lbl or lbl == "Normal_PASS":
                continue
            oid = assign_owner_track(it["bbox"], tracks_by_id, margin_px=54.0)
            if oid is not None:
                grouped.setdefault((oid, lbl), []).append(it)

        cb_hull_work = None
        if isinstance(cardboard_mask, np.ndarray) and np.any(cardboard_mask):
            cb_s = cv2.resize(cardboard_mask, (self.work_w, self.work_h), interpolation=cv2.INTER_NEAREST)
            cb_hull_work = (cv2.dilate(cb_s, self._k_cb) > 0).astype(np.float32)

        fade_factor = float(math.exp(-dt * 2.8))
        all_keys = list(dict.fromkeys(list(grouped.keys()) + list(self._states.keys())))
        stabilized: list[dict[str, Any]] = []

        for key in all_keys:
            oid, lbl = key
            tr = tracks_by_id.get(oid)
            if tr is None:
                self._states.pop(key, None)
                continue

            prev = self._states.get(key)
            incoming = grouped.get(key)
            sdx, sdy = tr.get("shift", (0.0, 0.0))
            sdx, sdy = float(sdx), float(sdy)
            sc_x, sc_y = tr.get("scale", (1.0, 1.0))
            sc_x, sc_y = float(sc_x), float(sc_y)
            scale_delta = max(abs(sc_x - 1.0), abs(sc_y - 1.0))
            move_mag = float(math.hypot(sdx, sdy))
            is_zooming = scale_delta >= 0.025
            age_step = dt * (0.80 if (move_mag >= 6.0 or is_zooming) else 1.0)

            if prev is not None:
                if is_zooming:
                    pcx, pcy = tr.get("prev_center", ((tr["bbox"][0] + tr["bbox"][2]) * 0.5, (tr["bbox"][1] + tr["bbox"][3]) * 0.5))
                    piv_x = float(pcx) * self.sx_to_work
                    piv_y = float(pcy) * self.sy_to_work
                    dx_w = float(prev["accum_dx"]) + (sdx * self.sx_to_work)
                    dy_w = float(prev["accum_dy"]) + (sdy * self.sy_to_work)
                    prob = self._warp_array_scale_shift(prev["prob"], sc_x, sc_y, piv_x, piv_y, dx_w, dy_w, is_bool=False, border_val=0.0)
                    age = self._warp_array_scale_shift(prev["age"], sc_x, sc_y, piv_x, piv_y, dx_w, dy_w, is_bool=False, border_val=99.0)
                    hits = self._warp_array_scale_shift(prev["hits"], sc_x, sc_y, piv_x, piv_y, dx_w, dy_w, is_bool=False, border_val=0.0)
                    active_bin = self._warp_array_scale_shift(prev["active_bin"], sc_x, sc_y, piv_x, piv_y, dx_w, dy_w, is_bool=True, border_val=0.0)
                    accum_dx, accum_dy = 0.0, 0.0
                else:
                    accum_dx = float(prev["accum_dx"]) + (sdx * self.sx_to_work)
                    accum_dy = float(prev["accum_dy"]) + (sdy * self.sy_to_work)
                    ix, iy = int(round(accum_dx)), int(round(accum_dy))
                    if ix != 0 or iy != 0:
                        prob = self._shift_array_int(prev["prob"], ix, iy, 0.0)
                        age = self._shift_array_int(prev["age"], ix, iy, 99.0)
                        hits = self._shift_array_int(prev["hits"], ix, iy, 0.0)
                        active_bin = self._shift_array_int(prev["active_bin"], ix, iy, False)
                        accum_dx -= float(ix)
                        accum_dy -= float(iy)
                    else:
                        prob = prev["prob"].copy()
                        age = prev["age"].copy()
                        hits = prev["hits"].copy()
                        active_bin = prev["active_bin"].copy()
                miss_ticks = int(prev["miss_ticks"])
                label_hits = float(prev.get("label_hits", 1.0))
            else:
                prob = None
                age = None
                hits = None
                active_bin = None
                accum_dx, accum_dy = 0.0, 0.0
                miss_ticks = 0
                label_hits = 0.0

            is_sharp_defect = lbl in self._SHARP_DEFECT_LABELS
            if incoming:
                cur_soft = self._rasterize(incoming, blur_sigma=0.65 if is_sharp_defect else 0.85)
                cur_conf = max(float(it.get("confidence", 0.0)) for it in incoming)
                det_px = cur_soft >= (0.32 if is_sharp_defect else 0.35)
                label_hits = min(8.0, label_hits + 1.0)
                inherit_hits = min(3.0, label_hits)
                if prob is None:
                    prob = cur_soft
                    age = np.zeros_like(prob)
                    hits = np.where(det_px, inherit_hits, 0.0).astype(np.float32)
                    active_bin = np.zeros(prob.shape, dtype=bool)
                    new_conf = cur_conf
                    accum_dx, accum_dy = 0.0, 0.0
                else:
                    prev_nz = prob >= 0.35
                    cur_cnt = int(np.count_nonzero(det_px))
                    mask_shift_w = 0.0
                    if cur_cnt > 0 and np.any(prev_nz):
                        py_m, px_m = np.nonzero(prev_nz)
                        cy_m, cx_m = np.nonzero(det_px)
                        mdx_i = int(round(float(np.mean(cx_m)) - float(np.mean(px_m))))
                        mdy_i = int(round(float(np.mean(cy_m)) - float(np.mean(py_m))))
                        mask_shift_w = float(math.hypot(mdx_i, mdy_i))
                        if mask_shift_w >= 2.0:
                            prob = self._shift_array_int(prob, mdx_i, mdy_i, 0.0)
                            age = self._shift_array_int(age, mdx_i, mdy_i, 99.0)
                            hits = self._shift_array_int(hits, mdx_i, mdy_i, 0.0)
                            active_bin = self._shift_array_int(active_bin, mdx_i, mdy_i, False)
                            accum_dx, accum_dy = 0.0, 0.0

                    ov_ratio = float(np.count_nonzero((prob >= 0.35) & det_px)) / float(max(1, cur_cnt))
                    visual_shift = (move_mag >= 3.0) or is_zooming or (mask_shift_w >= 2.0) or (ov_ratio < 0.82)
                    alpha_up = 0.92 if visual_shift else (0.58 if is_sharp_defect else 0.48)
                    ema_up = ((1.0 - alpha_up) * prob) + (alpha_up * cur_soft)
                    age = np.where(det_px, 0.0, age + age_step)
                    hits = np.where(det_px, np.minimum(8.0, np.maximum(hits + 1.0, inherit_hits)), hits)
                    earned_hold = self._earned_hold(hits, is_sharp_defect)
                    in_hold = age <= earned_hold
                    if visual_shift:
                        missed_prob = prob * 0.16
                        hits = np.where(det_px, hits, hits * 0.55)
                        prob = np.where(det_px, np.maximum(cur_soft, ema_up), missed_prob)
                    else:
                        missed_prob = np.where(in_hold, prob * 0.999, prob * fade_factor)
                        hits = np.where((~det_px) & (~in_hold), hits * 0.90, hits)
                        prob = np.where(det_px, np.maximum(prob * 0.96, ema_up), missed_prob)
                    new_conf = (0.75 * float(prev["conf"])) + (0.25 * cur_conf)
                miss_ticks = 0
            else:
                if prob is None or prev is None:
                    self._states.pop(key, None)
                    continue
                miss_ticks += 1
                age = age + age_step
                earned_hold = self._earned_hold(hits, is_sharp_defect)
                in_hold = (not (miss_ticks >= 3 and (move_mag >= 5.0 or is_zooming))) and ((age <= earned_hold) | ((hits >= 2.0) & (miss_ticks <= self.hold_ticks)))
                prob = np.where(in_hold, prob * 0.999, prob * fade_factor)
                hits = np.where(in_hold, hits, hits * 0.90)
                if miss_ticks > self.hold_ticks:
                    label_hits = max(0.0, label_hits * 0.92)
                new_conf = float(prev["conf"])

            owner_clip = self._build_owner_clip(tr, None if (is_zooming or move_mag >= 6.0) else cb_hull_work, lbl)
            prob = prob * owner_clip
            hits = hits * owner_clip
            if float(np.max(prob)) < (0.30 if is_sharp_defect else 0.34):
                self._states.pop(key, None)
                continue

            smooth_sigma = 0.65 if is_sharp_defect else 0.80
            smooth_prob = cv2.GaussianBlur(prob, (0, 0), sigmaX=smooth_sigma, sigmaY=smooth_sigma)
            enter_thr = 0.42 if is_sharp_defect else 0.46
            keep_thr = 0.30 if is_sharp_defect else 0.34
            new_active = (smooth_prob >= enter_thr) | (active_bin & (smooth_prob >= keep_thr))
            bin_mask = new_active.astype(np.uint8) * 255
            closed = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, self._k5)
            opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, self._k3)
            closed_cnt = int(np.count_nonzero(closed))
            keep_open_ratio = 0.60 if is_sharp_defect else 0.50
            bin_mask = opened if (closed_cnt > 0 and int(np.count_nonzero(opened)) >= int(closed_cnt * keep_open_ratio)) else closed
            min_poly_area = max(3.5, self._min_contour_area * 0.70) if is_sharp_defect else self._min_contour_area
            polys = contours_to_polygons(
                bin_mask,
                offset_x=accum_dx,
                offset_y=accum_dy,
                min_area=min_poly_area,
                scale_x=self.sx_to_model,
                scale_y=self.sy_to_model,
                limit_w=self.model_w,
                limit_h=self.model_h,
            )
            if not polys:
                if incoming:
                    self._store_state(key, prob, age, hits, new_active, accum_dx, accum_dy, new_conf, miss_ticks, label_hits, [list(it["bbox"]) for it in incoming])
                else:
                    self._states.pop(key, None)
                continue

            extracted = [make_polygon_detection(lbl, new_conf, [poly]) for poly in polys]
            self._store_state(key, prob, age, hits, bin_mask > 0, accum_dx, accum_dy, new_conf, miss_ticks, label_hits, [list(it["bbox"]) for it in extracted])
            stabilized.extend(extracted)
        return stabilized


class AsyncInferenceWorker:

    def __init__(
        self,
        ncnn_model,
        hsv_config,
        conf_threshold=None,
        min_consecutive_by_class=None,
        source_fps=30.0,
        station: Optional[Union[int, str, VisionStationSpec]] = None,
    ):
        self.ncnn_model = ncnn_model
        self.hsv_config = hsv_config
        self.conf_threshold = conf_threshold
        self.station_spec = get_station_spec(station)
        self._source_fps = float(source_fps)
        merged_rules = dict(self.station_spec.min_consecutive_by_class)
        merged_rules.update(min_consecutive_by_class or {})
        self.temporal_filter = {"min_consecutive": merged_rules, "streaks": {}}
        self.box_tracker = create_box_tracker(
            source_fps=source_fps,
            exit_timeout_sec=1.00,
            min_seen_frames=2,
            miss_hold_sec=0.32,
            max_boxes=self.station_spec.max_boxes,
        )
        model_size = tuple(getattr(ncnn_model, "model_size", (640, 640)))

        self._lock = threading.Lock()
        self._tracker_lock = threading.Lock()
        self._work_event = threading.Event()
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._stop_event = threading.Event()
        self._pending = None
        self._busy = False
        self._infer_count = 0
        self._mask_stabilizer = TemporalMaskStabilizer(model_size=model_size, work_size=(280, 280), hold_ticks=45, hold_sec=4.5)
        self._latest_state: dict[str, Any] = {
            "display_yolo_items": [],
            "visible_tracks": [],
            "banner_status": "",
            "infer_ms": 0.0,
            "infer_count": 0,
            "frame_idx": 0,
            "station_id": self.station_spec.station_id,
            "station_code": self.station_spec.code,
        }
        self._thread = threading.Thread(target=self._run, name=f"NCNNAsyncWorker-ST{self.station_spec.station_id}", daemon=True)

    def set_station(self, station: Union[int, str, VisionStationSpec]) -> VisionStationSpec:
        new_spec = get_station_spec(station)
        with self._tracker_lock:
            self.station_spec = new_spec
            self.box_tracker["max_boxes"] = max(1, int(new_spec.max_boxes))
            self.temporal_filter["streaks"].clear()
            self._mask_stabilizer._states.clear()
            for tr in self.box_tracker["active"].values():
                tr["defects"].clear()
                tr["defect_locked"] = False
                tr["status"] = "PASS"
        print(format_station_summary(new_spec))
        return new_spec

    def start(self):
        self._thread.start()
        return self

    def submit_latest(self, frame, frame_idx: int) -> None:
        with self._lock:
            self._pending = (frame, int(frame_idx))
            self._idle_event.clear()
        self._work_event.set()

    def get_latest_state(self) -> dict[str, Any]:
        with self._lock:
            return self._latest_state

    def stop(self) -> None:
        self._stop_event.set()
        self._work_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self._work_event.wait(timeout=0.1)
            if self._stop_event.is_set():
                break
            with self._lock:
                job = self._pending
                self._pending = None
                if job is None:
                    self._work_event.clear()
                    if not self._busy:
                        self._idle_event.set()
                    continue
                self._busy = True

            frame, frame_idx = job
            start_t = time.perf_counter()
            with self._tracker_lock:
                active_spec = self.station_spec
                exit_gap = int(self.box_tracker["exit_frame_gap"])
                min_seen = int(self.box_tracker["min_seen_frames"])
                prev_boxes = [
                    list(tr["bbox"])
                    for tr in self.box_tracker["active"].values()
                    if (frame_idx - tr["last_frame"]) < exit_gap
                    and (tr.get("seen_frames", 0) >= min_seen or (frame_idx - tr["last_frame"]) <= 5)
                ][:active_spec.max_boxes]
                cont_boxes = self._mask_stabilizer.get_active_boxes()
            det = run_frame_detectors(
                frame,
                self.ncnn_model,
                self.hsv_config,
                conf_threshold=self.conf_threshold,
                prev_boxes=prev_boxes,
                temporal_filter=self.temporal_filter,
                station=active_spec,
                continuation_boxes_by_label=cont_boxes,
            )

            with self._tracker_lock:
                visible_tracks = update_box_tracker(
                    tracker=self.box_tracker,
                    frame_640=det["base_640"],
                    video_frame_idx=frame_idx,
                    yolo_items=det["yolo_items"],
                    hsv_items=det["extra_visual_items"],
                    candidate_boxes=det["cardboard_boxes"],
                    defer_status=True,
                )
                extra_fail = [it["bbox"] for it in det["extra_visual_items"]] + [
                    tr["bbox"] for tr in visible_tracks if tr.get("status") in ("FAIL", "REJECT") or tr.get("defect_locked")
                ]
                display_items = suppress_normal_fail(det["yolo_items"], extra_fail_boxes=extra_fail) + det["extra_visual_items"]
                display_items = self._mask_stabilizer.update(display_items, visible_tracks, cardboard_mask=det["cardboard_hull"])
                commit_visible_track_status(self.box_tracker, visible_tracks, display_items, min_visible_ticks=2)

            tracks_snap = [
                {
                    "track_key": tr.get("track_key", 0),
                    "bbox": list(tr["bbox"]),
                    "status": tr["status"],
                    "defects": set(tr["defects"]),
                    "defect_locked": tr["defect_locked"],
                }
                for tr in visible_tracks
            ]
            with self._lock:
                self._infer_count += 1
                self._latest_state = {
                    "display_yolo_items": display_items,
                    "visible_tracks": tracks_snap,
                    "banner_status": get_banner_status(visible_tracks),
                    "infer_ms": (time.perf_counter() - start_t) * 1000.0,
                    "infer_count": self._infer_count,
                    "frame_idx": frame_idx,
                    "station_id": active_spec.station_id,
                    "station_code": active_spec.code,
                }
                self._busy = False
                if self._pending is None:
                    self._work_event.clear()
                    self._idle_event.set()


class IoTBridgeServer:

    def __init__(self, host="127.0.0.1", port=8765):
        self.host, self.port = str(host), int(port)
        self._lock = threading.Lock()
        self._snapshot = {"display_yolo_items": [], "visible_tracks": [], "banner_status": "", "elapsed_ms": 0.0}
        self._last_trigger_tag, self._last_trigger_t = "", 0.0
        self._server = None

    def update_snapshot(self, display_yolo_items, visible_tracks, banner_status, elapsed_ms) -> None:
        item_labels = [
            {"label": str(it.get("label", ""))}
            for it in (display_yolo_items or [])
            if it.get("label")
        ]
        track_views = [
            {
                "status": str(tr.get("status", "")),
                "defect_locked": bool(tr.get("defect_locked", False)),
                "defects": tuple(str(d) for d in tr.get("defects", ()) if str(d)),
            }
            for tr in (visible_tracks or [])
        ]
        with self._lock:
            self._snapshot = {
                "display_yolo_items": item_labels,
                "visible_tracks": track_views,
                "banner_status": str(banner_status or ""),
                "elapsed_ms": float(elapsed_ms or 0.0),
            }

    def get_hud_suffix(self, ttl_sec=5.0) -> str:
        with self._lock:
            return self._last_trigger_tag if (self._last_trigger_tag and (time.perf_counter() - self._last_trigger_t) <= ttl_sec) else ""

    def evaluate_station(self, station_id: int) -> dict[str, Any]:
        with self._lock:
            snap = dict(self._snapshot)
        raw_defects = {
            *{str(it.get("label", "")) for it in snap["display_yolo_items"] if it.get("label") and it.get("label") != "Normal_PASS"},
            *{str(d) for tr in snap["visible_tracks"] for d in tr.get("defects", ()) if str(d)},
        }
        try:
            st_spec = get_station_spec(int(station_id))
            target_set = set(st_spec.target_defects)
            defects = sorted(d for d in raw_defects if d in target_set)
            has_fail = bool(defects)
        except ValueError:
            defects = sorted(raw_defects)
            has_fail = any(tr.get("status") == "FAIL" or tr.get("defect_locked") for tr in snap["visible_tracks"])
        status = "FAIL" if (defects or has_fail) else "PASS"
        with self._lock:
            self._last_trigger_tag, self._last_trigger_t = f"IOT ST{station_id}:{status}", time.perf_counter()
        print(f"[IOT-BRIDGE] ST{station_id} -> {status} ({', '.join(defects) if defects else 'Normal'})")
        return {
            "station_id": int(station_id),
            "status": status,
            "defects": defects,
            "banner_status": snap["banner_status"],
            "elapsed_ms": round(float(snap["elapsed_ms"]), 2),
        }

    def start(self):
        if self.port <= 0:
            return self
        bridge_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != "/inspect":
                    self.send_response(404)
                    self.end_headers()
                    return
                n = int(self.headers.get("Content-Length", 0))
                try:
                    body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
                except ValueError:
                    body = {}
                resp = json.dumps(bridge_ref.evaluate_station(int(body.get("station_id", 1)))).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format, *args):
                return

        try:
            self._server = HTTPServer((self.host, self.port), _Handler)
            threading.Thread(target=self._server.serve_forever, name="VisionIoTBridge", daemon=True).start()
            print(f"[IOT-BRIDGE] http://{self.host}:{self.port}/inspect")
        except OSError as exc:
            print(f"[IOT-BRIDGE] Port {self.port} sibuk ({exc}) -> nonaktif")
            self._server = None
        return self

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None


def _run_camera_streams(
    source_caps: list[Any],
    ncnn_model,
    hsv_config,
    station: Optional[Union[int, str, VisionStationSpec]] = None,
    conf_threshold=None,
    min_consecutive_by_class=None,
    record_path: str = "",
    enable_preview: bool = True,
    fullscreen: bool = True,
    camera_label: str = "",
    iot_bridge_port: int = 8765,
    cam_slot: int = 1,
) -> None:
    if not source_caps:
        return
    station_spec = get_station_spec(station)
    is_single = len(source_caps) == 1
    custom_label = str(camera_label or "").strip() if is_single else ""

    raw_fps = source_caps[0].get(cv2.CAP_PROP_FPS)
    source_fps = float(raw_fps) if (raw_fps is not None and 1.0 < raw_fps <= 120.0) else 30.0
    model_w, model_h = tuple(getattr(ncnn_model, "model_size", (640, 640)))
    base_ref = np.zeros((model_h, model_w, 3), dtype=np.uint8)
    iot_bridge = IoTBridgeServer(port=iot_bridge_port).start() if iot_bridge_port > 0 else None
    fail_capture = FailCaptureManager(capture_dir=DEFAULT_CAPTURE_DIR)

    streams = []
    for idx, cap in enumerate(source_caps):
        slot_i = cam_slot if is_single else (idx + 1)
        cam_spec = station_spec.get_camera(slot_i)
        streams.append({
            "cap": cap,
            "slot": slot_i,
            "cam_spec": cam_spec,
            "base_label": custom_label or cam_spec.hud_label,
            "grabber": LatestFrameGrabber(cap).start(),
            "motion": MaskMotionTracker(model_size=(model_w, model_h)),
            "worker": AsyncInferenceWorker(
                ncnn_model,
                hsv_config,
                conf_threshold,
                min_consecutive_by_class,
                source_fps,
                station=station_spec,
            ).start(),
            "last_seq": 0,
            "frame_idx": 0,
            "last_panel": None,
        })

    writer = None
    processed, written = 0, 0
    stream_start_t, prev_fps_t, smooth_fps = None, time.perf_counter(), source_fps
    total_wall_t = time.perf_counter()

    try:
        while True:
            now_t = time.perf_counter()
            smooth_fps = 0.85 * smooth_fps + 0.15 * min(120.0, 1.0 / max(1e-6, now_t - prev_fps_t))
            prev_fps_t = now_t

            panels, all_items, all_tracks = [], [], []
            max_infer_ms, any_alive = 0.0, False
            last_banner, last_tracks = "", []

            for st in streams:
                ret, frame, cam_seq = st["grabber"].get_latest(last_seq=st["last_seq"], timeout=1.0 if is_single else 0.5)
                if ret and frame is not None:
                    any_alive = True
                    st["last_seq"] = st["frame_idx"] = cam_seq
                    frame_roi = crop_station_roi(frame, st["cam_spec"].roi_norm)
                    st["motion"].push_frame(frame_roi, cam_seq)
                    st["worker"].submit_latest(frame_roi, cam_seq)
                    state = st["worker"].get_latest_state()
                    disp_items, vis_tracks = st["motion"].align_state(state, cam_seq)
                    banner, elapsed_ms = str(state["banner_status"]), float(state["infer_ms"])
                    all_items.extend(disp_items)
                    all_tracks.extend(vis_tracks)
                    max_infer_ms = max(max_infer_ms, elapsed_ms)
                    last_banner, last_tracks = banner, vis_tracks

                    active_cam = st["base_label"]
                    if iot_bridge is not None:
                        if is_single:
                            iot_bridge.update_snapshot(disp_items, vis_tracks, banner, elapsed_ms)
                        suffix = iot_bridge.get_hud_suffix()
                        if suffix:
                            active_cam = f"{active_cam} - {suffix}"

                    panel = render_inspection_frame(
                        base_frame=base_ref,
                        yolo_items=disp_items,
                        visible_tracks=vis_tracks,
                        banner_status=banner,
                        elapsed_ms=elapsed_ms,
                        pass_label="LIVE",
                        display_frame=frame_roi,
                        fps=smooth_fps,
                        camera_label=active_cam,
                    )
                    fail_capture.capture_if_needed(
                        frame_bgr=panel,
                        visible_tracks=vis_tracks,
                        station_code=station_spec.code,
                        camera_id=st["cam_spec"].camera_id,
                    )
                    if not is_single:
                        panel = cv2.resize(panel, (640, 480), interpolation=cv2.INTER_LINEAR)
                    st["last_panel"] = panel
                    panels.append(panel)
                elif (not is_single) and st["last_panel"] is not None:
                    panels.append(st["last_panel"])

            if not any_alive or not panels:
                break
            if (not is_single) and iot_bridge is not None:
                iot_bridge.update_snapshot(all_items, all_tracks, get_banner_status(all_tracks), max_infer_ms)

            display_frame = panels[0] if len(panels) == 1 else np.hstack(panels)
            processed += 1

            if record_path and writer is None:
                os.makedirs(os.path.dirname(record_path) or ".", exist_ok=True)
                writer = AsyncVideoWriter(
                    cv2.VideoWriter(record_path, cv2.VideoWriter.fourcc(*"mp4v"), source_fps, (display_frame.shape[1], display_frame.shape[0]))
                )
            if writer is not None:
                if stream_start_t is None:
                    stream_start_t, copies = now_t, 1
                else:
                    target_w = max(written + 1, int(round((now_t - stream_start_t) * source_fps)) + 1)
                    copies = max(1, min(target_w - written, int(source_fps * 2)))
                written += writer.write(display_frame, copies=copies)

            if is_single and processed % 30 == 0:
                print(
                    f"[ST{station_spec.station_id}] f={streams[0]['frame_idx']} (#{processed}) | "
                    f"{last_banner or 'KOSONG'} | Box: {len(last_tracks)} | {round(smooth_fps, 1)} fps ({round(max_infer_ms, 1)} ms)"
                )

            if enable_preview:
                action = show_preview(display_frame=display_frame, wait_ms=1, fullscreen=fullscreen, allow_station_keys=is_single)
                if action == "quit":
                    break
                if is_single and action.startswith("station:"):
                    new_sid = int(action.split(":", 1)[1])
                    if new_sid != station_spec.station_id:
                        station_spec = streams[0]["worker"].set_station(new_sid)
                        fail_capture.reset()
                        streams[0]["cam_spec"] = station_spec.get_camera(streams[0]["slot"])
                        if not custom_label:
                            streams[0]["base_label"] = streams[0]["cam_spec"].hud_label
    except KeyboardInterrupt:
        print("\n[STOP] Dihentikan (Ctrl+C)")

    if iot_bridge is not None:
        iot_bridge.stop()
    fail_capture.stop()
    for st in streams:
        st["grabber"].stop()
        st["worker"].stop()
        st["cap"].release()
    if writer is not None:
        writer.release()
    if enable_preview:
        close_windows()

    wall_s = round(time.perf_counter() - total_wall_t, 2)
    dur_out = (written / source_fps) if source_fps > 0 else 0.0
    mode_tag = station_spec.code if is_single else f"{station_spec.code} (Dual-Cam)"
    print(f"[DONE] {mode_tag} | {processed} frame | {round(source_fps, 2)} fps | out={round(dur_out, 2)}s | wall={wall_s}s | fail_cap={fail_capture.saved_count}")


def run_stream_loop(
    source_cap,
    ncnn_model,
    hsv_config,
    conf_threshold=None,
    min_consecutive_by_class=None,
    record_path="",
    enable_preview=True,
    fullscreen=True,
    camera_label="",
    iot_bridge_port=8765,
    station: Optional[Union[int, str, VisionStationSpec]] = None,
    cam_slot: int = 1,
):
    _run_camera_streams(
        source_caps=[source_cap],
        ncnn_model=ncnn_model,
        hsv_config=hsv_config,
        station=station,
        conf_threshold=conf_threshold,
        min_consecutive_by_class=min_consecutive_by_class,
        record_path=record_path,
        enable_preview=enable_preview,
        fullscreen=fullscreen,
        camera_label=camera_label,
        iot_bridge_port=iot_bridge_port,
        cam_slot=cam_slot,
    )


def run_dual_stream_loop(
    source_caps: list[Any],
    ncnn_model,
    hsv_config,
    station: Union[int, str, VisionStationSpec],
    conf_threshold=None,
    min_consecutive_by_class=None,
    record_path="",
    enable_preview=True,
    fullscreen=True,
    iot_bridge_port=8765,
):
    _run_camera_streams(
        source_caps=source_caps,
        ncnn_model=ncnn_model,
        hsv_config=hsv_config,
        station=station,
        conf_threshold=conf_threshold,
        min_consecutive_by_class=min_consecutive_by_class,
        record_path=record_path,
        enable_preview=enable_preview,
        fullscreen=fullscreen,
        iot_bridge_port=iot_bridge_port,
    )


def create_vision_context(model_path: Optional[str] = None, use_vulkan: bool = True) -> dict[str, Any]:
    target = model_path if model_path else DEFAULT_MODEL_PATH
    model = load_ncnn_model(target, use_vulkan=use_vulkan)
    hsv_cfg = create_hsv_config(min_area=350)
    mw, mh = tuple(getattr(model, "model_size", (640, 640)))
    predict_ncnn(model, np.zeros((mh, mw, 3), dtype=np.uint8), conf_threshold=0.95, include_polygons=False)
    return {"model_path": target, "ncnn_model": model, "hsv_config": hsv_cfg}


def inspect_frame(
    frame_bgr: np.ndarray,
    ncnn_model: Any,
    hsv_config: dict[str, Any],
    enable_hsv: Optional[bool] = None,
    conf_threshold: Optional[float] = None,
    station: Optional[Union[int, str, VisionStationSpec]] = None,
) -> dict[str, Any]:
    start_t = time.perf_counter()
    spec = get_station_spec(station)
    det = run_frame_detectors(
        frame_bgr,
        ncnn_model,
        hsv_config,
        conf_threshold=conf_threshold,
        enable_hsv=enable_hsv,
        station=spec,
    )
    extra_fail = [it["bbox"] for it in det["extra_visual_items"]]
    display_items = [
        it
        for it in (suppress_normal_fail(det["yolo_items"], extra_fail_boxes=extra_fail) + det["extra_visual_items"])
        if str(it.get("label") or "").strip() != "Normal_PASS"
    ]
    defects = sorted({str(it.get("label", "")) for it in display_items if it.get("label")})
    return {
        "station_id": spec.station_id,
        "station_code": spec.code,
        "status": "FAIL" if defects else "PASS",
        "defects": defects,
        "base_640": det["base_640"],
        "cardboard_boxes": det["cardboard_boxes"],
        "display_items": display_items,
        "elapsed_ms": (time.perf_counter() - start_t) * 1000.0,
    }


def inspect_station(
    station: Union[int, str, VisionStationSpec],
    captured_frames: list[tuple[str, Optional[np.ndarray]]],
    ncnn_model: Any,
    hsv_config: dict[str, Any],
    conf_threshold: Optional[float] = None,
) -> dict[str, Any]:
    spec = get_station_spec(station)
    cam_by_id = {c.camera_id: c for c in spec.cameras}
    all_defects: set[str] = set()
    total_ms = 0.0
    chosen_base = None
    chosen_items: list[dict[str, Any]] = []
    cam_results: list[dict[str, Any]] = []

    for idx, (cam_id, frame_bgr) in enumerate(captured_frames):
        if frame_bgr is None:
            continue
        cam_spec = cam_by_id.get(str(cam_id), spec.get_camera(idx + 1))
        roi_frame = crop_station_roi(frame_bgr, cam_spec.roi_norm)
        res = inspect_frame(
            frame_bgr=roi_frame,
            ncnn_model=ncnn_model,
            hsv_config=hsv_config,
            conf_threshold=conf_threshold,
            station=spec,
        )
        total_ms += float(res["elapsed_ms"])
        all_defects.update(res["defects"])
        cam_results.append({"camera_id": cam_spec.camera_id, "status": res["status"], "defects": res["defects"], "elapsed_ms": res["elapsed_ms"]})
        if chosen_base is None or res["status"] == "FAIL":
            chosen_base = res["base_640"]
            chosen_items = list(res["display_items"])

    sorted_defects = sorted(all_defects)
    return {
        "station_id": spec.station_id,
        "station_code": spec.code,
        "status": "FAIL" if sorted_defects else "PASS",
        "defects": sorted_defects,
        "cameras": cam_results,
        "base_640": chosen_base,
        "display_items": chosen_items,
        "elapsed_ms": total_ms,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time webcam packaging inspection (per-station)")
    parser.add_argument("--station", type=str, default="1", help="Stasiun: 1/biru, 2/segel, 3/robek, 4/bocor (default: 1)")
    parser.add_argument("--cam-slot", type=int, default=1, help="Slot kamera pada stasiun 2-kamera (1=kiri, 2=kanan)")
    parser.add_argument("--camera", type=int, default=None, help="Override indeks webcam tunggal (default: ikut config stasiun / 0)")
    parser.add_argument("--cameras", type=int, nargs=2, default=None, help="Jalankan dual-kamera dengan 2 indeks webcam (untuk ST3/ST4)")
    parser.add_argument("--dual-cam", action="store_true", help="Aktifkan mode 2 kamera otomatis sesuai config ST3/ST4")
    parser.add_argument("--list-stations", action="store_true", help="Tampilkan daftar stasiun & detektor lalu keluar")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Folder model NCNN")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence global (default: DEFAULT_CLASS_CONF_THRESHOLDS)")
    parser.add_argument("--robek-min-frames", type=int, default=1, help="Frame berurutan minimal untuk Kemasan Robek_FAIL")
    parser.add_argument("--record", type=str, default="", help="Path simpan rekaman output webcam")
    parser.add_argument("--no-record", action="store_true", help="Nonaktifkan penyimpanan rekaman output")
    parser.add_argument("--no-preview", action="store_true", help="Jalankan tanpa jendela preview OpenCV")
    parser.add_argument("--windowed", action="store_true", help="Tampilkan preview mode jendela biasa")
    parser.add_argument("--camera-label", type=str, default="", help="Override label kamera/stasiun pada HUD")
    parser.add_argument("--cpu", action="store_true", help="Paksa NCNN berjalan di CPU")
    parser.add_argument("--iot-port", type=int, default=8765, help="Port HTTP bridge IoT (0 untuk nonaktifkan)")
    return parser.parse_args()


def open_working_usb_camera(preferred_index: int = 0, max_index: int = 6, exclude_indices: Optional[set[int]] = None, cam_id: str = ""):
    excluded = set(exclude_indices or ())
    order = [int(preferred_index)] + [i for i in range(max_index) if i != int(preferred_index)]
    for idx in order:
        if idx in excluded:
            continue
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        if ok and frame is not None and float(np.std(frame)) > 1.0:
            if idx != int(preferred_index):
                tag = f" ({cam_id})" if cam_id else ""
                print(f"[CAM] idx={preferred_index} gagal/hitam -> fallback ke idx={idx}{tag}")
            return cap, idx
        cap.release()
    return None, int(preferred_index)


def _configure_capture(cap) -> None:
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


def main():
    args = parse_args()
    if args.list_stations:
        for sid in sorted(VISION_STATION_MAP.keys()):
            print(format_station_summary(VISION_STATION_MAP[sid]))
        return

    station_spec = get_station_spec(args.station)
    rec_path = "" if args.no_record else (args.record or _make_default_record_path())
    if rec_path:
        rec_disp = os.path.relpath(rec_path, PROJECT_ROOT_DIR).replace("\\", "/")
        print(f"[REC] Output: {rec_disp}")
    ctx = create_vision_context(model_path=args.model, use_vulkan=(not args.cpu))
    temporal_rules = {"Kemasan Robek_FAIL": max(1, args.robek_min_frames)}
    print(format_station_summary(station_spec))
    model_name = os.path.basename(os.path.normpath(args.model))
    if args.conf is not None:
        conf_str = str(args.conf)
    else:
        short_k = {
            "Kemasan Biru_FAIL": "Biru",
            "Kemasan Bocor_FAIL": "Bocor",
            "Kemasan Robek_FAIL": "Robek",
            "Normal_PASS": "Normal",
            "Segel Cacat_FAIL": "Segel",
        }
        conf_str = ", ".join(f"{short_k.get(k, k)}={v}" for k, v in DEFAULT_CLASS_CONF_THRESHOLDS.items())
    print(f"[MODEL] {model_name} | conf: {conf_str} | robek_min_frames={temporal_rules['Kemasan Robek_FAIL']}")
    print("[KEY] 1-4: stasiun | ESC: keluar")

    use_dual = bool(args.cameras) or (bool(args.dual_cam) and len(station_spec.cameras) >= 2)
    if use_dual:
        cam_indices = list(args.cameras) if args.cameras else [c.device_index for c in station_spec.cameras[:2]]
        caps, used_idxs = [], set()
        for slot_i, idx in enumerate(cam_indices):
            cid = station_spec.cameras[slot_i].camera_id if slot_i < len(station_spec.cameras) else f"CAM{slot_i + 1}"
            cap_i, actual_i = open_working_usb_camera(idx, exclude_indices=used_idxs, cam_id=cid)
            if cap_i is not None:
                _configure_capture(cap_i)
                caps.append(cap_i)
                used_idxs.add(actual_i)
                if actual_i == int(idx):
                    print(f"[CAM] Dual-cam idx={actual_i} ({cid})")
        if len(caps) >= 2:
            run_dual_stream_loop(
                source_caps=caps,
                ncnn_model=ctx["ncnn_model"],
                hsv_config=ctx["hsv_config"],
                station=station_spec,
                conf_threshold=args.conf,
                min_consecutive_by_class=temporal_rules,
                record_path=rec_path,
                enable_preview=not args.no_preview,
                fullscreen=not args.windowed,
                iot_bridge_port=args.iot_port,
            )
            return
        for c in caps:
            c.release()
        print("[CAM] Dual-cam gagal -> fallback single-cam")

    cam_spec = station_spec.get_camera(args.cam_slot)
    preferred_cam = args.camera if args.camera is not None else cam_spec.device_index
    cap, active_cam_idx = open_working_usb_camera(preferred_cam, cam_id=cam_spec.camera_id)
    if cap is None:
        print(f"[CAM] Gagal buka webcam (mulai idx={preferred_cam})")
        return
    if active_cam_idx == int(preferred_cam):
        print(f"[CAM] idx={active_cam_idx} ({cam_spec.camera_id})")
    _configure_capture(cap)

    run_stream_loop(
        source_cap=cap,
        ncnn_model=ctx["ncnn_model"],
        hsv_config=ctx["hsv_config"],
        conf_threshold=args.conf,
        min_consecutive_by_class=temporal_rules,
        record_path=rec_path,
        enable_preview=not args.no_preview,
        fullscreen=not args.windowed,
        camera_label=args.camera_label,
        iot_bridge_port=args.iot_port,
        station=station_spec,
        cam_slot=args.cam_slot,
    )


if __name__ == "__main__":
    main()

