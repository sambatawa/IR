import argparse
from datetime import datetime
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
    BoxMotionFollower,
    assign_owner_track,
    build_cardboard_hull,
    commit_visible_track_status,
    create_box_tracker,
    detect_box_masks,
    get_banner_status,
    update_box_tracker,
)
from YoloNCNN.capture import DEFAULT_CAPTURE_DIR, FailCaptureManager
from YoloNCNN.ncnn_infer import load_ncnn_model, predict_ncnn
from YoloNCNN.postprocess import (
    DEFAULT_CLASS_CONF_THRESHOLDS,
    get_detection_polygons,
    resolve_class_thresholds,
    suppress_normal_fail,
)
from YoloNCNN.postprocessors import create_hsv_config, postprocess_by_defect_class
from interface_gui import close_windows, render_inspection_frame, show_preview
from station_config import (
    FALLBACK_CAMERA_INDICES,
    PRIMARY_CAM1_INDEX,
    PRIMARY_CAM2_INDEX,
    VISION_STATION_MAP,
    VisionStationSpec,
    crop_station_roi,
    format_station_summary,
    get_station_spec,
)
from website_syncdata import DEFAULT_API_URL, LiveCartonSyncTracker, WebsiteSyncClient

DEFAULT_MODEL_PATH = os.path.join(BASE_VISION_DIR, "YoloNCNN", "datasetTraining", "segmentation_custom", "weights", "best_ncnn_model")


def _get_model_size(model: Any) -> tuple[int, int]:
    ms = getattr(model, "model_size", (640, 640))
    return (int(ms[0]), int(ms[1]))


def _make_default_record_path() -> str:
    return os.path.join(PROJECT_ROOT_DIR, "recordings", f"webcam_capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")


def run_frame_detectors(
    frame_bgr: np.ndarray,
    ncnn_model: Any,
    hsv_config: dict[str, Any],
    conf_threshold: Optional[float] = None,
    enable_hsv: Optional[bool] = None,
    prev_boxes: Optional[list[list[int]]] = None,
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
    active_set = {str(lbl) for lbl in active_labels}
    need_aux_blue = ("Segel Cacat_FAIL" in active_set) and ("Kemasan Biru_FAIL" not in active_set)
    query_labels = tuple([*active_labels, "Kemasan Biru_FAIL"]) if need_aux_blue else active_labels
    thresholds = resolve_class_thresholds(conf_threshold=conf_threshold, allowed_labels=active_labels)
    query_thresholds = None
    if need_aux_blue:
        query_thresholds = dict(thresholds)
        query_thresholds["Kemasan Biru_FAIL"] = min(0.42, float(conf_threshold) if conf_threshold is not None else 0.42)

    raw_pred, base_640 = predict_ncnn(
        ncnn_model,
        frame_bgr,
        conf_threshold=None if query_thresholds is not None else conf_threshold,
        include_polygons=True,
        suppress_normal_on_fail=not need_aux_blue,
        class_thresholds=query_thresholds,
        allowed_labels=query_labels,
        continuation_boxes_by_label=continuation_boxes_by_label,
    )
    if need_aux_blue:
        aux_blue_yolo = [d for d in raw_pred if d.get("label") == "Kemasan Biru_FAIL"]
        raw_yolo = suppress_normal_fail([d for d in raw_pred if d.get("label") in active_set])
    else:
        aux_blue_yolo = []
        raw_yolo = raw_pred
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

    yolo_items, extra_visual_items = postprocess_by_defect_class(
        base_640=base_640,
        raw_yolo=raw_yolo,
        cardboard_boxes=cardboard_boxes,
        cardboard_mask=cardboard_mask,
        cardboard_hull=cardboard_hull,
        clip_mask=clip_mask,
        active_labels=active_labels,
        threshold_fn=lambda name: thresholds.get(name, 0.40),
        hsv_config=hsv_config,
        enable_hsv=use_hsv,
        enable_seal_gap=use_seal_gap,
        enable_leak_filter=use_leak_filter,
        aux_blue_yolo=aux_blue_yolo,
    )
    return {
        "station_id": spec.station_id,
        "station_code": spec.code,
        "base_640": base_640,
        "cardboard_boxes": cardboard_boxes,
        "cardboard_mask": cardboard_mask,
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
    """Single-layer lightweight temporal hysteresis per (owner_track, label).

    Uses the latest segmentation polygons directly (no pixel-grid EMA, blur, or optical flow)
    to avoid mask drag on distance/angle changes, while bridging short 1-3 tick flickers.
    """

    def __init__(
        self,
        model_size: tuple[int, int] = (640, 640),
        hold_ticks: int = 3,
        hold_sec: float = 0.30,
        min_consecutive_by_class: Optional[dict[str, int]] = None,
    ):
        self.model_w, self.model_h = int(model_size[0]), int(model_size[1])
        self.hold_ticks = max(0, int(hold_ticks))
        self.hold_sec = max(0.0, float(hold_sec))
        self._min_consecutive: dict[str, int] = {
            str(k): max(1, int(v)) for k, v in (min_consecutive_by_class or {}).items()
        }
        self._states: dict[tuple[int, str], dict[str, Any]] = {}

    def reset(self, min_consecutive_by_class: Optional[dict[str, int]] = None) -> None:
        self._states.clear()
        if min_consecutive_by_class is not None:
            self._min_consecutive = {
                str(k): max(1, int(v)) for k, v in min_consecutive_by_class.items()
            }

    def get_active_boxes(self) -> dict[str, list[list[int]]]:
        out: dict[str, list[list[int]]] = {}
        for (_oid, lbl), st in self._states.items():
            if not st.get("confirmed"):
                continue
            boxes = st.get("last_boxes")
            if boxes:
                out.setdefault(lbl, []).extend(list(b) for b in boxes)
        return out

    def _clone_and_shift_item(
        self,
        it: dict[str, Any],
        dx: float = 0.0,
        dy: float = 0.0,
        conf: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        out = dict(it)
        if conf is not None:
            out["confidence"] = float(conf)
        ix, iy = int(round(dx)), int(round(dy))
        x1, y1, x2, y2 = [int(v) for v in it["bbox"]]
        nx1 = max(0, min(self.model_w - 1, x1 + ix))
        ny1 = max(0, min(self.model_h - 1, y1 + iy))
        nx2 = max(0, min(self.model_w, x2 + ix))
        ny2 = max(0, min(self.model_h, y2 + iy))
        if (nx2 - nx1) < 2 or (ny2 - ny1) < 2:
            return None
        out["bbox"] = [nx1, ny1, nx2, ny2]
        raw_polys = get_detection_polygons(it)
        if raw_polys:
            max_x, max_y = self.model_w - 1, self.model_h - 1
            shifted_polys = [
                [[max(0, min(max_x, int(p[0]) + ix)), max(0, min(max_y, int(p[1]) + iy))] for p in poly]
                for poly in raw_polys
            ]
            out["polygons"] = shifted_polys
            out["polygon"] = shifted_polys[0]
        return out

    def update(
        self,
        display_items: list[dict[str, Any]],
        visible_tracks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        now_t = time.perf_counter()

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

        all_keys = list(dict.fromkeys(list(grouped.keys()) + list(self._states.keys())))
        stabilized: list[dict[str, Any]] = []

        for key in all_keys:
            oid, lbl = key
            tr = tracks_by_id.get(oid)
            if tr is None:
                self._states.pop(key, None)
                continue

            enter_hits = self._min_consecutive.get(lbl, 1)
            prev = self._states.get(key)
            incoming = grouped.get(key)

            if incoming:
                cur_conf = max(float(it.get("confidence", 0.0)) for it in incoming)
                hits = (int(prev["hits"]) + 1) if prev is not None else 1
                smooth_conf = ((0.60 * float(prev["conf"])) + (0.40 * cur_conf)) if prev is not None else cur_conf
                confirmed = hits >= enter_hits
                cloned = [
                    c for c in (self._clone_and_shift_item(it, 0.0, 0.0, conf=smooth_conf) for it in incoming)
                    if c is not None
                ]
                if not cloned:
                    self._states.pop(key, None)
                    continue
                self._states[key] = {
                    "items": cloned,
                    "hits": hits,
                    "miss_ticks": 0,
                    "last_seen_t": now_t,
                    "conf": smooth_conf,
                    "confirmed": confirmed,
                    "last_boxes": [list(it["bbox"]) for it in cloned],
                }
                if confirmed:
                    stabilized.extend(cloned)
                continue

            if prev is None or not prev.get("confirmed"):
                self._states.pop(key, None)
                continue

            miss_ticks = int(prev["miss_ticks"]) + 1
            sdx, sdy = tr.get("shift", (0.0, 0.0))
            sdx, sdy = float(sdx), float(sdy)
            sc_x, sc_y = tr.get("scale", (1.0, 1.0))
            move_mag = float(math.hypot(sdx, sdy))
            is_zooming = max(abs(float(sc_x) - 1.0), abs(float(sc_y) - 1.0)) >= 0.04
            eff_hold_ticks = min(1, self.hold_ticks) if (move_mag >= 12.0 or is_zooming) else self.hold_ticks

            if miss_ticks > eff_hold_ticks or (now_t - float(prev["last_seen_t"])) > self.hold_sec:
                self._states.pop(key, None)
                continue

            shifted = [
                c for c in (self._clone_and_shift_item(it, sdx, sdy) for it in prev["items"])
                if c is not None
            ]
            if not shifted:
                self._states.pop(key, None)
                continue

            prev["items"] = shifted
            prev["miss_ticks"] = miss_ticks
            prev["last_boxes"] = [list(it["bbox"]) for it in shifted]
            stabilized.extend(shifted)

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
        self._user_min_consecutive = dict(min_consecutive_by_class or {})
        merged_rules = dict(self.station_spec.min_consecutive_by_class)
        merged_rules.update(self._user_min_consecutive)
        self.box_tracker = create_box_tracker(
            source_fps=source_fps,
            exit_timeout_sec=1.00,
            min_seen_frames=2,
            miss_hold_sec=0.32,
            max_boxes=self.station_spec.max_boxes,
        )
        model_size = _get_model_size(ncnn_model)
        self._lock, self._tracker_lock = threading.Lock(), threading.Lock()
        self._work_event, self._idle_event, self._stop_event = threading.Event(), threading.Event(), threading.Event()
        self._idle_event.set()
        self._pending, self._busy, self._infer_count = None, False, 0
        self._mask_stabilizer = TemporalMaskStabilizer(
            model_size=model_size,
            hold_ticks=3,
            hold_sec=0.30,
            min_consecutive_by_class=merged_rules,
        )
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
            merged_rules = dict(new_spec.min_consecutive_by_class)
            merged_rules.update(self._user_min_consecutive)
            self._mask_stabilizer.reset(min_consecutive_by_class=merged_rules)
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
                display_items = self._mask_stabilizer.update(display_items, visible_tracks)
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


def run_camera_streams(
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
    cam_slot: int = 1,
    web_sync_url: str = DEFAULT_API_URL,
) -> Optional[int]:
    if not source_caps:
        return None
    station_spec = get_station_spec(station)
    is_single = len(source_caps) == 1
    custom_label = str(camera_label or "").strip() if is_single else ""

    raw_fps = source_caps[0].get(cv2.CAP_PROP_FPS)
    source_fps = float(raw_fps) if (raw_fps is not None and 1.0 < raw_fps <= 120.0) else 30.0
    model_w, model_h = _get_model_size(ncnn_model)
    base_ref = np.zeros((model_h, model_w, 3), dtype=np.uint8)
    fail_capture = FailCaptureManager(capture_dir=DEFAULT_CAPTURE_DIR)
    web_sync = WebsiteSyncClient(endpoint_url=web_sync_url).start() if str(web_sync_url or "").strip() else None
    live_sync = LiveCartonSyncTracker(web_sync) if web_sync is not None else None
    if web_sync is not None:
        health_tag = "ONLINE" if web_sync.check_health() else "OFFLINE (failover aktif)"
        print(f"[WEB-SYNC] {web_sync.endpoint_url} | status={health_tag}")

    streams = []
    for idx, cap in enumerate(source_caps):
        slot_i = cam_slot if is_single else (idx + 1)
        cam_spec = station_spec.get_camera(slot_i)
        streams.append({
            "cap": cap,
            "slot": slot_i,
            "station_spec": station_spec,
            "cam_spec": cam_spec,
            "base_label": custom_label or cam_spec.hud_label,
            "grabber": LatestFrameGrabber(cap).start(),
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
            "motion_follower": BoxMotionFollower(model_size=(model_w, model_h)),
        })

    writer = None
    processed, written = 0, 0
    stream_start_t, prev_fps_t, smooth_fps = None, time.perf_counter(), source_fps
    total_wall_t = time.perf_counter()
    next_station_id: Optional[int] = None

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
                    st["worker"].submit_latest(frame_roi, cam_seq)
                    state = st["worker"].get_latest_state()
                    disp_items = state["display_yolo_items"]
                    vis_tracks = st["motion_follower"].update(frame_roi, state["visible_tracks"], state["infer_count"])
                    banner, elapsed_ms = str(state["banner_status"]), float(state["infer_ms"])
                    all_items.extend(disp_items)
                    all_tracks.extend(vis_tracks)
                    max_infer_ms = max(max_infer_ms, elapsed_ms)
                    last_banner, last_tracks = banner, vis_tracks

                    active_cam = st["base_label"]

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
                        station_code=st["station_spec"].code,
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
            if live_sync is not None:
                live_sync.observe(
                    station_no=station_spec.station_id,
                    station_name=f"Station {station_spec.station_id}",
                    visible_tracks=all_tracks,
                    display_items=all_items,
                    cam1_frame=panels[0] if len(panels) >= 1 else None,
                    cam2_frame=panels[1] if len(panels) >= 2 else None,
                    inference_ms=max_infer_ms,
                )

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
                action = show_preview(display_frame=display_frame, wait_ms=1, fullscreen=fullscreen, allow_station_keys=True)
                if action == "quit":
                    break
                if action.startswith("station:"):
                    new_sid = int(action.split(":", 1)[1])
                    if new_sid != station_spec.station_id:
                        next_station_id = new_sid
                        break
    except KeyboardInterrupt:
        print("\n[STOP] Dihentikan (Ctrl+C)")

    if live_sync is not None:
        live_sync.flush_and_stop()
    fail_capture.stop()
    for st in streams:
        st["grabber"].stop()
        st["worker"].stop()
        st["cap"].release()
    if writer is not None:
        writer.release()
    if enable_preview and next_station_id is None:
        close_windows()

    wall_s = round(time.perf_counter() - total_wall_t, 2)
    dur_out = (written / source_fps) if source_fps > 0 else 0.0
    mode_tag = station_spec.code if is_single else f"{station_spec.code} (Dual-Cam)"
    sync_tag = ""
    if web_sync is not None:
        ws_st = web_sync.get_stats()
        sync_tag = f" | web_sync=sent:{ws_st['sent_count']},pending:{ws_st['failover_pending']}"
    print(f"[DONE] {mode_tag} | {processed} frame | {round(source_fps, 2)} fps | out={round(dur_out, 2)}s | wall={wall_s}s | fail_cap={fail_capture.saved_count}{sync_tag}")
    return next_station_id


def create_vision_context(model_path: Optional[str] = None, use_vulkan: bool = True) -> dict[str, Any]:
    target = model_path if model_path else DEFAULT_MODEL_PATH
    model = load_ncnn_model(target, use_vulkan=use_vulkan)
    hsv_cfg = create_hsv_config(min_area=350)
    mw, mh = _get_model_size(model)
    predict_ncnn(model, np.zeros((mh, mw, 3), dtype=np.uint8), conf_threshold=0.95, include_polygons=False)
    return {"model_path": target, "ncnn_model": model, "hsv_config": hsv_cfg}


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time webcam packaging inspection (per-station)")
    parser.add_argument("--station", type=str, default="1", help="Stasiun: 1/biru, 2/segel, 3/robek, 4/bocor (default: 1)")
    parser.add_argument("--cam-slot", type=int, default=1, help="Slot kamera pada stasiun 2-kamera (1=kiri, 2=kanan)")
    parser.add_argument("--camera", type=int, default=None, help="Override indeks webcam tunggal (memaksa mode single-cam)")
    parser.add_argument("--cameras", type=int, nargs=2, default=None, help="Jalankan dual-kamera dengan 2 indeks webcam (default: idx=0 & idx=1 DroidCam)")
    parser.add_argument("--dual-cam", action="store_true", help="Paksa mode 2 kamera (aktif otomatis bila idx=0 & idx=1 tersedia)")
    parser.add_argument("--single-cam", action="store_true", help="Paksa mode 1 kamera saja")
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
    parser.add_argument("--api-url", type=str, default=DEFAULT_API_URL, help="Endpoint API Laravel untuk sinkronisasi hasil inspeksi")
    parser.add_argument("--no-web-sync", action="store_true", help="Nonaktifkan pengiriman otomatis ke website Laravel")
    return parser.parse_args()


def open_working_usb_camera(
    preferred_index: int = 0,
    max_index: int = 6,
    exclude_indices: Optional[set[int]] = None,
    cam_id: str = "",
    fallback_indices: tuple[int, ...] = FALLBACK_CAMERA_INDICES,
    strict_index: bool = False,
):
    excluded = set(exclude_indices or ())
    if strict_index:
        order = [int(preferred_index)]
    else:
        order = [int(preferred_index)]
        for fb in fallback_indices:
            if int(fb) not in order:
                order.append(int(fb))
        for i in range(max_index):
            if i not in order:
                order.append(i)
    for idx in order:
        if idx in excluded:
            continue
        for api in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            cap = cv2.VideoCapture(idx, api)
            if not cap.isOpened():
                cap.release()
                continue
            ok, frame = False, None
            for attempt in range(20):
                r, f = cap.read()
                if r and f is not None and float(np.std(f)) > 1.0:
                    ok, frame = True, f
                    break
                if attempt < 19:
                    time.sleep(0.05)
            if ok and frame is not None:
                if idx != int(preferred_index):
                    tag = f" ({cam_id})" if cam_id else ""
                    print(f"[CAM] idx={preferred_index} gagal/hitam -> fallback ke idx={idx}{tag}")
                return cap, idx
            cap.release()
    return None, int(preferred_index)


def _configure_capture(cap) -> None:
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


def _open_camera_pair(
    preferred_indices: list[int],
    cam_ids: list[str],
    fallback_indices: tuple[int, int] = FALLBACK_CAMERA_INDICES,
) -> tuple[list[Any], list[int], bool]:
    """Buka 2 kamera sesuai indeks prioritas; jika tidak lengkap, fallback bersih ke (idx=0, idx=1 DroidCam)."""
    caps, opened_idxs, used = [], [], set()
    for idx, cid in zip(preferred_indices[:2], cam_ids[:2]):
        cap_i, actual_i = open_working_usb_camera(idx, exclude_indices=used, cam_id=cid, strict_index=True)
        if cap_i is not None:
            _configure_capture(cap_i)
            caps.append(cap_i)
            opened_idxs.append(actual_i)
            used.add(actual_i)
    if len(caps) == 2:
        return caps, opened_idxs, False

    for c in caps:
        c.release()
    if tuple(preferred_indices[:2]) == tuple(fallback_indices[:2]):
        return [], [], False

    fb_caps, fb_idxs, fb_used = [], [], set()
    for fb_idx, cid in zip(fallback_indices[:2], cam_ids[:2]):
        cap_i, actual_i = open_working_usb_camera(fb_idx, exclude_indices=fb_used, cam_id=cid, strict_index=True)
        if cap_i is not None:
            _configure_capture(cap_i)
            fb_caps.append(cap_i)
            fb_idxs.append(actual_i)
            fb_used.add(actual_i)
    if len(fb_caps) == 2:
        return fb_caps, fb_idxs, True
    for c in fb_caps:
        c.release()
    return [], [], False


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
    print("[KEY] 1: ST1 (idx=0) | 2: ST2 (idx=1 DroidCam) | 3: ST3 (2-cam) | 4: ST4 (2-cam) | ESC: keluar")

    current_station: Optional[Union[int, str, VisionStationSpec]] = station_spec
    force_single = (args.camera is not None) or bool(args.single_cam)
    while current_station is not None:
        active_spec = get_station_spec(current_station)
        if active_spec.station_id != station_spec.station_id:
            print(format_station_summary(active_spec))
            station_spec = active_spec

        # Stasiun 1 (idx=0) & Stasiun 2 (idx=1 DroidCam) = 1 kamera per window;
        # Stasiun 3 & Stasiun 4 = 2 kamera (otomatis fallback ke idx=0 & idx=1 DroidCam)
        want_dual = (not force_single) and (bool(args.cameras) or len(active_spec.cameras) >= 2)
        if want_dual:
            pair_indices = [int(args.cameras[0]), int(args.cameras[1])] if args.cameras else [c.device_index for c in active_spec.cameras[:2]]
            pair_cids = [active_spec.get_camera(i + 1).camera_id for i in range(2)]
            caps, opened_idxs, used_fb = _open_camera_pair(pair_indices, pair_cids, fallback_indices=FALLBACK_CAMERA_INDICES)
            if len(caps) == 2:
                if used_fb:
                    print(f"[CAM] Fallback {active_spec.code} -> idx={opened_idxs[0]} ({pair_cids[0]}) & idx={opened_idxs[1]} ({pair_cids[1]} / DroidCam)")
                else:
                    print(f"[CAM] Dual-cam idx={opened_idxs[0]} ({pair_cids[0]}) & idx={opened_idxs[1]} ({pair_cids[1]})")
                current_station = run_camera_streams(
                    source_caps=caps,
                    ncnn_model=ctx["ncnn_model"],
                    hsv_config=ctx["hsv_config"],
                    station=active_spec,
                    conf_threshold=args.conf,
                    min_consecutive_by_class=temporal_rules,
                    record_path=rec_path,
                    enable_preview=not args.no_preview,
                    fullscreen=not args.windowed,
                    web_sync_url="" if args.no_web_sync else args.api_url,
                )
                continue
            print("[CAM] Dual-cam (idx=0 & idx=1) tidak lengkap -> fallback single-cam")

        cam_spec = active_spec.get_camera(args.cam_slot)
        preferred_cam = args.camera if args.camera is not None else cam_spec.device_index
        fb_order = (PRIMARY_CAM2_INDEX, PRIMARY_CAM1_INDEX) if (args.cam_slot == 2 or active_spec.station_id == 2) else FALLBACK_CAMERA_INDICES
        cap, active_cam_idx = open_working_usb_camera(preferred_cam, cam_id=cam_spec.camera_id, fallback_indices=fb_order)
        if cap is None:
            print(f"[CAM] Gagal buka webcam (mulai idx={preferred_cam})")
            return
        if active_cam_idx == int(preferred_cam):
            print(f"[CAM] idx={active_cam_idx} ({cam_spec.camera_id})")
        _configure_capture(cap)

        current_station = run_camera_streams(
            source_caps=[cap],
            ncnn_model=ctx["ncnn_model"],
            hsv_config=ctx["hsv_config"],
            conf_threshold=args.conf,
            min_consecutive_by_class=temporal_rules,
            record_path=rec_path,
            enable_preview=not args.no_preview,
            fullscreen=not args.windowed,
            camera_label=args.camera_label,
            station=active_spec,
            cam_slot=args.cam_slot,
            web_sync_url="" if args.no_web_sync else args.api_url,
        )


if __name__ == "__main__":
    main()

