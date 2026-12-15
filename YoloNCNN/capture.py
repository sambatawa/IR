from datetime import datetime
import os
import queue
import re
import threading
from typing import Any, Collection, Optional

import cv2
import numpy as np

PROJECT_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CAPTURE_DIR = os.path.join(PROJECT_ROOT_DIR, "capture")


def _slug(value: str, fallback: str = "UNKNOWN") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(value or "").strip()).strip("_")
    return cleaned or fallback


def _defects_slug(defects: Optional[Collection[str]]) -> str:
    names = sorted({
        _slug(str(d).replace("_FAIL", "").replace("_PASS", "").replace(" ", ""))
        for d in (defects or ())
        if str(d).strip() and str(d).strip() != "Normal_PASS"
    })
    return "-".join(names[:3]) if names else "FAIL"


def _station_folder(station_code: str) -> str:
    match = re.search(r"station[_\s-]*(\d+)", str(station_code or ""), re.IGNORECASE)
    if match:
        return f"station_{match.group(1)}"
    return _slug(station_code, "station_unknown").lower()


def build_capture_path(
    capture_dir: str = DEFAULT_CAPTURE_DIR,
    station_code: str = "STATION_1_BIRU",
    camera_id: str = "CAM",
    defects: Optional[Collection[str]] = None,
    seq: int = 0,
) -> str:
    now = datetime.now()
    date_folder = now.strftime("%Y-%m-%d")
    ts = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]
    st_tag = _slug(station_code, "ST")
    st_folder = _station_folder(station_code)
    cam_tag = _slug(camera_id, "CAM")
    def_tag = _defects_slug(defects)
    suffix = f"_{seq}" if seq > 0 else ""
    return os.path.join(capture_dir, date_folder, st_folder, f"FAIL_{st_tag}_{cam_tag}_{def_tag}_{ts}{suffix}.jpg")


def save_fail_capture(
    frame_bgr: np.ndarray,
    capture_dir: str = DEFAULT_CAPTURE_DIR,
    station_code: str = "STATION_1_BIRU",
    camera_id: str = "CAM",
    defects: Optional[Collection[str]] = None,
    jpeg_quality: int = 92,
) -> str:
    path = build_capture_path(capture_dir, station_code, camera_id, defects)
    os.makedirs(os.path.dirname(path) or capture_dir, exist_ok=True)
    cv2.imwrite(path, frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    return path


class FailCaptureManager:
    def __init__(self, capture_dir: str = DEFAULT_CAPTURE_DIR, jpeg_quality: int = 92, maxsize: int = 32) -> None:
        self.capture_dir = str(capture_dir or DEFAULT_CAPTURE_DIR)
        self.jpeg_quality = int(jpeg_quality)
        self._lock = threading.Lock()
        self._captured_keys: set[tuple[str, int]] = set()
        self._seq = 0
        self._saved_count = 0
        self._queue: queue.Queue = queue.Queue(maxsize=max(4, int(maxsize)))
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="FailCaptureWriter", daemon=True)
        os.makedirs(self.capture_dir, exist_ok=True)
        self._thread.start()

    def _run(self) -> None:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            path, img = item
            try:
                os.makedirs(os.path.dirname(path) or self.capture_dir, exist_ok=True)
                cv2.imwrite(path, img, params)
            finally:
                self._queue.task_done()

    def reset(self) -> None:
        with self._lock:
            self._captured_keys.clear()

    def capture_if_needed(
        self,
        frame_bgr: np.ndarray,
        visible_tracks: list[dict[str, Any]],
        station_code: str,
        camera_id: str,
    ) -> Optional[str]:
        if frame_bgr is None or not visible_tracks:
            return None

        cam_key = str(camera_id or "CAM")
        new_keys: list[tuple[str, int]] = []
        new_defects: set[str] = set()
        with self._lock:
            for tr in visible_tracks:
                is_fail = tr.get("status") in ("FAIL", "REJECT") or bool(tr.get("defect_locked"))
                tkey = int(tr.get("track_key", 0))
                if not is_fail or tkey <= 0:
                    continue
                ckey = (cam_key, tkey)
                if ckey not in self._captured_keys:
                    new_keys.append(ckey)
                    new_defects.update(str(d) for d in tr.get("defects", ()) if str(d))
            if not new_keys:
                return None
            for ckey in new_keys:
                self._captured_keys.add(ckey)
            if len(self._captured_keys) > 512:
                self._captured_keys = set(sorted(self._captured_keys)[-256:])
            self._seq += 1
            path = build_capture_path(self.capture_dir, station_code, cam_key, new_defects, seq=self._seq)
            self._saved_count += 1

        try:
            self._queue.put_nowait((path, frame_bgr.copy()))
            print(f"[CAP] {os.path.basename(path)}")
            return path
        except queue.Full:
            return None

    @property
    def saved_count(self) -> int:
        with self._lock:
            return self._saved_count

    def stop(self) -> None:
        if self._stop_event.is_set():
            return
        self._stop_event.set()
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
