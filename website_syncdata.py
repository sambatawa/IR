"""Sinkronisasi non-blocking hasil inspeksi VISION ke website Laravel/MySQL.

Fitur utama:
- Konversi bounding box ``[x1, y1, x2, y2]`` ke ``{"x", "y", "w", "h"}``.
- Agregasi status per stasiun (``station_1``–``station_4``) dan status keseluruhan kardus.
- Pembentukan payload JSON per ``carton_id`` sesuai skema API Laravel ``POST /api/inspection``.
- Helper penautan / penyalinan / unggah gambar capture ke jalur ``/captures/...``.
- Pengiriman HTTP POST non-blocking via background thread agar tidak menghambat loop kamera.
- Antrean failover persisten (SQLite) dengan retry backoff otomatis saat koneksi gagal/timeout.
"""

from __future__ import annotations

from datetime import datetime
import json
import mimetypes
import os
import queue
import shutil
import sqlite3
import threading
import time
from typing import Any, Mapping, Optional, Sequence
import urllib.error
import urllib.request
import uuid

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None

try:
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    np = None


VISION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT_DIR = os.path.dirname(VISION_DIR)
DEFAULT_API_URL = os.environ.get("INSPECTION_API_URL", "http://127.0.0.1:8000/api/inspection")
DEFAULT_HEALTH_URL = os.environ.get("INSPECTION_HEALTH_URL", "http://127.0.0.1:8000/api/health")
DEFAULT_PUBLIC_CAPTURES_DIR = os.path.join(PROJECT_ROOT_DIR, "website-inspection", "public", "captures")
DEFAULT_FAILOVER_DB = os.path.join(VISION_DIR, "sync_queue", "failover_sync.db")

STATION_COUNT = 4
DUAL_CAM_STATIONS = {3, 4}
PASS_STATUS = "PASS"
FAIL_STATUS = "FAIL"
NORMAL_LABEL = "Normal_PASS"


def _local_now() -> datetime:
    return datetime.now().astimezone()


def _format_time_12h(dt: datetime) -> str:
    return dt.strftime("%I:%M:%S %p")


def _format_date_label(dt: datetime) -> str:
    return f"{dt.strftime('%B')} {dt.day}, {dt.year}"


def _parse_datetime(value: Any, fallback: Optional[datetime] = None) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone() if value.tzinfo else value.replace(tzinfo=_local_now().tzinfo)
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            return parsed.astimezone() if parsed.tzinfo else parsed.replace(tzinfo=_local_now().tzinfo)
        except ValueError:
            pass
    return fallback if fallback is not None else _local_now()


def _normalize_camera_name(camera: Any, station_no: int) -> str:
    raw = str(camera or "CAM 1").strip().upper().replace("_", " ")
    if station_no in DUAL_CAM_STATIONS and ("2" in raw or raw == "CAM2"):
        return "CAM 2"
    return "CAM 1"


def _normalize_status(status: Any, default: str = PASS_STATUS) -> str:
    text = str(status or "").strip().upper()
    if text in (FAIL_STATUS, "REJECT"):
        return FAIL_STATUS
    if text == PASS_STATUS:
        return PASS_STATUS
    return default


def generate_carton_id(sequence_no: int, when: Optional[datetime] = None) -> str:
    """Membuat ID kardus berurutan berformat ``KRD-YYYYMMDD-NNN`` (1 ID per kardus lintas 4 stasiun)."""
    dt = _parse_datetime(when)
    return f"KRD-{dt.strftime('%Y%m%d')}-{max(1, int(sequence_no)):03d}"


def bbox_xyxy_to_xywh(bbox: Any) -> dict[str, int]:
    """Konversi bounding box ``[x1, y1, x2, y2]`` (atau dict xywh) ke ``{"x", "y", "w", "h"}``."""
    if isinstance(bbox, Mapping):
        x = int(round(float(bbox.get("x", 0))))
        y = int(round(float(bbox.get("y", 0))))
        w = max(0, int(round(float(bbox.get("w", 0)))))
        h = max(0, int(round(float(bbox.get("h", 0)))))
        return {"x": x, "y": y, "w": w, "h": h}

    if isinstance(bbox, Sequence) and not isinstance(bbox, (str, bytes)) and len(bbox) >= 4:
        x1 = int(round(float(bbox[0])))
        y1 = int(round(float(bbox[1])))
        x2 = int(round(float(bbox[2])))
        y2 = int(round(float(bbox[3])))
        left, right = (x1, x2) if x1 <= x2 else (x2, x1)
        top, bottom = (y1, y2) if y1 <= y2 else (y2, y1)
        return {
            "x": left,
            "y": top,
            "w": max(0, right - left),
            "h": max(0, bottom - top),
        }

    return {"x": 0, "y": 0, "w": 0, "h": 0}


def normalize_defect_item(
    raw_defect: Mapping[str, Any],
    *,
    defect_id: int,
    station_no: int,
    station_id: Optional[int] = None,
    default_camera: str = "CAM 1",
) -> Optional[dict[str, Any]]:
    """Normalisasi satu deteksi cacat dari output VISION menjadi entri skema website."""
    defect_class = str(raw_defect.get("defect_class") or raw_defect.get("label") or "").strip()
    if not defect_class or defect_class == NORMAL_LABEL:
        return None

    st_no = max(1, min(STATION_COUNT, int(raw_defect.get("station_no") or station_no)))
    st_id = int(raw_defect.get("station_id") or station_id or st_no)
    camera = _normalize_camera_name(raw_defect.get("camera") or default_camera, st_no)
    confidence = round(max(0.0, min(1.0, float(raw_defect.get("confidence", 0.0)))), 4)
    bbox = bbox_xyxy_to_xywh(raw_defect.get("bbox"))

    return {
        "id": int(raw_defect.get("id") or defect_id),
        "station_id": st_id,
        "station_no": st_no,
        "defect_class": defect_class,
        "camera": camera,
        "confidence": confidence,
        "bbox": bbox,
    }


def aggregate_station_status(
    station_no: int,
    defects: Sequence[Mapping[str, Any]],
    explicit_status: Optional[str] = None,
) -> str:
    """Menentukan status satu stasiun (``FAIL`` jika ada cacat pada stasiun tsb atau status eksplisit FAIL)."""
    if any(int(d.get("station_no", 0)) == int(station_no) for d in defects):
        return FAIL_STATUS
    if explicit_status is not None:
        return _normalize_status(explicit_status, default=PASS_STATUS)
    return PASS_STATUS


def aggregate_carton_status(
    station_statuses: Mapping[int, str],
    defects: Sequence[Mapping[str, Any]],
) -> str:
    """Menentukan status keseluruhan kardus (``FAIL`` jika minimal 1 stasiun/cacat FAIL)."""
    if defects or any(_normalize_status(st) == FAIL_STATUS for st in station_statuses.values()):
        return FAIL_STATUS
    return PASS_STATUS


def normalize_capture_web_path(path_or_url: Optional[str]) -> Optional[str]:
    """Menormalkan path gambar capture menjadi format URL relatif ``/captures/...``."""
    if not path_or_url:
        return None
    text = str(path_or_url).strip().replace("\\", "/")
    if not text:
        return None
    if text.startswith("http://") or text.startswith("https://") or text.startswith("/captures/"):
        return text
    marker = "/captures/"
    idx = text.lower().find(marker)
    if idx >= 0:
        return "/captures/" + text[idx + len(marker) :].lstrip("/")
    return "/captures/" + text.lstrip("/")


def upload_capture_file(
    local_path: str,
    upload_url: str,
    *,
    field_name: str = "image",
    extra_fields: Optional[Mapping[str, Any]] = None,
    headers: Optional[Mapping[str, str]] = None,
    timeout_sec: float = 8.0,
) -> Optional[str]:
    """Mengunggah file gambar capture via HTTP multipart/form-data dan mengembalikan path ``/captures/...``."""
    if not local_path or not os.path.isfile(local_path) or not upload_url:
        return None

    boundary = f"----VisionSyncBoundary{uuid.uuid4().hex}"
    body_parts: list[bytes] = []

    for key, val in (extra_fields or {}).items():
        if val is None:
            continue
        body_parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
                f"{val}\r\n"
            ).encode("utf-8")
        )

    filename = os.path.basename(local_path)
    mime_type = mimetypes.guess_type(filename)[0] or "image/jpeg"
    with open(local_path, "rb") as fh:
        file_bytes = fh.read()

    body_parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    body_parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    payload = b"".join(body_parts)

    req_headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Accept": "application/json",
    }
    if headers:
        req_headers.update({str(k): str(v) for k, v in headers.items()})

    req = urllib.request.Request(upload_url, data=payload, headers=req_headers, method="POST")
    with urllib.request.urlopen(req, timeout=float(timeout_sec)) as resp:
        raw_resp = resp.read().decode("utf-8", errors="replace").strip()
        if not raw_resp:
            return None
        try:
            data = json.loads(raw_resp)
        except json.JSONDecodeError:
            return normalize_capture_web_path(raw_resp)
        if isinstance(data, Mapping):
            for key in ("image_path", "path", "url", "capture_path"):
                if data.get(key):
                    return normalize_capture_web_path(str(data[key]))
    return None


def stage_capture_image(
    source: Any,
    *,
    carton_id: str,
    station_no: int,
    camera: str = "CAM 1",
    captured_at: Optional[datetime] = None,
    public_captures_dir: str = DEFAULT_PUBLIC_CAPTURES_DIR,
    upload_url: Optional[str] = None,
    upload_headers: Optional[Mapping[str, str]] = None,
    jpeg_quality: int = 90,
    timeout_sec: float = 8.0,
) -> Optional[str]:
    """Menautkan, menyalin, atau mengunggah gambar capture ke ``/captures/<YYYY-MM-DD>/station_<N>/<file>.jpg``.

    Parameter ``source`` dapat berupa:
    - string URL relatif ``/captures/...`` (langsung dipakai),
    - path file lokal (disalin ke folder publik Laravel atau diunggah jika ``upload_url`` diset),
    - frame gambar OpenCV ``np.ndarray`` (disimpan ke JPEG lalu ditautkan/diunggah).
    """
    if source is None:
        return None

    if isinstance(source, str):
        text = source.strip()
        if not text:
            return None
        if text.startswith("/captures/") or text.startswith("http://") or text.startswith("https://"):
            return text
        if not os.path.isfile(text):
            return normalize_capture_web_path(text)

    dt = _parse_datetime(captured_at)
    date_folder = dt.strftime("%Y-%m-%d")
    st_no = max(1, min(STATION_COUNT, int(station_no)))
    st_folder = f"station_{st_no}"
    cam_tag = "cam2" if _normalize_camera_name(camera, st_no) == "CAM 2" else "cam1"
    safe_carton = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(carton_id).lower())
    filename = f"{safe_carton}_{cam_tag}.jpg"
    web_path = f"/captures/{date_folder}/{st_folder}/{filename}"

    dest_dir = os.path.join(public_captures_dir, date_folder, st_folder)
    dest_path = os.path.join(dest_dir, filename)
    staged_local_path: Optional[str] = None

    if isinstance(source, str) and os.path.isfile(source):
        os.makedirs(dest_dir, exist_ok=True)
        if os.path.abspath(source) != os.path.abspath(dest_path):
            shutil.copy2(source, dest_path)
        staged_local_path = dest_path
    elif np is not None and cv2 is not None and isinstance(source, np.ndarray) and source.size > 0:
        os.makedirs(dest_dir, exist_ok=True)
        ok = cv2.imwrite(dest_path, source, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            return None
        staged_local_path = dest_path
    else:
        return None

    if upload_url and staged_local_path:
        try:
            remote_path = upload_capture_file(
                staged_local_path,
                upload_url,
                extra_fields={
                    "carton_id": carton_id,
                    "station_no": int(station_no),
                    "camera": _normalize_camera_name(camera, station_no),
                    "date": date_folder,
                },
                headers=upload_headers,
                timeout_sec=timeout_sec,
            )
            if remote_path:
                return remote_path
        except Exception:
            pass

    return web_path


def build_carton_payload(
    carton_id: str,
    station_results: Mapping[int, Mapping[str, Any]],
    *,
    inference_ms: Optional[float] = None,
    inspected_at: Optional[datetime] = None,
    public_captures_dir: str = DEFAULT_PUBLIC_CAPTURES_DIR,
    upload_url: Optional[str] = None,
    upload_headers: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Menyusun payload JSON lengkap per ``carton_id`` untuk endpoint Laravel ``POST /api/inspection``."""
    inspected_dt = _parse_datetime(inspected_at)
    all_defects: list[dict[str, Any]] = []
    stations_payload: list[dict[str, Any]] = []
    station_status_map: dict[int, Optional[str]] = {}
    inferred_ms_values: list[float] = []
    next_defect_id = 1

    for st_no in range(1, STATION_COUNT + 1):
        raw_st = station_results.get(st_no) or station_results.get(str(st_no))  # type: ignore[arg-type]
        if not raw_st:
            station_status_map[st_no] = None
            stations_payload.append(
                {
                    "station_no": st_no,
                    "station_name": f"Station {st_no}",
                    "status": None,
                    "cam1_image_path": None,
                    "cam2_image_path": None,
                    "captured_at": None,
                    "timestamp": None,
                    "defects": [],
                }
            )
            continue

        st_captured_dt = _parse_datetime(raw_st.get("captured_at"), fallback=inspected_dt)
        st_id = int(raw_st.get("station_id") or raw_st.get("id") or st_no)
        st_name = str(raw_st.get("station_name") or f"Station {st_no}").strip()

        if raw_st.get("inference_ms") is not None:
            inferred_ms_values.append(float(raw_st["inference_ms"]))

        raw_defects = raw_st.get("defects")
        if raw_defects is None:
            raw_defects = list(raw_st.get("yolo_items") or []) + list(raw_st.get("extra_visual_items") or [])

        st_defects: list[dict[str, Any]] = []
        for raw_d in raw_defects:
            if not isinstance(raw_d, Mapping):
                continue
            norm = normalize_defect_item(
                raw_d,
                defect_id=next_defect_id,
                station_no=st_no,
                station_id=st_id,
                default_camera=str(raw_st.get("camera") or "CAM 1"),
            )
            if norm is None:
                continue
            next_defect_id += 1
            st_defects.append(norm)
            all_defects.append(norm)

        st_status = aggregate_station_status(st_no, st_defects, explicit_status=raw_st.get("status"))
        station_status_map[st_no] = st_status

        cam1_src = raw_st.get("cam1_image_path") if raw_st.get("cam1_image_path") is not None else raw_st.get("cam1_frame")
        cam2_src = raw_st.get("cam2_image_path") if raw_st.get("cam2_image_path") is not None else raw_st.get("cam2_frame")

        cam1_path = stage_capture_image(
            cam1_src,
            carton_id=carton_id,
            station_no=st_no,
            camera="CAM 1",
            captured_at=st_captured_dt,
            public_captures_dir=public_captures_dir,
            upload_url=upload_url,
            upload_headers=upload_headers,
        )
        cam2_path = (
            stage_capture_image(
                cam2_src,
                carton_id=carton_id,
                station_no=st_no,
                camera="CAM 2",
                captured_at=st_captured_dt,
                public_captures_dir=public_captures_dir,
                upload_url=upload_url,
                upload_headers=upload_headers,
            )
            if st_no in DUAL_CAM_STATIONS
            else None
        )

        stations_payload.append(
            {
                "station_no": st_no,
                "station_name": st_name,
                "status": st_status,
                "cam1_image_path": cam1_path,
                "cam2_image_path": cam2_path,
                "captured_at": st_captured_dt.isoformat(),
                "timestamp": _format_time_12h(st_captured_dt),
                "defects": st_defects,
            }
        )

    overall_status = aggregate_carton_status(station_status_map, all_defects)
    if inference_ms is not None:
        final_inference_ms = max(0, int(round(float(inference_ms))))
    elif inferred_ms_values:
        final_inference_ms = max(0, int(round(sum(inferred_ms_values) / len(inferred_ms_values))))
    else:
        final_inference_ms = 0

    return {
        "id": str(carton_id),
        "status": overall_status,
        "inference_ms": final_inference_ms,
        "station_1": station_status_map[1],
        "station_2": station_status_map[2],
        "station_3": ''
        ''[3],
        "station_4": station_status_map[4],
        "timestamp": _format_time_12h(inspected_dt),
        "date_label": _format_date_label(inspected_dt),
        "inspected_at": inspected_dt.isoformat(),
        "stations": stations_payload,
        "defects": all_defects,
    }


class CartonInspectionAggregator:
    """Mengumpulkan hasil inspeksi per stasiun (1–4) untuk satu ``carton_id`` sebelum disinkronkan."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cartons: dict[str, dict[int, dict[str, Any]]] = {}

    def record_station(
        self,
        carton_id: str,
        station_no: int,
        *,
        status: Optional[str] = None,
        defects: Optional[Sequence[Mapping[str, Any]]] = None,
        cam1_image: Any = None,
        cam2_image: Any = None,
        inference_ms: Optional[float] = None,
        captured_at: Optional[datetime] = None,
        station_name: Optional[str] = None,
    ) -> None:
        st_no = max(1, min(STATION_COUNT, int(station_no)))
        with self._lock:
            entry = self._cartons.setdefault(str(carton_id), {})
            entry[st_no] = {
                "station_no": st_no,
                "station_name": station_name or f"Station {st_no}",
                "status": status,
                "defects": list(defects or ()),
                "cam1_image_path": cam1_image,
                "cam2_image_path": cam2_image if st_no in DUAL_CAM_STATIONS else None,
                "inference_ms": inference_ms,
                "captured_at": _parse_datetime(captured_at),
            }

    def is_complete(self, carton_id: str, required_stations: Sequence[int] = (1, 2, 3, 4)) -> bool:
        with self._lock:
            entry = self._cartons.get(str(carton_id), {})
            return all(int(st) in entry for st in required_stations)

    def pop_payload(
        self,
        carton_id: str,
        *,
        inference_ms: Optional[float] = None,
        inspected_at: Optional[datetime] = None,
        public_captures_dir: str = DEFAULT_PUBLIC_CAPTURES_DIR,
        upload_url: Optional[str] = None,
        upload_headers: Optional[Mapping[str, str]] = None,
    ) -> dict[str, Any]:
        with self._lock:
            results = self._cartons.pop(str(carton_id), {})
        return build_carton_payload(
            carton_id,
            results,
            inference_ms=inference_ms,
            inspected_at=inspected_at,
            public_captures_dir=public_captures_dir,
            upload_url=upload_url,
            upload_headers=upload_headers,
        )


class LocalFailoverQueue:
    """Antrean failover persisten berbasis SQLite untuk menyimpan payload saat koneksi website gagal."""

    def __init__(self, db_path: str = DEFAULT_FAILOVER_DB) -> None:
        self.db_path = os.path.abspath(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_sync (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    carton_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    next_retry_at REAL NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_pending_retry ON pending_sync (next_retry_at, seq_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS carton_sequence (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    date_key TEXT NOT NULL,
                    seq_no INTEGER NOT NULL DEFAULT 0,
                    active_carton_id TEXT NOT NULL DEFAULT '',
                    visited_stations TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            conn.commit()

    def allocate_carton_id(self, station_no: int, when: Optional[datetime] = None) -> str:
        """Mempertahankan 1 ``carton_id`` yang sama sepanjang Stasiun 1–4 hingga semua 4 stasiun selesai."""
        st_no = max(1, min(STATION_COUNT, int(station_no)))
        dt = _parse_datetime(when)
        date_key = dt.strftime("%Y%m%d")
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT date_key, seq_no, active_carton_id, visited_stations FROM carton_sequence WHERE id = 1"
            ).fetchone()
            if row is None or str(row["date_key"]) != date_key:
                seq_no = 1
                carton_id = generate_carton_id(seq_no, dt)
                visited = [st_no]
            else:
                seq_no = int(row["seq_no"])
                carton_id = str(row["active_carton_id"] or "")
                try:
                    visited = [int(x) for x in json.loads(str(row["visited_stations"] or "[]"))]
                except Exception:
                    visited = []
                # Buat ID baru hanya bila semua 4 stasiun sudah dilalui atau stasiun ini diproses ulang untuk kardus baru
                if (not carton_id) or (len(set(visited)) >= STATION_COUNT) or (st_no in visited):
                    seq_no += 1
                    carton_id = generate_carton_id(seq_no, dt)
                    visited = [st_no]
                else:
                    visited.append(st_no)

            conn.execute(
                """
                INSERT INTO carton_sequence (id, date_key, seq_no, active_carton_id, visited_stations)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    date_key = excluded.date_key,
                    seq_no = excluded.seq_no,
                    active_carton_id = excluded.active_carton_id,
                    visited_stations = excluded.visited_stations
                """,
                (date_key, seq_no, carton_id, json.dumps(sorted(set(visited)))),
            )
            conn.commit()
            return carton_id

    def set_sequence_state(self, seq_no: int, active_carton_id: str = "", visited_stations: Sequence[int] = (), when: Optional[datetime] = None) -> None:
        dt = _parse_datetime(when)
        date_key = dt.strftime("%Y%m%d")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO carton_sequence (id, date_key, seq_no, active_carton_id, visited_stations)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    date_key = excluded.date_key,
                    seq_no = excluded.seq_no,
                    active_carton_id = excluded.active_carton_id,
                    visited_stations = excluded.visited_stations
                """,
                (date_key, max(0, int(seq_no)), str(active_carton_id), json.dumps(sorted({int(x) for x in visited_stations}))),
            )
            conn.commit()

    def enqueue(self, payload: Mapping[str, Any], error_msg: str = "", delay_sec: float = 0.0) -> int:
        now = time.time()
        carton_id = str(payload.get("id") or "")
        payload_json = json.dumps(payload, ensure_ascii=False)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO pending_sync (carton_id, payload_json, retry_count, next_retry_at, last_error, created_at)
                VALUES (?, ?, 0, ?, ?, ?)
                """,
                (carton_id, payload_json, now + max(0.0, float(delay_sec)), str(error_msg)[:400], now),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def fetch_due(self, limit: int = 10) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT seq_id, carton_id, payload_json, retry_count, last_error
                FROM pending_sync
                WHERE next_retry_at <= ?
                ORDER BY seq_id ASC
                LIMIT ?
                """,
                (now, max(1, int(limit))),
            ).fetchall()
        items: list[dict[str, Any]] = []
        for r in rows:
            items.append(
                {
                    "seq_id": int(r["seq_id"]),
                    "carton_id": str(r["carton_id"]),
                    "payload": json.loads(str(r["payload_json"])),
                    "retry_count": int(r["retry_count"]),
                    "last_error": str(r["last_error"]),
                }
            )
        return items

    def mark_success(self, seq_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM pending_sync WHERE seq_id = ?", (int(seq_id),))
            conn.commit()

    def mark_retry(self, seq_id: int, retry_count: int, delay_sec: float, error_msg: str) -> None:
        next_at = time.time() + max(1.0, float(delay_sec))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE pending_sync
                SET retry_count = ?, next_retry_at = ?, last_error = ?
                WHERE seq_id = ?
                """,
                (int(retry_count), next_at, str(error_msg)[:400], int(seq_id)),
            )
            conn.commit()

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM pending_sync").fetchone()
            return int(row["cnt"]) if row else 0


class WebsiteSyncClient:
    """Worker background non-blocking untuk sinkronisasi hasil inspeksi ke endpoint Laravel/MySQL."""

    def __init__(
        self,
        endpoint_url: str = DEFAULT_API_URL,
        *,
        health_url: str = DEFAULT_HEALTH_URL,
        upload_url: Optional[str] = None,
        public_captures_dir: str = DEFAULT_PUBLIC_CAPTURES_DIR,
        failover_db_path: str = DEFAULT_FAILOVER_DB,
        api_token: Optional[str] = None,
        timeout_sec: float = 5.0,
        max_memory_queue: int = 256,
        retry_base_sec: float = 2.0,
        retry_max_sec: float = 60.0,
        retry_poll_sec: float = 1.0,
    ) -> None:
        self.endpoint_url = str(endpoint_url).strip()
        self.health_url = str(health_url).strip()
        self.upload_url = str(upload_url).strip() if upload_url else None
        self.public_captures_dir = public_captures_dir
        self.timeout_sec = max(0.5, float(timeout_sec))
        self.retry_base_sec = max(0.5, float(retry_base_sec))
        self.retry_max_sec = max(self.retry_base_sec, float(retry_max_sec))
        self.retry_poll_sec = max(0.2, float(retry_poll_sec))

        self._headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if api_token:
            self._headers["Authorization"] = f"Bearer {api_token.strip()}"

        self._failover = LocalFailoverQueue(failover_db_path)
        self._mem_queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max(16, int(max_memory_queue)))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._stats_lock = threading.Lock()
        self._sent_count = 0
        self._fail_count = 0
        self._last_error = ""

    def start(self) -> "WebsiteSyncClient":
        """Menjalankan background thread sinkronisasi (idempoten)."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="WebsiteSyncWorker", daemon=True)
        self._thread.start()
        return self

    def stop(self, flush_timeout_sec: float = 3.0) -> None:
        """Menghentikan worker secara rapi; sisa item di memori dipindahkan ke failover lokal."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.5, float(flush_timeout_sec)))
        while True:
            try:
                item = self._mem_queue.get_nowait()
            except queue.Empty:
                break
            self._failover.enqueue(item, error_msg="Client stopped before send", delay_sec=0.0)
            self._mem_queue.task_done()

    def check_health(self) -> bool:
        """Mengecek ketersediaan endpoint ``GET /api/health`` Laravel/MySQL."""
        if not self.health_url:
            return False
        req = urllib.request.Request(self.health_url, headers={"Accept": "application/json"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return 200 <= int(resp.status) < 300
        except Exception:
            return False

    def post_payload_sync(self, payload: Mapping[str, Any]) -> tuple[bool, int, str]:
        """Mengirim satu payload JSON secara sinkron via HTTP POST; mengembalikan ``(ok, status_code, message)``."""
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.endpoint_url, data=raw, headers=self._headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                code = int(resp.status)
                body = resp.read().decode("utf-8", errors="replace")
                return (200 <= code < 300), code, body[:300]
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            return False, int(exc.code), f"HTTP {exc.code}: {err_body or exc.reason}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return False, 0, f"Network error: {exc}"

    def enqueue_payload(self, payload: Mapping[str, Any]) -> bool:
        """Memasukkan payload siap kirim ke antrean non-blocking (tidak pernah memblokir loop kamera)."""
        item = dict(payload)
        try:
            self._mem_queue.put_nowait(item)
            return True
        except queue.Full:
            self._failover.enqueue(item, error_msg="Memory queue full", delay_sec=0.0)
            return True

    def submit_carton(
        self,
        carton_id: str,
        station_results: Mapping[int, Mapping[str, Any]],
        *,
        inference_ms: Optional[float] = None,
        inspected_at: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Membentuk payload per ``carton_id`` (termasuk staging capture) lalu mengirimnya secara non-blocking."""
        payload = build_carton_payload(
            carton_id,
            station_results,
            inference_ms=inference_ms,
            inspected_at=inspected_at,
            public_captures_dir=self.public_captures_dir,
            upload_url=self.upload_url,
            upload_headers=self._headers,
        )
        self.enqueue_payload(payload)
        return payload

    def get_stats(self) -> dict[str, Any]:
        """Mengembalikan ringkasan status pengiriman dan jumlah antrean failover."""
        with self._stats_lock:
            return {
                "sent_count": self._sent_count,
                "fail_count": self._fail_count,
                "memory_pending": self._mem_queue.qsize(),
                "failover_pending": self._failover.count(),
                "last_error": self._last_error,
            }

    def _compute_backoff(self, retry_count: int) -> float:
        return min(self.retry_max_sec, self.retry_base_sec * (2 ** max(0, int(retry_count))))

    def _record_success(self) -> None:
        with self._stats_lock:
            self._sent_count += 1
            self._last_error = ""

    def _record_failure(self, err_msg: str) -> None:
        with self._stats_lock:
            self._fail_count += 1
            self._last_error = err_msg

    def _process_failover_batch(self, limit: int = 8) -> None:
        for row in self._failover.fetch_due(limit=limit):
            if self._stop_event.is_set():
                break
            ok, _code, msg = self.post_payload_sync(row["payload"])
            if ok:
                self._failover.mark_success(row["seq_id"])
                self._record_success()
            else:
                next_retry = row["retry_count"] + 1
                delay = self._compute_backoff(next_retry)
                self._failover.mark_retry(row["seq_id"], next_retry, delay, msg)
                self._record_failure(msg)
                # Hentikan batch sementara saat endpoint sedang down agar tidak membuang waktu CPU/jaringan
                break

    def _worker_loop(self) -> None:
        last_failover_check = 0.0
        while not self._stop_event.is_set():
            try:
                payload = self._mem_queue.get(timeout=self.retry_poll_sec)
            except queue.Empty:
                now = time.monotonic()
                if (now - last_failover_check) >= self.retry_poll_sec:
                    self._process_failover_batch()
                    last_failover_check = now
                continue

            ok, _code, msg = self.post_payload_sync(payload)
            self._mem_queue.task_done()
            if ok:
                self._record_success()
                self._process_failover_batch(limit=4)
                last_failover_check = time.monotonic()
            else:
                self._record_failure(msg)
                self._failover.enqueue(payload, error_msg=msg, delay_sec=self._compute_backoff(0))
                last_failover_check = time.monotonic()


class LiveCartonSyncTracker:
    """Penghubung ringan antara loop stream kamera VISION dan ``WebsiteSyncClient``.

    - Saat sebuah ``track_key`` berubah menjadi ``FAIL`` dengan deteksi cacat, langsung mengirim
      payload FAIL (+ gambar capture) sekali per kardus secara non-blocking.
    - Saat sebuah ``track_key`` berstatus ``PASS`` keluar dari kamera, langsung mengirim payload
      ``PASS`` agar counter & statistik harian di Laravel bertambah otomatis.
    """

    def __init__(self, client: WebsiteSyncClient, start_seq: int = 1) -> None:
        self.client = client
        self._lock = threading.Lock()
        self._seq = max(1, int(start_seq))
        self._active: dict[int, dict[str, Any]] = {}
        self._synced_keys: set[int] = set()

    def _next_carton_id(self, station_no: int) -> str:
        return self.client._failover.allocate_carton_id(station_no)

    def observe(
        self,
        *,
        station_no: int,
        station_name: str,
        visible_tracks: Sequence[Mapping[str, Any]],
        display_items: Sequence[Mapping[str, Any]],
        cam1_frame: Any = None,
        cam2_frame: Any = None,
        inference_ms: float = 0.0,
    ) -> None:
        st_no = max(1, min(STATION_COUNT, int(station_no)))
        present_keys: set[int] = set()
        to_send: list[tuple[str, dict[int, dict[str, Any]], float]] = []

        fail_items = [
            dict(it)
            for it in (display_items or ())
            if str(it.get("label") or "").strip() not in ("", NORMAL_LABEL)
        ]

        with self._lock:
            for tr in (visible_tracks or ()):
                tkey = int(tr.get("track_key", 0))
                if tkey <= 0:
                    continue
                present_keys.add(tkey)
                if tkey in self._synced_keys:
                    continue

                is_fail = str(tr.get("status", "")).upper() in (FAIL_STATUS, "REJECT") or bool(tr.get("defect_locked"))
                rec = self._active.setdefault(
                    tkey,
                    {
                        "carton_id": None,
                        "station_no": st_no,
                        "station_name": station_name or f"Station {st_no}",
                        "status": PASS_STATUS,
                        "defects": [],
                        "cam1_frame": None,
                        "cam2_frame": None,
                        "inference_ms": float(inference_ms),
                    },
                )
                rec["inference_ms"] = float(inference_ms)
                if cam1_frame is not None:
                    rec["cam1_frame"] = cam1_frame
                if cam2_frame is not None and st_no in DUAL_CAM_STATIONS:
                    rec["cam2_frame"] = cam2_frame

                if is_fail:
                    rec["status"] = FAIL_STATUS
                    if fail_items:
                        rec["defects"] = fail_items
                    elif tr.get("defects"):
                        rec["defects"] = [
                            {"label": str(d), "confidence": 0.85, "bbox": tr.get("bbox")}
                            for d in tr.get("defects", ())
                            if str(d).strip() and str(d).strip() != NORMAL_LABEL
                        ]
                    if rec["defects"]:
                        self._synced_keys.add(tkey)
                        finished = self._active.pop(tkey)
                        cid = finished["carton_id"] or self._next_carton_id(finished["station_no"])
                        to_send.append(
                            (
                                cid,
                                {
                                    finished["station_no"]: {
                                        "station_no": finished["station_no"],
                                        "station_name": finished["station_name"],
                                        "status": FAIL_STATUS,
                                        "defects": finished["defects"],
                                        "cam1_frame": finished["cam1_frame"].copy() if hasattr(finished["cam1_frame"], "copy") else finished["cam1_frame"],
                                        "cam2_frame": finished["cam2_frame"].copy() if hasattr(finished["cam2_frame"], "copy") else finished["cam2_frame"],
                                        "inference_ms": finished["inference_ms"],
                                    }
                                },
                                finished["inference_ms"],
                            )
                        )

            # Kardus yang keluar dari kamera & belum terkirim -> kirim status finalnya (PASS atau FAIL)
            for old_key in [k for k in list(self._active.keys()) if k not in present_keys]:
                finished = self._active.pop(old_key)
                self._synced_keys.add(old_key)
                cid = finished["carton_id"] or self._next_carton_id(finished["station_no"])
                to_send.append(
                    (
                        cid,
                        {
                            finished["station_no"]: {
                                "station_no": finished["station_no"],
                                "station_name": finished["station_name"],
                                "status": finished["status"],
                                "defects": finished["defects"],
                                "cam1_frame": finished["cam1_frame"].copy() if hasattr(finished["cam1_frame"], "copy") else finished["cam1_frame"],
                                "cam2_frame": finished["cam2_frame"].copy() if hasattr(finished["cam2_frame"], "copy") else finished["cam2_frame"],
                                "inference_ms": finished["inference_ms"],
                            }
                        },
                        finished["inference_ms"],
                    )
                )

            # Bersihkan riwayat key lama agar tidak menumpuk di memori
            if len(self._synced_keys) > 512:
                self._synced_keys.intersection_update(present_keys)

        for carton_id, st_results, inf_ms in to_send:
            self.client.submit_carton(carton_id, st_results, inference_ms=inf_ms)

    def reset(self) -> None:
        with self._lock:
            self._active.clear()
            self._synced_keys.clear()

    def flush_and_stop(self) -> None:
        self.observe(station_no=1, station_name="Station 1", visible_tracks=[], display_items=[])
        self.client.stop()

