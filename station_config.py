from dataclasses import dataclass, field
from typing import Any, Optional, Union

import numpy as np

from YoloNCNN.box_tracker import MAX_CAMERA_BOXES
from YoloNCNN.postprocess import to_int

PASS_LABEL = "Normal_PASS"
PRIMARY_CAM1_INDEX = 0 
PRIMARY_CAM2_INDEX = 1 
FALLBACK_CAMERA_INDICES: tuple[int, int] = (PRIMARY_CAM1_INDEX, PRIMARY_CAM2_INDEX)

@dataclass(frozen=True)
class VisionCameraSpec:

    camera_id: str
    device_index: int
    role: str
    hud_label: str
    roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


@dataclass(frozen=True)
class VisionStationSpec:

    station_id: int
    code: str
    display_name: str
    short_tag: str
    cameras: tuple[VisionCameraSpec, ...]
    target_defects: tuple[str, ...]
    allowed_labels: tuple[str, ...]
    enable_hsv: bool = False
    enable_seal_gap: bool = False
    enable_leak_filter: bool = False
    max_boxes: int = MAX_CAMERA_BOXES
    min_consecutive_by_class: dict[str, int] = field(default_factory=dict)

    def get_camera(self, slot: int = 1) -> VisionCameraSpec:
        idx = max(0, min(len(self.cameras) - 1, int(slot) - 1))
        return self.cameras[idx]


DEFAULT_VISION_STATIONS: tuple[VisionStationSpec, ...] = (
    VisionStationSpec(
        station_id=1,
        code="STATION_1_BIRU",
        display_name="Stasiun 1 - Kemasan Biru",
        short_tag="BIRU",
        cameras=(
            VisionCameraSpec("CAM1_S1", PRIMARY_CAM1_INDEX, "top_blue", "CAM1_STATION1 - BIRU"),
        ),
        target_defects=("Kemasan Biru_FAIL",),
        allowed_labels=("Kemasan Biru_FAIL", PASS_LABEL),
        enable_hsv=True,
        enable_seal_gap=False,
    ),
    VisionStationSpec(
        station_id=2,
        code="STATION_2_SEGEL",
        display_name="Stasiun 2 - Segel Cacat",
        short_tag="SEGEL",
        cameras=(
            VisionCameraSpec("CAM2_S2", PRIMARY_CAM2_INDEX, "top_seal", "CAM2_STATION2 - SEGEL"),
        ),
        target_defects=("Segel Cacat_FAIL",),
        allowed_labels=("Segel Cacat_FAIL", PASS_LABEL),
        enable_hsv=False,
        enable_seal_gap=True,
    ),
    VisionStationSpec(
        station_id=3,
        code="STATION_3_ROBEK",
        display_name="Stasiun 3 - Kemasan Robek",
        short_tag="ROBEK",
        cameras=(
            VisionCameraSpec("CAM1_S3", 2, "side_left_tear", "CAM1_STATION3 - ROBEK"),
            VisionCameraSpec("CAM2_S3", 3, "side_right_tear", "CAM2_STATION3 - ROBEK"),
        ),
        target_defects=("Kemasan Robek_FAIL",),
        allowed_labels=("Kemasan Robek_FAIL", PASS_LABEL),
        enable_hsv=False,
        enable_seal_gap=False,
    ),
    VisionStationSpec(
        station_id=4,
        code="STATION_4_BOCOR",
        display_name="Stasiun 4 - Kemasan Bocor",
        short_tag="BOCOR",
        cameras=(
            VisionCameraSpec("CAM1_S4", 4, "bottom_left_leak", "CAM1_STATION4 - BOCOR"),
            VisionCameraSpec("CAM2_S4", 5, "bottom_right_leak", "CAM2_STATION4 - BOCOR"),
        ),
        target_defects=("Kemasan Bocor_FAIL",),
        allowed_labels=("Kemasan Bocor_FAIL", PASS_LABEL),
        enable_hsv=False,
        enable_seal_gap=False,
        enable_leak_filter=True,
    ),
)

VISION_STATION_MAP: dict[int, VisionStationSpec] = {
    st.station_id: st for st in DEFAULT_VISION_STATIONS
}

_STATION_ALIASES: dict[str, int] = {
    "1": 1,
    "st1": 1,
    "s1": 1,
    "biru": 1,
    "station_1_biru": 1,
    "2": 2,
    "st2": 2,
    "s2": 2,
    "segel": 2,
    "station_2_segel": 2,
    "3": 3,
    "st3": 3,
    "s3": 3,
    "robek": 3,
    "station_3_robek": 3,
    "4": 4,
    "st4": 4,
    "s4": 4,
    "bocor": 4,
    "station_4_bocor": 4,
}


def get_station_spec(station: Optional[Union[int, str, VisionStationSpec]] = None) -> VisionStationSpec:
    if isinstance(station, VisionStationSpec):
        return station
    if station is None:
        return DEFAULT_VISION_STATIONS[0]
    if isinstance(station, int):
        if station in VISION_STATION_MAP:
            return VISION_STATION_MAP[station]
        raise ValueError(f"Station ID tidak dikenal: {station}. Pilih 1..4.")
    key = str(station).strip().lower()
    if key in _STATION_ALIASES:
        return VISION_STATION_MAP[_STATION_ALIASES[key]]
    raise ValueError(f"Nama/ID stasiun tidak dikenal: {station!r}. Pilih 1..4 atau biru/segel/robek/bocor.")


def crop_station_roi(
    frame_bgr: np.ndarray,
    roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> np.ndarray:
    if frame_bgr is None or not hasattr(frame_bgr, "shape"):
        return frame_bgr
    h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if h <= 1 or w <= 1:
        return frame_bgr
    rx1, ry1 = max(0.0, min(1.0, float(roi_norm[0]))), max(0.0, min(1.0, float(roi_norm[1])))
    rx2, ry2 = max(0.0, min(1.0, float(roi_norm[2]))), max(0.0, min(1.0, float(roi_norm[3])))
    if rx1 <= 0.0 and ry1 <= 0.0 and rx2 >= 1.0 and ry2 >= 1.0:
        return frame_bgr
    x1 = max(0, min(w - 1, to_int(rx1 * float(w))))
    y1 = max(0, min(h - 1, to_int(ry1 * float(h))))
    x2 = max(x1 + 1, min(w, to_int(rx2 * float(w))))
    y2 = max(y1 + 1, min(h, to_int(ry2 * float(h))))
    return frame_bgr[y1:y2, x1:x2].copy()


def format_station_summary(spec: VisionStationSpec) -> str:
    detectors = ["NCNN"]
    if spec.enable_hsv:
        detectors.append("HSV_Biru")
    if spec.enable_seal_gap:
        detectors.append("Seal_Gap/Cavity")
    if spec.enable_leak_filter:
        detectors.append("Leak_RelFilter")
    cams = ", ".join(f"{c.camera_id} (idx={c.device_index})" for c in spec.cameras)
    return (
        f"[ST{spec.station_id}] {spec.code} | Target: {', '.join(spec.target_defects)} | "
        f"MaxBox: {spec.max_boxes} | Detektor: {'+'.join(detectors)} | Cam: {cams}"
    )

