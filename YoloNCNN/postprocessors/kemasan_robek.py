from typing import Any, Optional

import cv2
import numpy as np

from YoloNCNN.box_tracker import clip_box_masks
from YoloNCNN.postprocess import get_detection_polygons, get_ellipse_kernel

LABEL = "Kemasan Robek_FAIL"

TEAR_ERODE_KSIZE = 5
TEAR_CORE_FLOOR = 0.12
TEAR_MIN_INSIDE_RATIO = 0.35
TEAR_MIN_CLIPPED_AREA = 20.0
TEAR_OPEN_KEEP_RATIO = 0.55

_K_RING_IN = get_ellipse_kernel(5)
_K_RING_OUT = get_ellipse_kernel(27)


def _is_valid_tear(bgr_640: np.ndarray, det: dict[str, Any]) -> bool:
    """Tolak false positive robek pada area lakban (coklat/glare) dan bercak datar ber-kontras rendah."""
    img_h, img_w = bgr_640.shape[:2]
    bx1, by1, bx2, by2 = [int(v) for v in det["bbox"]]
    pad = 18
    rx1, ry1 = max(0, bx1 - pad), max(0, by1 - pad)
    rx2, ry2 = min(img_w, bx2 + pad + 1), min(img_h, by2 + pad + 1)
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < 4 or rh < 4:
        return False

    cand_roi = np.zeros((rh, rw), dtype=np.uint8)
    polys = get_detection_polygons(det)
    if polys:
        off = np.array([[rx1, ry1]], dtype=np.int32)
        cv2.fillPoly(cand_roi, [np.array(p, dtype=np.int32) - off for p in polys], 255)
    else:
        cand_roi[max(0, by1 - ry1) : min(rh, by2 - ry1), max(0, bx1 - rx1) : min(rw, bx2 - rx1)] = 255

    cand_bool = cand_roi > 0
    area = int(np.count_nonzero(cand_bool))
    if area < int(TEAR_MIN_CLIPPED_AREA):
        return False

    roi_bgr = bgr_640[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    L, A, B = lab[:, :, 0], lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0

    ring = cv2.subtract(cv2.dilate(cand_roi, _K_RING_OUT), cv2.dilate(cand_roi, _K_RING_IN)) > 0
    has_ring = int(np.count_nonzero(ring)) >= 20

    abs_glare = (V >= 200.0) & (S <= 58.0)
    if has_ring:
        L_ring = float(np.median(L[ring]))
        V_ring = float(np.median(V[ring]))
        S_ring = float(np.median(S[ring]))
        rel_glare = (
            (V >= max(185.0, V_ring + 22.0))
            & (L >= L_ring + 8.0)
            & (S <= min(58.0, max(35.0, S_ring - 8.0)))
        )
        glare_px = abs_glare | rel_glare
        dark_px = (V <= 75.0) | ((L_ring - L) >= 28.0)
    else:
        glare_px = abs_glare
        dark_px = V <= 75.0

    tape_px = (
        (H >= 10.0) & (H <= 24.0) & (S >= 95.0) & (V >= 55.0)
        & (A >= 3.0) & (A <= 24.0) & (B >= 18.0) & (B > A)
    )

    glare_ratio = float(np.mean(glare_px[cand_bool]))
    tape_in = float(np.mean(tape_px[cand_bool]))
    tape_ring = float(np.mean(tape_px[ring])) if has_ring else 0.0
    dark_ratio = float(np.mean(dark_px[cand_bool]))

    # 1. Tolak pantulan cahaya (glare) pada lakban atau permukaan mengilap tanpa celah robek gelap
    if glare_ratio >= 0.12 and (tape_in >= 0.08 or tape_ring >= 0.10 or (glare_ratio >= 0.28 and dark_ratio < 0.08)):
        return False

    # 2. Tolak kandidat yang berada di atas lakban utuh tanpa bukti robekan gelap
    if (tape_in >= 0.30 or (tape_in >= 0.18 and tape_ring >= 0.22)) and dark_ratio < 0.12:
        return False

    # 3. Tolak bercak kecil ber-kontras datar pada permukaan kardus/lakban
    v_p10, v_p90 = np.percentile(V[cand_bool], [10, 90])
    if area < 200 and float(det.get("confidence", 0.0)) < 0.65 and (v_p90 - v_p10) < 30.0 and dark_ratio < 0.08:
        return False

    return True


def postprocess_kemasan_robek(
    raw_yolo_items: list[dict[str, Any]],
    clip_mask: np.ndarray,
    cardboard_hull: Optional[np.ndarray] = None,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    use_hull: bool = True,
    base_640: Optional[np.ndarray] = None,
) -> list[dict[str, Any]]:
    if not raw_yolo_items or clip_mask is None or not np.any(clip_mask):
        return []
    clipped = clip_box_masks(
        raw_yolo_items,
        clip_mask,
        min_inside_ratio=min(float(min_inside_ratio), TEAR_MIN_INSIDE_RATIO),
        min_clipped_area=min(float(min_clipped_area), TEAR_MIN_CLIPPED_AREA),
        border_dilate_px=border_dilate_px,
        cardboard_hull=cardboard_hull if use_hull else None,
        erode_ksize=TEAR_ERODE_KSIZE,
        core_floor=TEAR_CORE_FLOOR,
        open_keep_ratio=TEAR_OPEN_KEEP_RATIO,
    )
    if base_640 is None or not clipped:
        return clipped
    return [det for det in clipped if _is_valid_tear(base_640, det)]

