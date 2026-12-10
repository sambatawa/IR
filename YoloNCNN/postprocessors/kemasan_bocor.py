from typing import Any, Optional

import cv2
import numpy as np

from YoloNCNN.box_tracker import build_cardboard_hull, clip_box_masks
from YoloNCNN.postprocess import (
    contours_to_polygons,
    get_detection_polygons,
    get_ellipse_kernel,
    make_polygon_detection,
    overlap_over_small,
    resize,
)

LABEL = "Kemasan Bocor_FAIL"
MAX_ORGANIC_BDR_LAP = 4.6

_K3_ELLIPSE = get_ellipse_kernel(3)
_K5_ELLIPSE = get_ellipse_kernel(5)
_K7_RECT = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
_K9_RECT = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))


def _fast_sample(arr: np.ndarray, max_n: int = 4096) -> np.ndarray:
    return arr if arr.size <= max_n else arr[:: max(1, arr.size // max_n)]


def _fast_med(arr: np.ndarray) -> float:
    return float(np.median(_fast_sample(arr)))


def _local_std_map(gray_f: np.ndarray, ksize: int) -> np.ndarray:
    k = (int(ksize), int(ksize))
    mg = cv2.boxFilter(gray_f, cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE)
    msq = cv2.boxFilter(gray_f * gray_f, cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE)
    return np.sqrt(np.maximum(0.0, msq - (mg * mg)))


def _fast_rect_dilate(mask_u8: np.ndarray, ksize: int) -> np.ndarray:
    return (cv2.boxFilter(mask_u8, cv2.CV_32F, (ksize, ksize), normalize=False, borderType=cv2.BORDER_CONSTANT) > 0.5).astype(np.uint8) * 255


def _hue_distance(h_arr: np.ndarray, ref_h: float) -> np.ndarray:
    diff = np.abs(h_arr.astype(np.float32) - float(ref_h))
    return np.minimum(diff, 180.0 - diff)


def _extract_color_maps(bgr_roi: np.ndarray) -> dict[str, np.ndarray]:
    lab = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    return {
        "L": lab[:, :, 0].astype(np.float32),
        "A": lab[:, :, 1].astype(np.float32),
        "B": lab[:, :, 2].astype(np.float32),
        "H": hsv[:, :, 0],
        "S": hsv[:, :, 1].astype(np.float32),
        "V": hsv[:, :, 2].astype(np.float32),
    }


def _compute_surface_maps(bgr_roi: np.ndarray) -> dict[str, np.ndarray]:
    maps = _extract_color_maps(bgr_roi)
    gray_f = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray_f, (3, 3), 0.7)
    local_std = _local_std_map(smooth, 5)
    fiber_std = _local_std_map(smooth - cv2.GaussianBlur(smooth, (7, 7), 1.8), 5)
    lap_energy = cv2.boxFilter(np.abs(cv2.Laplacian(smooth, cv2.CV_32F, ksize=3)), cv2.CV_32F, (5, 5), borderType=cv2.BORDER_REPLICATE)
    bdr_lap_map = cv2.dilate(np.abs(cv2.Laplacian(cv2.GaussianBlur(gray_f, (5, 5), 1.2), cv2.CV_32F, ksize=1)), _K7_RECT)
    L_denom = np.maximum(maps["L"], 32.0)
    maps.update(
        local_std=local_std,
        fiber_std=fiber_std,
        lap_energy=lap_energy,
        norm_std=fiber_std / L_denom,
        norm_lap=lap_energy / L_denom,
        bdr_lap_map=bdr_lap_map,
    )
    return maps


def _estimate_scene_bg_L(bgr_640: np.ndarray, hull_mask: np.ndarray) -> float:
    h, w = hull_mask.shape[:2]
    sz = (max(32, w // 4), max(32, h // 4))
    bg = cv2.dilate(cv2.resize(hull_mask, sz, interpolation=cv2.INTER_NEAREST), _K7_RECT) == 0
    if int(np.count_nonzero(bg)) < 60:
        return 0.0
    small_L = cv2.cvtColor(cv2.resize(bgr_640, sz, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    return float(np.percentile(_fast_sample(small_L[bg]), 75))


def _check_full_soaked_signature(maps: dict[str, np.ndarray], region_bool: np.ndarray, bg_L: float, for_yolo: bool = False) -> Optional[dict[str, float]]:
    reg_cnt = int(np.count_nonzero(region_bool))
    if reg_cnt < 120:
        return None
    L, A, B, H, S, V = maps["L"], maps["A"], maps["B"], maps["H"], maps["S"], maps["V"]
    not_glare = ~((V >= 185.0) & (S <= 48.0))
    valid = region_bool & not_glare & (~((L <= 42.0) & (S <= 28.0)))
    valid_cnt = int(np.count_nonzero(valid))
    if valid_cnt < 100 or (float(np.count_nonzero(region_bool & (~not_glare))) / float(reg_cnt)) > (0.48 if for_yolo else 0.36):
        return None

    box_L, box_L75 = [float(v) for v in np.percentile(_fast_sample(L[valid]), (50, 75))]
    box_A, box_B, box_H, box_S = _fast_med(A[valid]), _fast_med(B[valid]), _fast_med(H[valid]), _fast_med(S[valid])
    if (
        box_L > (118.0 if for_yolo else 106.0)
        or box_L75 > (132.0 if for_yolo else 122.0)
        or not (6.0 <= box_H <= 26.0)
        or box_S < (24.0 if for_yolo else 26.0)
        or not (123.0 <= box_A <= 142.0 and 129.0 <= box_B <= 146.0)
    ):
        return None

    if bg_L > 0.0:
        if bg_L < (115.0 if for_yolo else 130.0) or (bg_L - box_L) < (34.0 if for_yolo else 48.0) or (box_L / max(1.0, bg_L)) > (0.65 if for_yolo else 0.56):
            return None
    elif not for_yolo:
        return None

    soaked = valid & (H >= 6) & (H <= 26) & (L >= 36.0) & (L <= (120.0 if for_yolo else 114.0)) & (S >= 18.0) & (B >= 129.0) & (B <= 146.0) & (A >= 123.0) & (A <= 142.0)
    soaked_frac = float(np.count_nonzero(soaked)) / float(valid_cnt)
    if soaked_frac < (0.50 if for_yolo else 0.62):
        return None
    return {"box_L": box_L, "box_L75": box_L75, "bg_L": bg_L, "d_bg": bg_L - box_L, "box_S": box_S, "box_B": box_B, "soaked_frac": soaked_frac}


def _build_clean_dry_mask(dry_zone: np.ndarray, maps: dict[str, np.ndarray], local_std: np.ndarray) -> np.ndarray:
    dz = dry_zone > 0
    if int(np.count_nonzero(dz)) < 35:
        return dz
    H, L, S, V = maps["H"], maps["L"], maps["S"], maps["V"]
    k_strict = dz & (H >= 7) & (H <= 32) & (S >= 28.0) & (S <= 160.0) & (V <= 220.0)
    k_loose = dz & (H >= 7) & (H <= 33) & (S >= 18.0) & (S <= 165.0) & (V <= 228.0)
    base_dz = k_strict if int(np.count_nonzero(k_strict)) >= 50 else (k_loose if int(np.count_nonzero(k_loose)) >= 35 else dz)

    l_p20, l_p25, l_p45, l_p80, l_hi = [float(v) for v in np.percentile(_fast_sample(L[base_dz]), (20, 25, 45, 80, 88))]
    l_lo = l_p45 if (l_p80 - l_p20) >= 28.0 else l_p25
    std_hi = float(np.percentile(_fast_sample(local_std[base_dz]), 82))
    clean = base_dz & (L >= l_lo) & (L <= l_hi) & (~((V >= 205.0) & (S <= 48.0))) & (local_std <= max(2.2, std_hi))
    return clean if int(np.count_nonzero(clean)) >= 35 else base_dz


def _summarize_ref(maps: dict[str, np.ndarray], mask_bool: np.ndarray) -> dict[str, float]:
    return {
        "L": _fast_med(maps["L"][mask_bool]),
        "H": _fast_med(maps["H"][mask_bool]),
        "S": _fast_med(maps["S"][mask_bool]),
        "V": _fast_med(maps["V"][mask_bool]),
        "std": max(0.85, _fast_med(maps["local_std"][mask_bool])),
        "fiber_std": max(0.35, _fast_med(maps["fiber_std"][mask_bool])),
        "lap": max(1.0, _fast_med(maps["lap_energy"][mask_bool])),
        "norm_std": max(0.002, _fast_med(maps["norm_std"][mask_bool])),
        "norm_lap": max(0.008, _fast_med(maps["norm_lap"][mask_bool])),
    }


def _format_leak_metrics(feat: dict[str, Any]) -> dict[str, float]:
    return {
        "dL_box": round(feat["dL_box"], 2),
        "dS_box": round(feat["dS_box"], 2),
        "dL_ring": round(feat["dL_ring"], 2),
        "dS_ring": round(feat["dS_ring"], 2),
        "tex_ratio": round(feat["core_tex_ratio"], 2),
        "norm_tex": round(feat["core_norm_tex_ratio"], 2),
        "lap_ratio": round(feat["core_lap_ratio"], 2),
        "bdr_lap": round(feat["bdr_lap"], 2),
    }


def _evaluate_candidate_metrics(
    maps: dict[str, np.ndarray],
    cand_u8: np.ndarray,
    cb_roi: np.ndarray,
    hull_roi: np.ndarray,
    box_ref: Optional[dict[str, float]] = None,
    refine_pixels: bool = True,
    min_ring_px: int = 45,
) -> Optional[dict[str, Any]]:
    cand_bool = cand_u8 > 0
    cand_area = int(np.count_nonzero(cand_bool))
    if cand_area < 24:
        return None

    L, H, S, V = maps["L"], maps["H"], maps["S"], maps["V"]
    local_std, fiber_std, lap_energy = maps["local_std"], maps["fiber_std"], maps["lap_energy"]
    norm_std, norm_lap = maps["norm_std"], maps["norm_lap"]

    dil_in = cv2.dilate(cand_u8, _K9_RECT)
    ring_zone = cv2.subtract(_fast_rect_dilate(cand_u8, 41), dil_in)
    ring_cb = cv2.bitwise_and(ring_zone, cb_roi)
    ring_raw = ring_cb if int(np.count_nonzero(ring_cb)) >= max(35, min_ring_px) else cv2.bitwise_and(ring_zone, hull_roi)
    dry_ring = _build_clean_dry_mask(ring_raw, maps, local_std)
    ring_cnt = int(np.count_nonzero(dry_ring))

    if box_ref is None:
        dry_carton = _build_clean_dry_mask(cv2.bitwise_and(cb_roi, cv2.bitwise_not(dil_in)), maps, local_std)
        if int(np.count_nonzero(dry_carton)) >= 45:
            box_ref = _summarize_ref(maps, dry_carton)
        elif ring_cnt >= min_ring_px:
            box_ref = _summarize_ref(maps, dry_ring)
        else:
            return None

    has_ring = ring_cnt >= min_ring_px
    ring_ref = _summarize_ref(maps, dry_ring) if has_ring else box_ref
    use_ring_tex = has_ring and box_ref.get("std", 0.0) <= 0.0

    def _blend(k: str, floor: float = 0.0, ring_only: bool = False) -> float:
        if ring_only:
            return max(floor, ring_ref[k])
        val = (0.60 * ring_ref[k]) + (0.40 * box_ref.get(k, ring_ref[k])) if has_ring else box_ref.get(k, floor)
        return max(floor, val)

    L_ref, S_ref, V_ref = _blend("L"), _blend("S"), _blend("V")
    H_ref = ring_ref["H"] if has_ring else box_ref["H"]
    tex_dry, fiber_dry, lap_dry = _blend("std", 0.85, use_ring_tex), _blend("fiber_std", 0.35, use_ring_tex), _blend("lap", 1.0, use_ring_tex)
    ntex_dry, nlap_dry = _blend("norm_std", 0.002, use_ring_tex), _blend("norm_lap", 0.008, use_ring_tex)

    dL_rel, dV_rel = L_ref - L, V_ref - V
    glare_px = (L >= (L_ref + 4.0)) | ((L >= (L_ref - 2.0)) & (S <= max(46.0, S_ref - 10.0))) | ((V >= max(195.0, V_ref + 14.0)) & (S <= 55.0))
    tex_map, fiber_map, lap_map = local_std / tex_dry, fiber_std / fiber_dry, lap_energy / lap_dry
    ntex_map, nlap_map = norm_std / ntex_dry, norm_lap / nlap_dry
    graphics_px = (
        ((S >= 52.0) & ((H < 5) | (H > 35)) & (_hue_distance(H, H_ref) > 16.0))
        | (tex_map > 2.35)
        | (lap_map > 2.55)
        | ((dL_rel >= 62.0) & (S <= 32.0) & (lap_map > 1.35))
    )

    if refine_pixels:
        min_dL_px = max(6.0, 0.055 * L_ref)
        rel_dark = (dL_rel >= min_dL_px) | ((dL_rel >= (min_dL_px * 0.72)) & (dV_rel >= min_dL_px) & ((S - S_ref) >= 8.0))
        oil_px = cand_bool & rel_dark & (~glare_px) & (~graphics_px)
        oil_u8 = oil_px.astype(np.uint8) * 255
        conn_gfx = cand_bool & rel_dark & (~glare_px) & (cv2.dilate(oil_u8, _K9_RECT) > 0)
        closed = cv2.morphologyEx(((oil_px | conn_gfx).astype(np.uint8) * 255), cv2.MORPH_CLOSE, _K7_RECT)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, _K3_ELLIPSE)
        c_cnt = int(np.count_nonzero(closed))
        cleaned = cv2.bitwise_and(opened if (c_cnt > 0 and int(np.count_nonzero(opened)) >= int(c_cnt * 0.50)) else closed, cv2.dilate(hull_roi, _K5_ELLIPSE))
    else:
        cleaned = cand_u8

    valid_bool = cleaned > 0
    valid_area = int(np.count_nonzero(valid_bool))
    if valid_area < 36:
        return None

    inner5, inner3 = cv2.erode(cleaned, _K5_ELLIPSE), cv2.erode(cleaned, _K3_ELLIPSE)
    core_bool = (inner5 > 0) if int(np.count_nonzero(inner5)) >= 24 else ((inner3 > 0) if int(np.count_nonzero(inner3)) >= 16 else valid_bool)
    bdr_bool = (cv2.dilate(cleaned, _K3_ELLIPSE) > 0) & (inner3 == 0)
    if int(np.count_nonzero(bdr_bool)) < 8:
        bdr_bool = valid_bool

    core_L, core_S = _fast_med(L[core_bool]), _fast_med(S[core_bool])
    eval_tex_map = tex_map if refine_pixels else fiber_map
    p25_tex, p50_tex = [float(v) for v in np.percentile(_fast_sample(eval_tex_map[core_bool]), (25, 50))]
    p25_ntex, p50_ntex = [float(v) for v in np.percentile(_fast_sample(ntex_map[core_bool]), (25, 50))]
    return {
        "cleaned": cleaned,
        "valid_area": valid_area,
        "keep_ratio": float(valid_area) / float(cand_area),
        "has_local_ring": has_ring,
        "ring_std": ring_ref["std"],
        "ring_lap": ring_ref["lap"],
        "L_box": box_ref["L"],
        "S_box": box_ref["S"],
        "L_ring": ring_ref["L"],
        "S_ring": ring_ref["S"],
        "dL_box": box_ref["L"] - core_L,
        "dS_box": core_S - box_ref["S"],
        "dL_ring": ring_ref["L"] - core_L,
        "dS_ring": core_S - ring_ref["S"],
        "core_S": core_S,
        "glare_frac": float(np.mean(glare_px[cand_bool])),
        "graphics_frac": float(np.mean(graphics_px[cand_bool])),
        "core_tex_ratio": p25_tex,
        "med_tex_ratio": p50_tex,
        "core_lap_ratio": float(np.percentile(_fast_sample(lap_map[core_bool]), 25)),
        "core_norm_tex_ratio": p25_ntex,
        "med_norm_tex_ratio": p50_ntex,
        "core_norm_lap_ratio": float(np.percentile(_fast_sample(nlap_map[core_bool]), 25)),
        "bdr_lap": _fast_med(maps["bdr_lap_map"][bdr_bool]),
    }


def _passes_leak_criteria(feat: dict[str, Any], min_clipped_area: float = 36.0, strict_visual: bool = False) -> bool:
    if (
        feat["glare_frac"] > (0.25 if strict_visual else 0.42)
        or (feat["graphics_frac"] > (0.30 if strict_visual else 0.62) and feat["keep_ratio"] < 0.28)
        or feat["keep_ratio"] < (0.35 if strict_visual else 0.16)
        or feat["valid_area"] < float(min_clipped_area)
        or feat["dL_box"] < max(8.5 if strict_visual else 6.5, (0.065 if strict_visual else 0.055) * feat["L_box"])
        or feat["bdr_lap"] > MAX_ORGANIC_BDR_LAP
    ):
        return False

    if strict_visual:
        deep_oil = feat["dL_ring"] >= 26.0 and feat["dS_box"] >= 12.0 and feat["dS_ring"] >= 12.0
        min_ds_dl = 0.42 if deep_oil else 0.60
        max_ntex = 1.05 if (deep_oil and feat["valid_area"] < 260) else 0.88
        max_med_ntex = 1.32 if (deep_oil and feat["core_tex_ratio"] <= 0.85) else 1.10
        max_nlap = 1.20 if (deep_oil and feat["valid_area"] < 260) else 0.98
        if (
            feat["S_box"] < 28.0
            or feat["S_ring"] < 28.0
            or feat["dS_box"] < 10.0
            or not feat["has_local_ring"]
            or feat["dL_ring"] < max(7.0, 0.055 * feat["L_ring"])
            or feat["dS_ring"] < 12.0
            or (feat["dS_ring"] / max(1.0, feat["dL_ring"])) < min_ds_dl
            or (feat["ring_std"] < 1.02 and feat["ring_lap"] < 2.25)
            or feat["core_tex_ratio"] > 0.94
            or feat["med_tex_ratio"] > 1.15
            or feat["core_lap_ratio"] > 1.05
            or feat["core_norm_tex_ratio"] > max_ntex
            or feat["med_norm_tex_ratio"] > max_med_ntex
            or feat["core_norm_lap_ratio"] > max_nlap
        ):
            return False
        return True

    strong_box = (feat["dL_box"] >= max(18.0, 0.13 * feat["L_box"])) and (feat["core_S"] >= 48.0) and (feat["dS_box"] >= -2.0)
    if feat["dS_box"] < -6.0 and not strong_box:
        return False
    if feat["has_local_ring"] and feat["dL_ring"] < max(4.5, 0.038 * feat["L_ring"]):
        return False

    strong_oil = (feat["dL_ring"] >= max(18.0, 0.12 * feat["L_ring"])) and (feat["dS_ring"] >= 14.0)
    small_strong = strong_oil and feat["valid_area"] < 1400
    if (
        feat["core_tex_ratio"] > (1.65 if small_strong else 1.28)
        or feat["med_tex_ratio"] > (1.95 if small_strong else 1.55)
        or (feat["core_tex_ratio"] > 1.10 and not strong_oil)
        or feat["core_lap_ratio"] > (1.95 if small_strong else 1.48)
    ):
        return False
    return True


def verify_and_refine_leak_item(
    bgr_640: np.ndarray,
    det: dict[str, Any],
    cardboard_mask: np.ndarray,
    hull_mask: np.ndarray,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    simplify_ratio: float = 0.0014,
    scene_bg_L: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    img_h, img_w = cardboard_mask.shape[:2]
    bx1, by1, bx2, by2 = [int(v) for v in det["bbox"]]
    rx1, ry1 = max(0, min(img_w - 1, bx1)), max(0, min(img_h - 1, by1))
    rx2, ry2 = max(rx1 + 1, min(img_w, bx2)), max(ry1 + 1, min(img_h, by2))
    if (rx2 - rx1) <= 1 or (ry2 - ry1) <= 1:
        return None

    cand_full = np.zeros((img_h, img_w), dtype=np.uint8)
    polys = get_detection_polygons(det)
    if polys:
        cv2.fillPoly(cand_full, [np.array(p, dtype=np.int32) for p in polys], 255)
    else:
        cand_full[ry1:ry2, rx1:rx2] = 255

    raw_area = int(np.count_nonzero(cand_full))
    if raw_area < 16:
        return None

    allowed = cv2.dilate(hull_mask, get_ellipse_kernel((int(border_dilate_px) * 2) + 1)) if border_dilate_px > 0 else hull_mask
    clipped_full = cv2.bitwise_and(cand_full, allowed)
    clipped_area = int(np.count_nonzero(clipped_full))
    if clipped_area < min_clipped_area or (float(clipped_area) / float(raw_area)) < float(min_inside_ratio):
        return None

    ys, xs = np.nonzero(clipped_full)
    ex1, ey1 = max(0, int(xs.min()) - 30), max(0, int(ys.min()) - 30)
    ex2, ey2 = min(img_w, int(xs.max()) + 31), min(img_h, int(ys.max()) + 31)
    if (ex2 - ex1) < 8 or (ey2 - ey1) < 8:
        return None

    maps = _compute_surface_maps(bgr_640[ey1:ey2, ex1:ex2])
    cand_roi, cb_roi, hull_roi = clipped_full[ey1:ey2, ex1:ex2], cardboard_mask[ey1:ey2, ex1:ex2], hull_mask[ey1:ey2, ex1:ex2]
    cov_hull = float(clipped_area) / float(max(1, int(np.count_nonzero(hull_roi))))
    rem_cb = int(np.count_nonzero(cv2.bitwise_and(cb_roi, cv2.bitwise_not(cv2.dilate(cand_roi, _K9_RECT)))))

    if cov_hull >= 0.45 or rem_cb < 120:
        bg_L = _estimate_scene_bg_L(bgr_640, hull_mask) if scene_bg_L is None else float(scene_bg_L)
        full_sig = _check_full_soaked_signature(maps, cand_roi > 0, bg_L=bg_L, for_yolo=True)
        if full_sig is not None:
            full_polys = contours_to_polygons(cand_roi, offset_x=ex1, offset_y=ey1, min_area=min_clipped_area, simplify_ratio=simplify_ratio)
            if full_polys:
                return make_polygon_detection(
                    str(det.get("label") or LABEL),
                    float(det.get("confidence", 0.0)),
                    full_polys,
                    base=det,
                    leak_metrics={"mode": "full_soaked_yolo", "box_L": round(full_sig["box_L"], 1), "bg_L": round(full_sig["bg_L"], 1), "soaked_frac": round(full_sig["soaked_frac"], 2)},
                )

    box_ref = None
    if rem_cb < 60:
        global_dry = (cardboard_mask > 0) & (clipped_full == 0)
        if int(np.count_nonzero(global_dry)) >= 60:
            gy, gx = np.nonzero(global_dry)
            y1g, y2g, x1g, x2g = int(gy.min()), int(gy.max()) + 1, int(gx.min()), int(gx.max()) + 1
            g_maps = _compute_surface_maps(bgr_640[y1g:y2g, x1g:x2g])
            box_ref = _summarize_ref(g_maps, _build_clean_dry_mask(global_dry[y1g:y2g, x1g:x2g].astype(np.uint8) * 255, g_maps, g_maps["local_std"]))

    feat = _evaluate_candidate_metrics(maps, cand_roi, cb_roi, hull_roi, box_ref=box_ref, refine_pixels=True)
    if feat is None or not _passes_leak_criteria(feat, min_clipped_area=min_clipped_area, strict_visual=False):
        return None

    new_polys = contours_to_polygons(feat["cleaned"], offset_x=ex1, offset_y=ey1, min_area=min_clipped_area, simplify_ratio=simplify_ratio)
    if not new_polys:
        return None
    return make_polygon_detection(str(det.get("label") or LABEL), float(det.get("confidence", 0.0)), new_polys, base=det, leak_metrics=_format_leak_metrics(feat))


def filter_leak_detections(
    bgr_640: np.ndarray,
    detections: list[dict[str, Any]],
    cardboard_mask: np.ndarray,
    cardboard_hull: Optional[np.ndarray] = None,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    simplify_ratio: float = 0.0014,
) -> list[dict[str, Any]]:
    if not detections or cardboard_mask is None or not np.any(cardboard_mask):
        return []
    hull = (
        cardboard_hull
        if (isinstance(cardboard_hull, np.ndarray) and cardboard_hull.shape[:2] == cardboard_mask.shape[:2] and np.any(cardboard_hull))
        else build_cardboard_hull(cardboard_mask)
    )
    scene_bg_L = _estimate_scene_bg_L(bgr_640, hull)
    results: list[dict[str, Any]] = []
    for det in detections:
        if str(det.get("label") or "").strip() != LABEL:
            results.append(det)
            continue
        refined = verify_and_refine_leak_item(bgr_640, det, cardboard_mask, hull, min_inside_ratio, min_clipped_area, border_dilate_px, simplify_ratio, scene_bg_L)
        if refined is not None:
            results.append(refined)
    return results


def _expand_verified_oil_mask(
    roi_bgr: np.ndarray,
    cb_roi: np.ndarray,
    cnt: np.ndarray,
    feat: dict[str, Any],
    box_H: float,
    x: int,
    y: int,
    w: int,
    h: int,
) -> tuple[np.ndarray, int, int]:
    bh, bw = cb_roi.shape[:2]
    pad = 48
    ex1, ey1 = max(0, x - pad), max(int(round(bh * 0.30)), y - pad)
    ex2, ey2 = min(bw, x + w + pad), min(bh, y + h + pad)
    sh, sw = ey2 - ey1, ex2 - ex1
    core = np.zeros((sh, sw), dtype=np.uint8)
    cv2.drawContours(core, [cnt - np.array([[[ex1, ey1]]], dtype=np.int32)], -1, 255, thickness=cv2.FILLED)

    maps = _compute_surface_maps(roi_bgr[ey1:ey2, ex1:ex2])
    L, H, S, V = maps["L"], maps["H"], maps["S"], maps["V"]
    L_ref = (0.55 * feat["L_ring"]) + (0.45 * feat["L_box"])
    S_ref = (0.55 * feat["S_ring"]) + (0.45 * feat["S_box"])
    L_sm = cv2.GaussianBlur(L, (5, 5), 1.1)
    S_sm = cv2.GaussianBlur(S, (5, 5), 1.1)
    dL, dS = L_ref - L_sm, S_sm - S_ref

    gray_f = cv2.cvtColor(roi_bgr[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    fold_barrier = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray_f, (5, 5), 1.2), cv2.CV_32F, ksize=1)) > 5.8
    not_glare = ~((L >= (L_ref + 4.0)) | ((V >= 195.0) & (S <= 55.0)))
    not_bright_banner = ~((S >= 148.0) & (L >= (L_ref - 16.0)))
    cb_sub = cb_roi[ey1:ey2, ex1:ex2] > 0
    oil_kraft = (
        cb_sub
        & (~fold_barrier)
        & not_glare
        & not_bright_banner
        & (maps["local_std"] <= (max(1.2, feat["ring_std"]) * 2.15))
        & (H >= 6)
        & (H <= 30)
        & (_hue_distance(H, box_H) <= 13.0)
        & (
            ((dL >= max(6.0, 0.048 * L_ref)) & (dS >= 4.0))
            | ((dL >= max(11.0, 0.088 * L_ref)) & (S >= max(36.0, S_ref - 4.0)))
        )
    )
    oil_u8 = (oil_kraft | (core > 0)).astype(np.uint8) * 255
    bridged = cv2.morphologyEx(oil_u8, cv2.MORPH_CLOSE, _K9_RECT)
    n_cc, cc_lbl = cv2.connectedComponents(bridged, connectivity=8)
    cc_arr = np.asarray(cc_lbl, dtype=np.int32)
    touch_ids = np.unique(cc_arr[core > 0])
    touch_ids = touch_ids[touch_ids > 0]
    if touch_ids.size == 0:
        return core, ex1, ey1

    lut = np.zeros(n_cc, dtype=np.uint8)
    lut[touch_ids] = 255
    oil_cc = np.take(lut, cc_arr)
    conn_gfx = (
        cb_sub
        & not_glare
        & not_bright_banner
        & (
            ((cv2.dilate(oil_cc, _K7_RECT) > 0) & (dL >= max(12.0, 0.095 * L_ref)))
            | ((_fast_rect_dilate(oil_cc, 11) > 0) & (dL >= max(14.0, 0.11 * L_ref)) & (S <= max(90.0, S_ref + 10.0)))
        )
    )
    grown = cv2.morphologyEx((oil_cc | (conn_gfx.astype(np.uint8) * 255)), cv2.MORPH_CLOSE, _K9_RECT)
    grown = cv2.bitwise_and(cv2.dilate(grown, _K3_ELLIPSE), cb_roi[ey1:ey2, ex1:ex2])
    core_px = max(1, int(np.count_nonzero(core)))
    grown_px = int(np.count_nonzero(grown))
    if grown_px < core_px or grown_px > int(core_px * 16):
        return cv2.bitwise_and(cv2.dilate(core, _K5_ELLIPSE), cb_roi[ey1:ey2, ex1:ex2]), ex1, ey1
    return grown, ex1, ey1


def detect_oil_leak_visual(
    bgr_image: np.ndarray,
    cardboard_boxes: list[list[int]],
    cardboard_mask: np.ndarray,
    cardboard_hull: Optional[np.ndarray] = None,
    exclude_boxes: Optional[list[list[int]]] = None,
    min_area: float = 75.0,
    min_confidence: float = 0.60,
) -> list[dict[str, Any]]:
    if not cardboard_boxes or cardboard_mask is None or not np.any(cardboard_mask):
        return []

    target_h, target_w = cardboard_mask.shape[:2]
    frame = resize(bgr_image, (target_w, target_h))
    hull = cardboard_hull if (cardboard_hull is not None and np.any(cardboard_hull)) else cardboard_mask
    excluded = list(exclude_boxes or [])
    conf_floor = float(min_confidence) if min_confidence is not None else 0.0
    scene_bg_L = _estimate_scene_bg_L(frame, hull)
    findings: list[dict[str, Any]] = []

    for bx1, by1, bx2, by2 in cardboard_boxes:
        bx1_i, by1_i = max(0, int(bx1)), max(0, int(by1))
        bx2_i, by2_i = min(target_w, int(bx2)), min(target_h, int(by2))
        bw, bh = bx2_i - bx1_i, by2_i - by1_i
        if bw < 80 or bh < 80:
            continue

        cb_roi, hull_roi = cardboard_mask[by1_i:by2_i, bx1_i:bx2_i], hull[by1_i:by2_i, bx1_i:bx2_i]
        cb_area = int(np.count_nonzero(cb_roi))
        if cb_area < 2000:
            continue

        roi_bgr = frame[by1_i:by2_i, bx1_i:bx2_i]
        hw, hh = max(40, bw // 2), max(40, bh // 2)
        sx_s, sy_s = float(bw) / float(hw), float(bh) / float(hh)
        small_bgr = cv2.resize(roi_bgr, (hw, hh), interpolation=cv2.INTER_AREA)
        small_cb = cv2.resize(cb_roi, (hw, hh), interpolation=cv2.INTER_NEAREST)
        search_sm = cv2.erode(small_cb, _K3_ELLIPSE)
        if int(np.count_nonzero(search_sm)) < 200:
            continue

        sm = _extract_color_maps(small_bgr)
        L_sm, H_sm, S_sm, V_sm = sm["L"], sm["H"], sm["S"], sm["V"]

        if not any(overlap_over_small([bx1_i, by1_i, bx2_i, by2_i], eb) >= 0.45 for eb in excluded):
            full_sig = _check_full_soaked_signature(sm, small_cb > 0, bg_L=scene_bg_L, for_yolo=False)
            if full_sig is not None:
                full_mask = hull_roi if int(np.count_nonzero(hull_roi)) >= cb_area else cb_roi
                full_polys = contours_to_polygons(full_mask, offset_x=bx1_i, offset_y=by1_i, min_area=float(min_area), simplify_ratio=0.0025)
                if full_polys:
                    conf = round(
                        float(
                            np.clip(
                                0.68
                                + 0.10 * np.clip((112.0 - full_sig["box_L"]) / 42.0, 0.0, 1.0)
                                + 0.08 * np.clip((full_sig["d_bg"] - 48.0) / 70.0, 0.0, 1.0)
                                + 0.08 * np.clip((full_sig["soaked_frac"] - 0.60) / 0.35, 0.0, 1.0),
                                0.0,
                                0.94,
                            )
                        ),
                        4,
                    )
                    if conf >= min(conf_floor, 0.72):
                        findings.append(
                            make_polygon_detection(
                                LABEL,
                                conf,
                                full_polys,
                                source="oil_full_soaked",
                                area=float(np.count_nonzero(full_mask)),
                                leak_metrics={"mode": "full_soaked", **{k: round(v, 2 if k == "soaked_frac" else 1) for k, v in full_sig.items()}},
                            )
                        )
                        continue

        s_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if float(cv2.Laplacian(s_gray, cv2.CV_32F).var()) < 38.0:
            continue
        s_std = _local_std_map(s_gray, 3)
        dry_sm = _build_clean_dry_mask(small_cb, sm, s_std)
        if int(np.count_nonzero(dry_sm)) < 60:
            continue
        box_L, box_H, box_S, box_V = _fast_med(L_sm[dry_sm]), _fast_med(H_sm[dry_sm]), _fast_med(S_sm[dry_sm]), _fast_med(V_sm[dry_sm])
        if box_S < 30.0:
            continue

        wall_zone = np.zeros_like(search_sm)
        wall_zone[int(round(hh * 0.30)) :, :] = 255
        dL_sm = box_L - cv2.GaussianBlur(L_sm, (3, 3), 0.7)
        dS_sm = cv2.GaussianBlur(S_sm, (3, 3), 0.7) - box_S
        seed_sm = (
            (search_sm > 0)
            & (wall_zone > 0)
            & (H_sm >= 8)
            & (H_sm <= 30)
            & (_hue_distance(H_sm, box_H) <= 13.0)
            & (~((L_sm >= (box_L + 4.0)) | ((V_sm >= max(195.0, box_V + 14.0)) & (S_sm <= 55.0))))
            & (s_std <= (max(0.85, _fast_med(s_std[dry_sm])) * 2.10))
            & (S_sm >= max(34.0, box_S * 0.85))
            & (V_sm >= max(28.0, box_V * 0.22))
            & (dL_sm >= max(8.5, 0.065 * box_L))
            & (dS_sm >= 5.0)
        ).astype(np.uint8) * 255
        if not np.any(seed_sm):
            continue

        cnts, _ = cv2.findContours(cv2.morphologyEx(seed_sm, cv2.MORPH_CLOSE, _K3_ELLIPSE), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        box_ref_full = {"L": box_L, "H": box_H, "S": box_S, "V": box_V, "std": 0.0, "fiber_std": 0.0, "lap": 0.0, "norm_std": 0.0, "norm_lap": 0.0}
        dark_thr = min(58.0, box_L - 40.0)

        for cnt_sm in cnts:
            if not (float(min_area) <= (float(cv2.contourArea(cnt_sm)) * sx_s * sy_s) <= (float(cb_area) * 0.42)):
                continue
            cnt_f = cnt_sm.astype(np.float32)
            cnt_f[:, :, 0] = np.clip(np.round(cnt_f[:, :, 0] * sx_s), 0, bw - 1)
            cnt_f[:, :, 1] = np.clip(np.round(cnt_f[:, :, 1] * sy_s), 0, bh - 1)
            cnt = cnt_f.astype(np.int32)
            area = cv2.contourArea(cnt)
            if not (float(min_area) <= area <= (float(cb_area) * 0.42)):
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            y1_rel, y2_rel, cy_rel = float(y) / float(bh), float(y + h) / float(bh), (float(y) + 0.5 * float(h)) / float(bh)
            rw, rh = cv2.minAreaRect(cnt)[1]
            aspect = max(rw, rh) / max(1.0, min(rw, rh))
            if y1_rel < 0.30 or cy_rel < 0.44 or y2_rel < 0.56 or min(rw, rh) < 7.0 or aspect > 5.2 or (y2_rel >= 0.96 and (float(h) / float(bh)) < 0.14 and aspect > 3.0):
                continue

            bbox = [bx1_i + x, by1_i + y, bx1_i + x + w, by1_i + y + h]
            if any(overlap_over_small(bbox, eb) >= 0.20 or overlap_over_small(eb, bbox) >= 0.20 for eb in excluded):
                continue

            ay1, ax1 = max(0, int(round((y - 22) / sy_s))), max(0, int(round(x / sx_s)))
            ay2, ax2 = min(hh, max(ay1 + 1, int(round((y - 2) / sy_s)))), min(hw, max(ax1 + 1, int(round((x + w) / sx_s))))
            abv_L = L_sm[ay1:ay2, ax1:ax2]
            if abv_L.size > 0 and float(np.mean(abv_L < dark_thr)) >= 0.18:
                continue

            sx1, sy1, sx2, sy2 = max(0, x - 24), max(0, y - 24), min(bw, x + w + 24), min(bh, y + h + 24)
            cm_sub = np.zeros((sy2 - sy1, sx2 - sx1), dtype=np.uint8)
            cv2.drawContours(cm_sub, [cnt - np.array([[[sx1, sy1]]], dtype=np.int32)], -1, 255, thickness=cv2.FILLED)
            cb_sub = cb_roi[sy1:sy2, sx1:sx2]
            cm_px = int(np.count_nonzero(cm_sub))
            if cm_px < 36 or (float(np.count_nonzero(cv2.bitwise_and(cm_sub, cb_sub))) / float(cm_px)) < 0.72:
                continue

            feat = _evaluate_candidate_metrics(_compute_surface_maps(roi_bgr[sy1:sy2, sx1:sx2]), cm_sub, cb_sub, hull_roi[sy1:sy2, sx1:sx2], box_ref=box_ref_full, refine_pixels=False, min_ring_px=35 if y2_rel >= 0.80 else 45)
            if feat is None or not _passes_leak_criteria(feat, min_clipped_area=min_area * 0.75, strict_visual=True):
                continue

            conf = round(
                float(
                    np.clip(
                        0.58
                        + 0.14 * np.clip((feat["dL_ring"] - 6.0) / 34.0, 0.0, 1.0)
                        + 0.12 * np.clip((feat["dS_ring"] - 8.0) / 28.0, 0.0, 1.0)
                        + 0.08 * np.clip((1.00 - feat["core_norm_tex_ratio"]) / 0.55, 0.0, 1.0)
                        + 0.06 * np.clip((MAX_ORGANIC_BDR_LAP - feat["bdr_lap"]) / MAX_ORGANIC_BDR_LAP, 0.0, 1.0),
                        0.0,
                        0.94,
                    )
                ),
                4,
            )
            if conf < min(conf_floor, 0.68):
                continue
            full_m, off_x, off_y = _expand_verified_oil_mask(roi_bgr, cb_roi, cnt, feat, box_H, x, y, w, h)
            full_px = int(np.count_nonzero(full_m))
            if full_px < 180:
                continue
            polys = contours_to_polygons(full_m, offset_x=bx1_i + off_x, offset_y=by1_i + off_y, min_area=float(min_area) * 0.75)
            if polys:
                findings.append(make_polygon_detection(LABEL, conf, polys, source="oil_visual", area=float(full_px), leak_metrics=_format_leak_metrics(feat)))
    return findings


def postprocess_kemasan_bocor(
    base_640: np.ndarray,
    raw_yolo_items: list[dict[str, Any]],
    cardboard_boxes: list[list[int]],
    cardboard_mask: np.ndarray,
    cardboard_hull: Optional[np.ndarray],
    clip_mask: np.ndarray,
    enable_leak_filter: bool = True,
    min_confidence: float = 0.60,
    min_inside_ratio: float = 0.45,
    min_clipped_area: float = 36.0,
    border_dilate_px: int = 3,
    use_hull: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    yolo_refined: list[dict[str, Any]] = []
    if raw_yolo_items and clip_mask is not None and np.any(clip_mask):
        if enable_leak_filter and (clip_mask is cardboard_mask):
            yolo_refined = filter_leak_detections(base_640, raw_yolo_items, cardboard_mask, cardboard_hull, min_inside_ratio, min_clipped_area, border_dilate_px)
        else:
            yolo_refined = clip_box_masks(raw_yolo_items, clip_mask, min_inside_ratio=min_inside_ratio, min_clipped_area=min_clipped_area, border_dilate_px=border_dilate_px, cardboard_hull=cardboard_hull if use_hull else None)
    visual_items = (
        detect_oil_leak_visual(base_640, cardboard_boxes, cardboard_mask, cardboard_hull, exclude_boxes=[it["bbox"] for it in yolo_refined], min_confidence=min_confidence)
        if (enable_leak_filter and cardboard_boxes and cardboard_mask is not None and np.any(cardboard_mask))
        else []
    )
    return yolo_refined, visual_items
