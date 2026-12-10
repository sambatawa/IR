from collections import deque
import math
from typing import Any, Optional
import cv2
import numpy as np

from YoloNCNN.postprocess import get_ellipse_kernel, overlap_over_small

LK_PARAMS: dict[str, Any] = {
    "winSize": (17, 17),
    "maxLevel": 3,
    "criteria": (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 10, 0.04),
}

_K7_MASK = get_ellipse_kernel(7)
_K15_MASK = get_ellipse_kernel(15)


def _identity_3x3() -> np.ndarray:
    return np.eye(3, dtype=np.float64)


def _motion_state_defaults(bbox_f: list[float]) -> dict[str, Any]:
    return {
        "_anchor_bbox": bbox_f,
        "_M": _identity_3x3(),
        "_vM": _identity_3x3(),
        "_pts": None,
    }


def _find_owner_matrix(
    bbox: list[int],
    transforms: list[tuple[list[int], np.ndarray]],
    min_ov: float = 0.20,
) -> Optional[np.ndarray]:
    best_ov, best_m = 0.0, None
    for tb, mat in transforms:
        ov = overlap_over_small(bbox, tb)
        if ov > best_ov:
            best_ov, best_m = ov, mat
    return best_m if best_ov >= min_ov else None


def clone_item(det: dict[str, Any]) -> dict[str, Any]:
    item = dict(det)
    bbox = [float(v) for v in det["bbox"]]
    item["bbox"] = [int(round(v)) for v in bbox]
    raw_polys = det.get("polygons") or ([det["polygon"]] if det.get("polygon") else [])
    anchor_polys = [np.asarray(poly, dtype=np.float64) for poly in raw_polys if poly and len(poly) >= 3]
    item["_anchor_polygons"] = anchor_polys
    if anchor_polys:
        as_lists = [[[int(round(p[0])), int(round(p[1]))] for p in arr] for arr in anchor_polys]
        item["polygons"] = as_lists
        item["polygon"] = as_lists[0]
    item.update(_motion_state_defaults(bbox))
    return item


def clone_track(tr: dict[str, Any]) -> dict[str, Any]:
    bbox = [float(v) for v in tr["bbox"]]
    out = {
        "track_key": int(tr.get("track_key", 0)),
        "bbox": [int(round(v)) for v in bbox],
        "status": tr.get("status", "PASS"),
        "defects": set(tr.get("defects", ())),
        "defect_locked": bool(tr.get("defect_locked", False)),
    }
    out.update(_motion_state_defaults(bbox))
    return out


def strip_internal_item(item: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in item.items() if not k.startswith("_")}


def strip_internal_track(tr: dict[str, Any]) -> dict[str, Any]:
    out = {
        "bbox": list(tr["bbox"]),
        "status": tr.get("status", "PASS"),
        "defects": set(tr["defects"]),
        "defect_locked": tr["defect_locked"],
    }
    if int(tr.get("track_key", 0)) > 0:
        out["track_key"] = int(tr["track_key"])
    return out


def _damp_step_matrix(step_m: np.ndarray, decay: float = 0.60) -> np.ndarray:
    out = _identity_3x3()
    a, b = float(step_m[0, 0]), float(step_m[1, 0])
    s = math.hypot(a, b)
    ang = math.atan2(b, a) * decay
    ns = 1.0 + ((s - 1.0) * decay)
    ca, sa = ns * math.cos(ang), ns * math.sin(ang)
    out[0, 0], out[0, 1], out[0, 2] = ca, -sa, float(step_m[0, 2]) * decay
    out[1, 0], out[1, 1], out[1, 2] = sa, ca, float(step_m[1, 2]) * decay
    return out


def apply_affine_transform(
    obj: dict[str, Any],
    step_m: np.ndarray,
    model_size: tuple[int, int] = (640, 640),
) -> bool:
    model_w, model_h = model_size
    new_m = step_m @ obj["_M"]
    cum_scale = math.hypot(float(new_m[0, 0]), float(new_m[1, 0]))
    if cum_scale < 0.35 or cum_scale > 3.2:
        return False

    obj["_M"] = new_m
    A = new_m[:2, :2]
    t = new_m[:2, 2]

    ax1, ay1, ax2, ay2 = obj["_anchor_bbox"]
    orig_area = max(1.0, (ax2 - ax1) * (ay2 - ay1))

    anchor_polys = obj.get("_anchor_polygons")
    if anchor_polys:
        max_x, max_y = float(model_w - 1), float(model_h - 1)
        shifted_polys: list[list[list[int]]] = []
        min_x, min_y, max_px, max_py = float(model_w), float(model_h), 0.0, 0.0
        for arr in anchor_polys:
            pts_f = (arr @ A.T) + t
            if pts_f.shape[0] < 3:
                continue
            min_x = min(min_x, float(np.min(pts_f[:, 0])))
            min_y = min(min_y, float(np.min(pts_f[:, 1])))
            max_px = max(max_px, float(np.max(pts_f[:, 0])))
            max_py = max(max_py, float(np.max(pts_f[:, 1])))
            pts_c = np.rint(pts_f).astype(np.int32)
            pts_c[:, 0] = np.clip(pts_c[:, 0], 0, int(max_x))
            pts_c[:, 1] = np.clip(pts_c[:, 1], 0, int(max_y))
            shifted_polys.append(pts_c.tolist())
        if not shifted_polys:
            return False
        cx1 = max(0.0, min(float(model_w), min_x))
        cy1 = max(0.0, min(float(model_h), min_y))
        cx2 = max(0.0, min(float(model_w), max_px))
        cy2 = max(0.0, min(float(model_h), max_py))
        if ((max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)) / orig_area) < 0.08 or (cx2 - cx1) < 4.0 or (cy2 - cy1) < 4.0:
            return False
        obj["bbox"] = [int(round(cx1)), int(round(cy1)), int(round(cx2)), int(round(cy2))]
        obj["polygons"] = shifted_polys
        obj["polygon"] = shifted_polys[0]
        return True

    corners = np.array([[ax1, ay1], [ax2, ay1], [ax2, ay2], [ax1, ay2]], dtype=np.float64)
    tc = (corners @ A.T) + t
    cx1 = max(0.0, min(float(model_w), float(np.min(tc[:, 0]))))
    cy1 = max(0.0, min(float(model_h), float(np.min(tc[:, 1]))))
    cx2 = max(0.0, min(float(model_w), float(np.max(tc[:, 0]))))
    cy2 = max(0.0, min(float(model_h), float(np.max(tc[:, 1]))))
    if ((max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)) / orig_area) < 0.08 or (cx2 - cx1) < 4.0 or (cy2 - cy1) < 4.0:
        return False
    obj["bbox"] = [int(round(cx1)), int(round(cy1)), int(round(cx2)), int(round(cy2))]
    return True


def apply_transform(
    obj: dict[str, Any],
    dx_640: float,
    dy_640: float,
    scale: float = 1.0,
    pivot: Optional[tuple[float, float]] = None,
    model_size: tuple[int, int] = (640, 640),
) -> bool:
    s = max(0.85, min(1.18, float(scale)))
    if pivot is None:
        b = obj["bbox"]
        px, py = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
    else:
        px, py = float(pivot[0]), float(pivot[1])
    m = _identity_3x3()
    m[0, 0] = m[1, 1] = s
    m[0, 2] = px + float(dx_640) - (s * px)
    m[1, 2] = py + float(dy_640) - (s * py)
    return apply_affine_transform(obj, m, model_size=model_size)


class MaskMotionTracker:

    def __init__(
        self,
        model_size: tuple[int, int] = (640, 640),
        track_size: tuple[int, int] = (280, 280),
        history_len: int = 75,
        max_hop: int = 1,
        max_stale_frames: int = 45,
    ) -> None:
        self.model_w, self.model_h = int(model_size[0]), int(model_size[1])
        self.track_w, self.track_h = int(track_size[0]), int(track_size[1])
        self._sx_to_model = self.model_w / float(self.track_w)
        self._sy_to_model = self.model_h / float(self.track_h)
        self._sx_to_track = self.track_w / float(self.model_w)
        self._sy_to_track = self.track_h / float(self.model_h)
        self._S_to_model = np.diag([self._sx_to_model, self._sy_to_model, 1.0])
        self._S_to_track = np.diag([self._sx_to_track, self._sy_to_track, 1.0])

        self._history: deque[tuple[int, np.ndarray]] = deque(maxlen=max(10, int(history_len)))
        self._max_hop = max(1, int(max_hop))
        self._max_stale_frames = max(5, int(max_stale_frames))

        self._last_version = -1
        self._infer_frame_idx = 0
        self._tracked_frame_idx = 0
        self._items: list[dict[str, Any]] = []
        self._tracks: list[dict[str, Any]] = []

    def push_frame(self, bgr_frame: np.ndarray, frame_idx: int) -> None:
        small = cv2.resize(bgr_frame, (self.track_w, self.track_h), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        f_idx = int(frame_idx)
        if self._history and f_idx <= self._history[-1][0]:
            self._history.clear()
        self._history.append((f_idx, gray))

    def sample_roi_points(
        self,
        gray: np.ndarray,
        bbox_640: list[int],
        inside_only: bool = False,
        polygons_640: Optional[list[list[list[int]]]] = None,
    ) -> Optional[np.ndarray]:
        x1 = int(round(bbox_640[0] * self._sx_to_track))
        y1 = int(round(bbox_640[1] * self._sy_to_track))
        x2 = int(round(bbox_640[2] * self._sx_to_track))
        y2 = int(round(bbox_640[3] * self._sy_to_track))

        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        if inside_only:
            inset_x = min(max(2, int(round(bw * 0.10))), max(0, (bw - 16) // 2))
            inset_y = min(max(2, int(round(bh * 0.10))), max(0, (bh - 16) // 2))
            rx1, ry1 = max(0, x1 + inset_x), max(0, y1 + inset_y)
            rx2, ry2 = min(self.track_w, x2 - inset_x), min(self.track_h, y2 - inset_y)
        else:
            pad = 10
            rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
            rx2, ry2 = min(self.track_w, x2 + pad), min(self.track_h, y2 + pad)
        if rx2 - rx1 < 8 or ry2 - ry1 < 8:
            return None

        roi = gray[ry1:ry2, rx1:rx2]
        roi_mask = None
        if polygons_640:
            poly_canvas = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
            pts_list = []
            for poly in polygons_640:
                if len(poly) >= 3:
                    arr = np.asarray(poly, dtype=np.float32)
                    arr[:, 0] = np.rint(arr[:, 0] * self._sx_to_track) - float(rx1)
                    arr[:, 1] = np.rint(arr[:, 1] * self._sy_to_track) - float(ry1)
                    pts_list.append(arr.astype(np.int32))
            if pts_list:
                cv2.fillPoly(poly_canvas, pts_list, 255)
                roi_mask = cv2.dilate(poly_canvas, _K7_MASK)

        pts = cv2.goodFeaturesToTrack(
            roi,
            maxCorners=36,
            qualityLevel=0.006,
            minDistance=3,
            blockSize=5,
            mask=roi_mask,
        )
        if (pts is None or len(pts) < 6) and roi_mask is not None:
            wider_mask = cv2.dilate(roi_mask, _K15_MASK)
            pts = cv2.goodFeaturesToTrack(
                roi,
                maxCorners=36,
                qualityLevel=0.005,
                minDistance=3,
                blockSize=5,
                mask=wider_mask,
            )
        if pts is None or len(pts) < 4:
            return None
        pts = pts.astype(np.float32)
        pts[:, 0, 0] += float(rx1)
        pts[:, 0, 1] += float(ry1)
        return pts

    def _fit_motion_from_flow(
        self,
        p0_xy: np.ndarray,
        p1_xy: np.ndarray,
        st_fwd: np.ndarray,
        err_fwd: np.ndarray,
        p0_back_xy: np.ndarray,
        st_bwd: np.ndarray,
        inside_only: bool = False,
    ) -> tuple[np.ndarray, Optional[np.ndarray], int, bool]:
        fb_err = np.linalg.norm(p0_xy - p0_back_xy, axis=1)
        in_bounds = (
            (p1_xy[:, 0] >= 0.0)
            & (p1_xy[:, 0] < float(self.track_w))
            & (p1_xy[:, 1] >= 0.0)
            & (p1_xy[:, 1] < float(self.track_h))
        )
        valid = (st_fwd == 1) & (st_bwd == 1) & (err_fwd < 14.0) & (fb_err <= 1.8) & in_bounds
        if int(np.sum(valid)) < 4:
            return _identity_3x3(), None, 0, False

        vp0, vp1 = p0_xy[valid], p1_xy[valid]
        deltas = vp1 - vp0
        mags = np.linalg.norm(deltas, axis=1)

        move_thr = 0.35 if inside_only else 0.30
        move_ratio = 0.22 if inside_only else 0.25
        moving_mask = mags >= move_thr
        use_moving = False
        if int(np.sum(moving_mask)) >= max(4, int(len(deltas) * move_ratio)):
            mov_d = deltas[moving_mask]
            med_d = np.median(mov_d, axis=0)
            med_mag = float(np.linalg.norm(med_d))
            mov_mad = float(np.median(np.linalg.norm(mov_d - med_d, axis=1)))
            if mov_mad <= max(1.8, 0.40 * med_mag):
                use_moving = True
        sel_p0, sel_p1 = (vp0[moving_mask], vp1[moving_mask]) if use_moving else (vp0, vp1)

        m2x3, inliers = cv2.estimateAffinePartial2D(
            sel_p0,
            sel_p1,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.0,
            maxIters=120,
            confidence=0.97,
        )
        step_track = _identity_3x3()
        n_inliers = 0
        next_pts_xy = sel_p1

        if m2x3 is not None and inliers is not None:
            inl_mask = inliers.reshape(-1).astype(bool)
            n_inliers = int(np.sum(inl_mask))
            a, b = float(m2x3[0, 0]), float(m2x3[1, 0])
            sc = math.hypot(a, b)
            rot_deg = abs(math.degrees(math.atan2(b, a)))
            if n_inliers >= 4 and (0.90 <= sc <= 1.12) and rot_deg <= 18.0:
                step_track[:2, :] = m2x3
                next_pts_xy = sel_p1[inl_mask]
            else:
                m2x3 = None

        if m2x3 is None:
            med_d = np.median(sel_p1 - sel_p0, axis=0)
            step_track[0, 2] = float(med_d[0])
            step_track[1, 2] = float(med_d[1])
            n_inliers = len(sel_p0)

        c0 = np.mean(sel_p0, axis=0)
        c1_pred = (step_track[:2, :2] @ c0) + step_track[:2, 2]
        eff_mag = float(np.linalg.norm(c1_pred - c0))
        sc_now = math.hypot(float(step_track[0, 0]), float(step_track[1, 0]))
        rot_now = abs(math.degrees(math.atan2(float(step_track[1, 0]), float(step_track[0, 0]))))
        deadband = 0.22 if inside_only else 0.16
        if eff_mag < deadband and abs(sc_now - 1.0) < 0.006 and rot_now < 0.45:
            step_track = _identity_3x3()
        elif eff_mag > 90.0:
            return _identity_3x3(), None, 0, False

        step_model = self._S_to_model @ step_track @ self._S_to_track
        next_pts_arr = next_pts_xy.reshape(-1, 1, 2).astype(np.float32)
        return step_model, next_pts_arr, n_inliers, True

    def propagate_step(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> None:
        model_size = (self.model_w, self.model_h)
        objs: list[tuple[dict[str, Any], bool, Optional[list[list[list[int]]]]]] = [
            *((tr, True, None) for tr in self._tracks),
            *((it, it.get("label") == "Normal_PASS", it.get("polygons")) for it in self._items),
        ]
        n_tracks = len(self._tracks)
        slices: list[Optional[tuple[int, int]]] = []
        pts_chunks: list[np.ndarray] = []
        cursor = 0
        for obj, inside_only, polys in objs:
            pts0 = obj.get("_pts")
            if pts0 is None or len(pts0) < 12:
                pts0 = self.sample_roi_points(prev_gray, obj["bbox"], inside_only=inside_only, polygons_640=polys)
            if pts0 is not None and len(pts0) >= 4:
                n_p = len(pts0)
                pts_chunks.append(pts0)
                slices.append((cursor, cursor + n_p))
                cursor += n_p
            else:
                slices.append(None)

        flow_results: list[tuple[np.ndarray, Optional[np.ndarray], int, bool]] = [(_identity_3x3(), None, 0, False)] * len(objs)
        if pts_chunks:
            pts_all = np.vstack(pts_chunks)
            pts1, st_fwd, err_fwd = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts_all, None, **LK_PARAMS)
            if pts1 is not None and st_fwd is not None and err_fwd is not None:
                pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, pts1, None, **LK_PARAMS)
                if pts0_back is not None and st_bwd is not None:
                    p0_all = pts_all.reshape(-1, 2)
                    p1_all = pts1.reshape(-1, 2)
                    pb_all = pts0_back.reshape(-1, 2)
                    sf_all = st_fwd.reshape(-1)
                    ef_all = err_fwd.reshape(-1)
                    sb_all = st_bwd.reshape(-1)
                    for idx, sl in enumerate(slices):
                        if sl is None:
                            continue
                        a, b = sl
                        flow_results[idx] = self._fit_motion_from_flow(
                            p0_all[a:b],
                            p1_all[a:b],
                            sf_all[a:b],
                            ef_all[a:b],
                            pb_all[a:b],
                            sb_all[a:b],
                            inside_only=objs[idx][1],
                        )

        track_motions: list[tuple[list[int], np.ndarray]] = []
        next_tracks: list[dict[str, Any]] = []
        for idx, tr in enumerate(self._tracks):
            step_m, next_pts, _, ok = flow_results[idx]
            tr["_pts"] = next_pts
            if ok:
                tr["_vM"] = step_m
            else:
                step_m = _damp_step_matrix(tr["_vM"], decay=0.60)
                tr["_vM"] = step_m
            prev_bbox = list(tr["bbox"])
            if apply_affine_transform(tr, step_m, model_size=model_size):
                next_tracks.append(tr)
                track_motions.append((prev_bbox, step_m))
        self._tracks = next_tracks

        next_items: list[dict[str, Any]] = []
        for i_idx, item in enumerate(self._items):
            owner_m = _find_owner_matrix(item["bbox"], track_motions) if track_motions else None
            step_m, next_pts, n_inl, ok = flow_results[n_tracks + i_idx]
            item["_pts"] = next_pts

            if ok and n_inl >= 5:
                chosen_m = step_m
                item["_vM"] = step_m
            elif owner_m is not None:
                chosen_m = owner_m
                item["_vM"] = owner_m
            elif ok:
                chosen_m = step_m
                item["_vM"] = step_m
            else:
                chosen_m = _damp_step_matrix(item["_vM"], decay=0.55)
                item["_vM"] = chosen_m

            if apply_affine_transform(item, chosen_m, model_size=model_size):
                next_items.append(item)
        self._items = next_items

    def propagate_between(self, from_idx: int, to_idx: int) -> None:
        if to_idx <= from_idx or (not self._items and not self._tracks):
            return

        chain = [(f_idx, g) for f_idx, g in self._history if from_idx <= f_idx <= to_idx]
        if len(chain) < 2:
            return

        pos = 0
        last_pos = len(chain) - 1
        eff_hop = max(self._max_hop, 2) if last_pos > 8 else self._max_hop
        while pos < last_pos and (self._items or self._tracks):
            next_pos = min(last_pos, pos + eff_hop)
            self.propagate_step(chain[pos][1], chain[next_pos][1])
            pos = next_pos

    def align_state(
        self,
        state: dict[str, Any],
        current_frame_idx: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        curr_idx = int(current_frame_idx)
        version = int(state.get("infer_count", 0))
        infer_idx = int(state.get("frame_idx", 0))

        if version <= 0:
            self._items = []
            self._tracks = []
            self._last_version = version
            self._tracked_frame_idx = curr_idx
            return [], []

        if version != self._last_version:
            prev_tracks_by_key = {
                int(tr.get("track_key", 0)): tr
                for tr in self._tracks
                if int(tr.get("track_key", 0)) > 0
            }
            self._last_version = version
            self._infer_frame_idx = infer_idx
            self._items = [
                clone_item(det)
                for det in (state.get("display_yolo_items") or [])
                if str(det.get("label") or "").strip() != "Normal_PASS"
            ]
            self._tracks = [clone_track(tr) for tr in (state.get("visible_tracks") or [])]
            if infer_idx > 0 and curr_idx > infer_idx:
                self.propagate_between(infer_idx, curr_idx)

            for tr in self._tracks:
                tkey = int(tr.get("track_key", 0))
                old_tr = prev_tracks_by_key.get(tkey)
                if old_tr is None:
                    continue
                ob = [float(v) for v in old_tr["bbox"]]
                nb = [float(v) for v in tr["bbox"]]
                max_d = max(abs(n - o) for n, o in zip(nb, ob))
                if max_d <= 4.0:
                    blended = ob
                elif max_d <= 18.0:
                    blended = [(0.65 * o) + (0.35 * n) for o, n in zip(ob, nb)]
                else:
                    blended = [(0.25 * o) + (0.75 * n) for o, n in zip(ob, nb)]
                tr["_anchor_bbox"] = list(blended)
                tr["_M"] = _identity_3x3()
                tr["bbox"] = [int(round(v)) for v in blended]

            self._tracked_frame_idx = curr_idx
        elif curr_idx > self._tracked_frame_idx:
            if (curr_idx - self._infer_frame_idx) <= self._max_stale_frames:
                self.propagate_between(self._tracked_frame_idx, curr_idx)
            self._tracked_frame_idx = curr_idx

        return (
            [strip_internal_item(it) for it in self._items],
            [strip_internal_track(tr) for tr in self._tracks],
        )

