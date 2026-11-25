import os
import time
import argparse
import cv2

from ncnn_infer import (
    DEFAULT_CLASS_CONF_THRESHOLDS,
    draw_detections,
    load_ncnn_model,
    predict_ncnn,
)
from detection.hsv_detector import create_hsv_config, detect_blue_hsv
from detection.leak_detector import load_leak_bank, check_leak_patchcore
from detection.box_tracker import (
    BOX_STATUS_COLORS,
    create_box_tracker,
    draw_tracked_boxes,
    finalize_remaining_boxes,
    get_box_totals,
    get_live_banner_status,
    update_box_tracker,
)

BASE_VISION_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT_DIR = os.path.dirname(BASE_VISION_DIR)

DEFAULT_NCNN_MODEL = os.path.join(
    BASE_VISION_DIR,
    "datasetTraining",
    "segmentation_custom",
    "weights",
    "best_ncnn_model"
)

DEFAULT_VIDEO_PATH = os.path.join(
    PROJECT_ROOT_DIR,
    "datasetMentah",
    "videoUji",
    "VID_20261122_194619.mp4"
)

DEFAULT_RECORD_PATH = os.path.join(
    PROJECT_ROOT_DIR,
    "recordings",
    "hasil_VID_20261122_194619.mp4"
)

DEFAULT_WEBCAM_RECORD_PATH = os.path.join(
    PROJECT_ROOT_DIR,
    "recordings",
    "webcam_capture.mp4"
)

DEFAULT_PATCHCORE_BANK = os.path.join(
    BASE_VISION_DIR,
    "patchcore_normal_bank.npz"
)

WINDOW_NAME = "Packaging Inspection Stream (Press Q to quit)"


def get_source_fps(source_cap, fallback_fps=30.0):
    fps = source_cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1.0 or fps > 120.0:
        return fallback_fps
    return float(fps)


def create_temporal_filter(min_consecutive_by_class=None):
    return {
        "min_consecutive": dict(min_consecutive_by_class or {}),
        "streaks": {},
    }


def apply_temporal_filter(detections, filter_state):
    """Konfirmasi deteksi hanya jika muncul stabil minimal N frame berturut-turut."""
    min_map = filter_state["min_consecutive"]
    streaks = filter_state["streaks"]

    present_labels = {det["label"] for det in detections}
    for label in min_map:
        if label in present_labels:
            streaks[label] = streaks.get(label, 0) + 1
        else:
            streaks[label] = 0

    confirmed = []
    for det in detections:
        label = det["label"]
        required_frames = min_map.get(label, 1)
        if required_frames <= 1 or streaks.get(label, 0) >= required_frames:
            confirmed.append(det)

    return confirmed


def draw_status_overlay(annotated_frame, banner_status, box_totals, elapsed_ms, leak_score):
    if annotated_frame.shape[0] != 640 or annotated_frame.shape[1] != 640:
        overlay = cv2.resize(annotated_frame, (640, 640), interpolation=cv2.INTER_AREA)
    else:
        overlay = annotated_frame.copy()

    banner_color = BOX_STATUS_COLORS.get(banner_status, (95, 95, 95))
    cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 48), banner_color, -1)

    status_text = (
        f"{banner_status} | PASS:{box_totals['PASS']} REJ:{box_totals['REJECT']}"
        f" | {round(elapsed_ms, 1)} ms"
    )
    if leak_score > 0.0:
        status_text = status_text + f" | LEAK:{round(leak_score, 3)}"

    cv2.putText(
        overlay,
        status_text,
        (14, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )
    return overlay


def draw_footer_bar(frame_640, text, bg_color=(35, 35, 35)):
    canvas = frame_640.copy()
    h, w = canvas.shape[:2]
    bar_h = 26
    cv2.rectangle(canvas, (0, h - bar_h), (w, h), bg_color, -1)
    cv2.putText(
        canvas,
        text,
        (12, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def reopen_video_source(source_cap, video_path=""):
    if video_path and os.path.exists(video_path):
        source_cap.release()
        new_cap = cv2.VideoCapture(video_path)
        if new_cap.isOpened():
            return new_cap, True
        return new_cap, False

    ok = source_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return source_cap, bool(ok)


def is_preview_window_closed(window_name):
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return False


def get_mp4v_fourcc():
    fourcc_fn = getattr(cv2.VideoWriter, "fourcc", None)
    if fourcc_fn is not None:
        return fourcc_fn(*"mp4v")

    code = (
        ord("m")
        | (ord("p") << 8)
        | (ord("4") << 16)
        | (ord("v") << 24)
    )
    return code


def create_video_writer(output_path, width, height, fps=30.0):
    parent_dir = os.path.dirname(output_path)
    target_dir = parent_dir if parent_dir else "."
    os.makedirs(target_dir, exist_ok=True)
    fourcc = get_mp4v_fourcc()
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    return writer


def print_completed_box(record):
    if record["defects"]:
        print(
            f"[SELESAI] Box #{record['box_id']} -> {record['status']}"
            f" ({', '.join(record['defects'])})"
        )
    else:
        print(f"[SELESAI] Box #{record['box_id']} -> {record['status']}")


def collect_pass_summary(pass_number, box_tracker, prev_completed_count=0):
    pass_records = list(box_tracker["completed"][prev_completed_count:])
    pass_count = sum(1 for r in pass_records if r["status"] == "PASS")
    reject_count = sum(1 for r in pass_records if r["status"] == "REJECT")
    return {
        "pass_number": pass_number,
        "total": len(pass_records),
        "PASS": pass_count,
        "REJECT": reject_count,
        "records": pass_records,
    }


def print_pass_summary(summary):
    print(
        f"--- Selesai Putaran #{summary['pass_number']} | "
        f"Kardus: Total={summary['total']}, PASS={summary['PASS']}, REJECT={summary['REJECT']} ---"
    )
    for rec in summary["records"]:
        detail = f" ({', '.join(rec['defects'])})" if rec["defects"] else ""
        print(f"  - Box #{rec['box_id']}: {rec['status']}{detail}")


def run_stream_loop(
    source_cap,
    ncnn_model,
    hsv_config,
    leak_state,
    conf_threshold=0.45,
    class_conf_thresholds=None,
    min_consecutive_by_class=None,
    record_path="",
    show_preview=True,
    is_video_file=True,
    sync_realtime=True,
    video_path="",
    loop_video=False,
    repeat_count=1,
    keep_stats_on_loop=False,
):
    source_fps = get_source_fps(source_cap, fallback_fps=30.0 if is_video_file else 20.0)
    writer = None
    if record_path:
        writer = create_video_writer(record_path, 640, 640, fps=source_fps)

    infinite_loop = is_video_file and (loop_video or repeat_count <= 0)
    target_passes = 0 if infinite_loop else max(1, int(repeat_count))

    temporal_filter = create_temporal_filter(min_consecutive_by_class)
    box_tracker = create_box_tracker(source_fps=source_fps)

    processed_count = 0
    video_frame_idx = 0
    written_frames = 0
    skipped_total = 0
    stream_start_t = None
    total_wall_start_t = time.perf_counter()

    pass_number = 1
    prev_completed_count = 0
    pass_summaries = []
    pass_finalized = False
    last_display_frame = None

    def format_pass_label():
        if infinite_loop:
            return f"Putaran #{pass_number} (Loop)"
        if target_passes > 1 and pass_number <= target_passes:
            return f"Putaran #{pass_number}/{target_passes}"
        return f"Putaran #{pass_number}"

    def finish_current_pass(print_detail=False):
        nonlocal pass_finalized
        if pass_finalized or video_frame_idx == 0:
            return None
        for rec in finalize_remaining_boxes(box_tracker):
            print_completed_box(rec)
        summary = collect_pass_summary(pass_number, box_tracker, prev_completed_count)
        pass_summaries.append(summary)
        pass_finalized = True
        if print_detail:
            print_pass_summary(summary)
        return summary

    def start_next_pass():
        nonlocal source_cap, temporal_filter, box_tracker
        nonlocal video_frame_idx, stream_start_t, pass_number, prev_completed_count, pass_finalized
        finish_current_pass(print_detail=True)

        source_cap, ok = reopen_video_source(source_cap, video_path)
        if not ok:
            print("Gagal membuka ulang file video uji.")
            return False

        temporal_filter = create_temporal_filter(min_consecutive_by_class)
        if keep_stats_on_loop:
            prev_completed_count = len(box_tracker["completed"])
        else:
            box_tracker = create_box_tracker(source_fps=source_fps)
            prev_completed_count = 0

        video_frame_idx = 0
        stream_start_t = None
        pass_finalized = False
        pass_number += 1
        print(f"\n=== Mengulang video uji ({format_pass_label()}) ===")
        return True

    if is_video_file and (infinite_loop or target_passes > 1):
        print(f"=== Memulai video uji ({format_pass_label()}) ===")

    try:
        while True:
            ret, frame = source_cap.read()
            if not ret or frame is None:
                if not is_video_file:
                    break

                should_auto_loop = infinite_loop or (pass_number < target_passes)
                if should_auto_loop:
                    if start_next_pass():
                        continue
                    break

                if show_preview and last_display_frame is not None:
                    finish_current_pass(print_detail=True)
                    end_frame = draw_footer_bar(
                        last_display_frame,
                        f"SELESAI - Putaran #{pass_number} | [R] Ulang Video  [Q] Keluar",
                        bg_color=(40, 75, 40),
                    )
                    user_replayed = False
                    while True:
                        cv2.imshow(WINDOW_NAME, end_frame)
                        key = cv2.waitKey(50) & 0xFF
                        if key in (ord("r"), ord("R")):
                            user_replayed = True
                            break
                        if key in (ord("q"), ord("Q"), 27) or is_preview_window_closed(WINDOW_NAME):
                            break
                    if user_replayed and start_next_pass():
                        continue
                break

            video_frame_idx += 1
            start_t = time.perf_counter()

            raw_yolo_items, base_frame = predict_ncnn(
                ncnn_model,
                frame,
                conf_threshold=conf_threshold,
                class_conf_thresholds=class_conf_thresholds,
                include_polygons=True,
                draw=False,
            )
            yolo_items = apply_temporal_filter(raw_yolo_items, temporal_filter)
            hsv_items, _ = detect_blue_hsv(base_frame, hsv_config)
            leak_result = check_leak_patchcore(base_frame, leak_state)

            visible_tracks, newly_completed = update_box_tracker(
                tracker=box_tracker,
                frame_640=base_frame,
                video_frame_idx=video_frame_idx,
                yolo_items=yolo_items,
                hsv_items=hsv_items,
                leak_result=leak_result,
            )
            for rec in newly_completed:
                print_completed_box(rec)

            annotated = draw_detections(base_frame, yolo_items)
            annotated = draw_tracked_boxes(annotated, visible_tracks)

            banner_status = get_live_banner_status(visible_tracks)
            box_totals = get_box_totals(box_tracker)
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0

            display_frame = draw_status_overlay(
                annotated,
                banner_status,
                box_totals,
                elapsed_ms,
                leak_result["score"],
            )
            last_display_frame = display_frame
            processed_count += 1

            wait_ms = 1
            copies_to_write = 1
            if is_video_file and sync_realtime:
                if stream_start_t is None:
                    stream_start_t = time.perf_counter() - (1.0 / source_fps)
                else:
                    elapsed_stream = time.perf_counter() - stream_start_t
                    expected_idx = int(elapsed_stream * source_fps) + 1
                    frames_behind = expected_idx - video_frame_idx

                    if frames_behind > 0:
                        actually_skipped = 0
                        for _ in range(frames_behind):
                            if source_cap.grab():
                                actually_skipped += 1
                            else:
                                break
                        video_frame_idx += actually_skipped
                        skipped_total += actually_skipped
                        copies_to_write = 1 + actually_skipped
                    else:
                        next_target_t = video_frame_idx / source_fps
                        remaining_ms = int((next_target_t - (time.perf_counter() - stream_start_t)) * 1000.0)
                        wait_ms = max(1, remaining_ms)
                        if not show_preview and remaining_ms > 0:
                            time.sleep(remaining_ms / 1000.0)

            if writer is not None:
                for _ in range(copies_to_write):
                    writer.write(display_frame)
                    written_frames += 1

            if processed_count % 15 == 0:
                active_info = ", ".join(
                    f"Box#{tr['box_id']}:{tr['status']}" for tr in visible_tracks
                ) or "tidak ada kardus"
                pass_prefix = f"[P{pass_number}] " if is_video_file and (infinite_loop or target_passes > 1 or pass_number > 1) else ""
                print(
                    f"{pass_prefix}Frame {video_frame_idx} (proses #{processed_count}) -> "
                    f"{banner_status} [{active_info}] ({round(elapsed_ms, 1)} ms)"
                )

            if show_preview:
                if is_video_file:
                    preview_frame = draw_footer_bar(
                        display_frame,
                        f"{format_pass_label()} | [Space] Pause  [R] Ulang  [Q] Keluar",
                    )
                else:
                    preview_frame = display_frame

                cv2.imshow(WINDOW_NAME, preview_frame)
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or is_preview_window_closed(WINDOW_NAME):
                    break
                if is_video_file and key in (ord("r"), ord("R")):
                    if start_next_pass():
                        continue
                    break
                if is_video_file and key == ord(" "):
                    pause_t = time.perf_counter()
                    pause_frame = draw_footer_bar(
                        display_frame,
                        f"PAUSE - {format_pass_label()} | [Space] Lanjut  [R] Ulang  [Q] Keluar",
                        bg_color=(30, 85, 130),
                    )
                    quit_requested = False
                    restart_requested = False
                    while True:
                        cv2.imshow(WINDOW_NAME, pause_frame)
                        pkey = cv2.waitKey(50) & 0xFF
                        if pkey == ord(" "):
                            if stream_start_t is not None:
                                stream_start_t += time.perf_counter() - pause_t
                            break
                        if pkey in (ord("r"), ord("R")):
                            restart_requested = True
                            break
                        if pkey in (ord("q"), ord("Q"), 27) or is_preview_window_closed(WINDOW_NAME):
                            quit_requested = True
                            break
                    if quit_requested:
                        break
                    if restart_requested:
                        if start_next_pass():
                            continue
                        break
    except KeyboardInterrupt:
        print("\nDihentikan oleh pengguna (Ctrl+C).")

    finish_current_pass(print_detail=False)

    total_wall_s = time.perf_counter() - total_wall_start_t
    source_cap.release()
    if writer is not None:
        writer.release()
    if show_preview:
        cv2.destroyAllWindows()

    output_duration_s = (written_frames / source_fps) if source_fps > 0 else 0.0
    total_boxes = sum(s["total"] for s in pass_summaries)
    total_pass = sum(s["PASS"] for s in pass_summaries)
    total_reject = sum(s["REJECT"] for s in pass_summaries)
    print(
        f"Ringkasan: {processed_count} frame diproses, {skipped_total} frame dilewati, "
        f"{len(pass_summaries)} putaran "
        f"(FPS={round(source_fps, 2)}, durasi output={round(output_duration_s, 2)}s, "
        f"durasi stream={round(total_wall_s, 2)}s) | "
        f"Kardus: Total={total_boxes}, PASS={total_pass}, REJECT={total_reject}"
    )
    if len(pass_summaries) > 1:
        for summary in pass_summaries:
            print(
                f"  Putaran #{summary['pass_number']}: "
                f"Total={summary['total']}, PASS={summary['PASS']}, REJECT={summary['REJECT']}"
            )
            for rec in summary["records"]:
                detail = f" ({', '.join(rec['defects'])})" if rec["defects"] else ""
                print(f"    - Box #{rec['box_id']}: {rec['status']}{detail}")
    elif len(pass_summaries) == 1:
        for rec in pass_summaries[0]["records"]:
            detail = f" ({', '.join(rec['defects'])})" if rec["defects"] else ""
            print(f"  - Box #{rec['box_id']}: {rec['status']}{detail}")


def build_class_thresholds(base_conf, robek_conf):
    thresholds = {
        label: max(base_conf, default_th)
        for label, default_th in DEFAULT_CLASS_CONF_THRESHOLDS.items()
    }
    thresholds["Kemasan Robek_FAIL"] = robek_conf
    return thresholds


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time webcam or folder video inspection")
    parser.add_argument("--mode", choices=["webcam", "video"], default="video", help="Sumber input: webcam atau video")
    parser.add_argument("--camera", type=int, default=0, help="Indeks webcam (default: 0)")
    parser.add_argument("--video", type=str, default=DEFAULT_VIDEO_PATH, help="Path file video tertentu di folder")
    parser.add_argument("--model", type=str, default=DEFAULT_NCNN_MODEL, help="Folder model NCNN atau file .pt")
    parser.add_argument("--conf", type=float, default=0.45, help="Ambang batas confidence dasar YOLO")
    parser.add_argument("--robek-conf", type=float, default=0.70, help="Ambang batas confidence khusus Kemasan Robek_FAIL")
    parser.add_argument("--robek-min-frames", type=int, default=4, help="Jumlah frame berurutan minimal untuk konfirmasi Kemasan Robek_FAIL")
    parser.add_argument("--record", type=str, default="", help="Path simpan rekaman output video")
    parser.add_argument("--no-record", action="store_true", help="Nonaktifkan penyimpanan rekaman output video")
    parser.add_argument("--no-preview", action="store_true", help="Jalankan tanpa jendela preview OpenCV")
    parser.add_argument("--no-realtime", action="store_true", help="Proses semua frame tanpa melewati frame (bisa lebih lambat dari durasi asli saat preview)")
    parser.add_argument("--loop", action="store_true", help="Putar ulang video uji terus-menerus hingga Q ditekan (khusus mode video)")
    parser.add_argument("--repeat", type=int, default=1, help="Jumlah pengulangan video uji (default: 1, isi 0 untuk loop tanpa batas)")
    parser.add_argument("--keep-stats", action="store_true", help="Akumulasi hitungan Box/PASS/REJECT lintas putaran video")
    return parser.parse_args()


def main():
    args = parse_args()

    model = load_ncnn_model(args.model)
    hsv_cfg = create_hsv_config(min_area=350)
    leak_cfg = load_leak_bank(DEFAULT_PATCHCORE_BANK, threshold=0.65)
    class_thresholds = build_class_thresholds(args.conf, args.robek_conf)
    temporal_rules = {"Kemasan Robek_FAIL": max(1, args.robek_min_frames)}
    show_preview = not args.no_preview

    if args.mode == "webcam":
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print("Gagal membuka webcam index: " + str(args.camera))
            return

        rec_path = "" if args.no_record else (args.record if args.record else DEFAULT_WEBCAM_RECORD_PATH)
        run_stream_loop(
            source_cap=cap,
            ncnn_model=model,
            hsv_config=hsv_cfg,
            leak_state=leak_cfg,
            conf_threshold=args.conf,
            class_conf_thresholds=class_thresholds,
            min_consecutive_by_class=temporal_rules,
            record_path=rec_path,
            show_preview=show_preview,
            is_video_file=False,
            sync_realtime=False,
        )
        return

    if not args.video or not os.path.exists(args.video):
        print("File video tidak ditemukan: " + str(args.video))
        return

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("Gagal membuka file video: " + str(args.video))
        return

    rec_path = "" if args.no_record else (args.record if args.record else DEFAULT_RECORD_PATH)
    run_stream_loop(
        source_cap=cap,
        ncnn_model=model,
        hsv_config=hsv_cfg,
        leak_state=leak_cfg,
        conf_threshold=args.conf,
        class_conf_thresholds=class_thresholds,
        min_consecutive_by_class=temporal_rules,
        record_path=rec_path,
        show_preview=show_preview,
        is_video_file=True,
        sync_realtime=(not args.no_realtime),
        video_path=args.video,
        loop_video=args.loop,
        repeat_count=args.repeat,
        keep_stats_on_loop=args.keep_stats,
    )


if __name__ == "__main__":
    main()
