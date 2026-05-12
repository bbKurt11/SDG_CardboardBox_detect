"""
11b_predict_video.py — Two-Stage YOLO Inference on Video Files
==============================================================
Processes every video in INPUT_DIR through the YOLO1 → crop → YOLO2 pipeline
and writes annotated output videos to OUTPUT_DIR (same name + _annotated suffix).

Usage:
    python 11b_predict_video.py
    python 11b_predict_video.py --input path/to/videos --output path/to/results

Supported formats: mp4, mov, avi, mkv
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

YOLO1_EXP = "production_v2_HN"
YOLO2_EXP = "production_v1_hybrid_v2"
DEFAULT_YOLO1  = os.path.join(PROJECT_ROOT, "07_Models", YOLO1_EXP, "yolo1", "weights", "best.pt")
DEFAULT_YOLO2  = os.path.join(PROJECT_ROOT, "07_Models", YOLO2_EXP, "yolo2", "weights", "best.pt")
DEFAULT_INPUT  = os.path.join(PROJECT_ROOT, "06_Raw_Output", "predict_videos_input")
DEFAULT_OUTPUT = os.path.join(PROJECT_ROOT, "06_Raw_Output", "predict_videos_output")

SUPPORTED_EXTS = {".mp4", ".mov", ".avi", ".mkv"}

COLOR_BOX      = (0,   220,  0)
COLOR_STAIN    = (220,  50,  50)
COLOR_PUNCTURE = (0,   220, 220)
COLOR_LABEL_BG = (20,   20,  20)

PADDING_RATIO   = 0.05
YOLO_INPUT_SIZE = 640
CONF_YOLO1      = 0.50
CONF_YOLO2      = 0.40


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input",  default=DEFAULT_INPUT)
    p.add_argument("--output", default=DEFAULT_OUTPUT)
    p.add_argument("--yolo1",  default=DEFAULT_YOLO1)
    p.add_argument("--yolo2",  default=DEFAULT_YOLO2)
    p.add_argument("--conf1",  type=float, default=CONF_YOLO1)
    p.add_argument("--conf2",  type=float, default=CONF_YOLO2)
    p.add_argument("--no-yolo2", action="store_true")
    return p.parse_args()


def load_models(yolo1_path, yolo2_path, use_yolo2):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed.")
        sys.exit(1)
    if not os.path.isfile(yolo1_path):
        print(f"[ERROR] YOLO1 not found: {yolo1_path}")
        sys.exit(1)
    model1 = YOLO(yolo1_path)
    model2 = YOLO(yolo2_path) if use_yolo2 and os.path.isfile(yolo2_path) else None
    return model1, model2


def crop_box_roi(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    px = int(bw * PADDING_RATIO)
    py = int(bh * PADDING_RATIO)
    px1 = max(0, x1 - px);  py1 = max(0, y1 - py)
    px2 = min(w, x2 + px);  py2 = min(h, y2 + py)
    roi = frame[py1:py2, px1:px2]
    return cv2.resize(roi, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE)), px1, py1, px2, py2


def project_defect_bbox(rx1, ry1, rx2, ry2, px1, py1, px2, py2):
    sx = (px2 - px1) / YOLO_INPUT_SIZE
    sy = (py2 - py1) / YOLO_INPUT_SIZE
    return (int(px1 + rx1 * sx), int(py1 + ry1 * sy),
            int(px1 + rx2 * sx), int(py1 + ry2 * sy))


def draw_label(img, text, x, y, color):
    fs, th = 0.55, 1
    (tw, th_), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    cv2.rectangle(img, (x, y - th_ - bl - 4), (x + tw + 4, y + bl), COLOR_LABEL_BG, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, color, th, cv2.LINE_AA)


def annotate_frame(frame, model1, model2, conf1, conf2):
    out = frame.copy()
    results1 = model1.predict(frame, conf=conf1, verbose=False)
    boxes1 = results1[0].boxes
    if boxes1 is None or len(boxes1) == 0:
        cv2.putText(out, "No box detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 200), 2)
        return out

    confs1 = boxes1.conf.cpu().numpy()
    best = int(np.argmax(confs1))
    bx1, by1, bx2, by2 = boxes1.xyxy[best].cpu().numpy().astype(int)
    cv2.rectangle(out, (bx1, by1), (bx2, by2), COLOR_BOX, 2)
    draw_label(out, f"The Box {confs1[best]:.2f}", bx1, by1, COLOR_BOX)

    if model2 is None:
        return out

    roi_640, px1, py1, px2, py2 = crop_box_roi(frame, bx1, by1, bx2, by2)
    boxes2 = model2.predict(roi_640, conf=conf2, verbose=False)[0].boxes
    CLASS_COLORS = {0: (COLOR_STAIN, "Stain"), 1: (COLOR_PUNCTURE, "Puncture")}
    if boxes2 is not None and len(boxes2) > 0:
        for i in range(len(boxes2)):
            cls = int(boxes2.cls[i].cpu().numpy())
            c   = float(boxes2.conf[i].cpu().numpy())
            rx1, ry1, rx2, ry2 = boxes2.xyxy[i].cpu().numpy().astype(int)
            fx1, fy1, fx2, fy2 = project_defect_bbox(rx1, ry1, rx2, ry2, px1, py1, px2, py2)
            color, label = CLASS_COLORS.get(cls, ((128, 128, 128), f"cls{cls}"))
            cv2.rectangle(out, (fx1, fy1), (fx2, fy2), color, 2)
            draw_label(out, f"{label} {c:.2f}", fx1, fy1, color)
    return out


def process_video(video_path, out_path, model1, model2, conf1, conf2):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [ERROR] Cannot open: {video_path}")
        return

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        # avc1 在某些環境（缺 OpenH264 DLL）會失敗，退回 mp4v
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        print(f"  [ERROR] VideoWriter 無法開啟輸出：{out_path}（{width}x{height} @ {fps:.3f}fps）")
        cap.release()
        return

    print(f"  {width}x{height} @ {fps:.1f}fps  ({total} frames)")
    t0 = time.perf_counter()
    n = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated = annotate_frame(frame, model1, model2, conf1, conf2)
        writer.write(annotated)
        n += 1
        if n % 30 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  {n}/{total} frames  ({n/elapsed:.1f} fps processing)", end="\r")

    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t0
    print(f"\n  Done: {n} frames in {elapsed:.1f}s  ->  {out_path}")


def main():
    args = parse_args()
    os.makedirs(args.input,  exist_ok=True)
    os.makedirs(args.output, exist_ok=True)

    print(f"[INFO] Loading YOLO1: {args.yolo1}")
    print(f"[INFO] Loading YOLO2: {args.yolo2}")
    model1, model2 = load_models(args.yolo1, args.yolo2, not args.no_yolo2)

    videos = sorted(
        f for f in os.listdir(args.input)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS
    )

    if not videos:
        print(f"[INFO] No video files found in: {args.input}")
        print(f"       Put .mp4 / .mov / .avi / .mkv files there and re-run.")
        return

    print(f"[INFO] Found {len(videos)} video(s)  conf1={args.conf1}  conf2={args.conf2}")
    for fname in videos:
        stem, ext = os.path.splitext(fname)
        out_fname = stem + "_annotated.mp4"
        print(f"\n[{fname}]")
        process_video(
            os.path.join(args.input,  fname),
            os.path.join(args.output, out_fname),
            model1, model2, args.conf1, args.conf2,
        )

    print(f"\n[DONE] Results saved to: {args.output}")


if __name__ == "__main__":
    main()
