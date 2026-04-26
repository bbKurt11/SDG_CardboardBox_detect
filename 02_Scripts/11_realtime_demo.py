"""
11_realtime_demo.py — Two-Stage Real-Time YOLO Inference (Webcam)
===================================================================
Stage 1: YOLO1 detects the cardboard box in full frame
Stage 2: YOLO2 detects defects (Stain / Puncture) inside the box ROI

The ROI crop logic MIRRORS 05_cropper_yolo2.py exactly (5% padding + 640×640
resize) to avoid train/inference domain gap.

Usage:
    python 11_realtime_demo.py                   # webcam index 0
    python 11_realtime_demo.py --source 1        # webcam index 1
    python 11_realtime_demo.py --no-yolo2        # only box detection

Keyboard shortcuts:
    Q / ESC   Quit
    S         Save current frame to 06_Raw_Output/predict_snapshots/

Overlay colours:
    Green  = The Box    (YOLO1)
    Blue   = Stain      (YOLO2)
    Yellow = Puncture   (YOLO2)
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

YOLO1_EXP = "production_v2_HN"          # YOLO1 模型（含 22 HN，best.pt 已排除 P001）
YOLO2_EXP = "production_v1_hybrid_v2"   # YOLO2 模型（最佳 FP/TP 平衡）
DEFAULT_YOLO1 = os.path.join(PROJECT_ROOT, "07_Models", YOLO1_EXP, "yolo1", "weights", "best.pt")
DEFAULT_YOLO2 = os.path.join(PROJECT_ROOT, "07_Models", YOLO2_EXP, "yolo2", "weights", "best.pt")
SNAPSHOT_DIR  = os.path.join(PROJECT_ROOT, "06_Raw_Output", "predict_snapshots")

COLOR_BOX      = (0,   220,  0)
COLOR_STAIN    = (220,  50,  50)
COLOR_PUNCTURE = (0,   220, 220)
COLOR_LABEL_BG = (20,   20,  20)

PADDING_RATIO   = 0.05   # must match 05_cropper_yolo2.py
YOLO_INPUT_SIZE = 640
# conf 已依 test 72 張的 FP/TP sweep 最佳化：
#   YOLO1 0.50：穩定框出紙箱，過濾低信心雜訊
#   YOLO2 0.40：noultaug FP 2/46，defect hit 19/26（conf=0.30 時 FP=7）
CONF_YOLO1      = 0.50
CONF_YOLO2      = 0.40


def parse_args():
    parser = argparse.ArgumentParser(description="Two-stage YOLO webcam demo")
    parser.add_argument("--source",  default="0",
                        help="Camera index (default: 0)")
    parser.add_argument("--yolo1",   default=DEFAULT_YOLO1)
    parser.add_argument("--yolo2",   default=DEFAULT_YOLO2)
    parser.add_argument("--no-yolo2", action="store_true",
                        help="Skip YOLO2 (only show box detection)")
    parser.add_argument("--conf1",   type=float, default=CONF_YOLO1)
    parser.add_argument("--conf2",   type=float, default=CONF_YOLO2)
    parser.add_argument("--device",  default="0")
    parser.add_argument("--save-all", action="store_true",
                        help="Save every frame (not just on S key)")
    return parser.parse_args()


def load_models(yolo1_path: str, yolo2_path: str, use_yolo2: bool):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    print(f"[INFO] Loading YOLO1: {yolo1_path}")
    if not os.path.isfile(yolo1_path):
        print(f"[ERROR] YOLO1 weights not found: {yolo1_path}")
        sys.exit(1)
    model1 = YOLO(yolo1_path)

    model2 = None
    if use_yolo2:
        print(f"[INFO] Loading YOLO2: {yolo2_path}")
        if not os.path.isfile(yolo2_path):
            print(f"[WARN] YOLO2 weights not found, running box-only.")
        else:
            model2 = YOLO(yolo2_path)

    return model1, model2


def crop_box_roi(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int):
    """Mirror 05_cropper_yolo2.py: 5% padding + 640×640 resize."""
    h, w = frame.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    pad_x = int(bw * PADDING_RATIO)
    pad_y = int(bh * PADDING_RATIO)

    pad_x1 = max(0, x1 - pad_x)
    pad_y1 = max(0, y1 - pad_y)
    pad_x2 = min(w, x2 + pad_x)
    pad_y2 = min(h, y2 + pad_y)

    roi = frame[pad_y1:pad_y2, pad_x1:pad_x2]
    roi_640 = cv2.resize(roi, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE))
    return roi_640, pad_x1, pad_y1, pad_x2, pad_y2


def project_defect_bbox(rx1, ry1, rx2, ry2, pad_x1, pad_y1, pad_x2, pad_y2):
    roi_w = pad_x2 - pad_x1
    roi_h = pad_y2 - pad_y1
    sx = roi_w / YOLO_INPUT_SIZE
    sy = roi_h / YOLO_INPUT_SIZE
    return (int(pad_x1 + rx1 * sx), int(pad_y1 + ry1 * sy),
            int(pad_x1 + rx2 * sx), int(pad_y1 + ry2 * sy))


def draw_label(img, text, x, y, color, font_scale=0.55, thickness=1):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(img, (x, y - th - baseline - 4), (x + tw + 4, y + baseline), COLOR_LABEL_BG, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)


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
    results2 = model2.predict(roi_640, conf=conf2, verbose=False)
    boxes2 = results2[0].boxes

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


def main():
    args = parse_args()
    use_yolo2 = not args.no_yolo2
    model1, model2 = load_models(args.yolo1, args.yolo2, use_yolo2)

    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {args.source}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera opened: {actual_w}×{actual_h}  |  Q/ESC=quit  S=snapshot")

    fps_deque = []
    t_prev = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame read failed, retrying...")
            continue

        annotated = annotate_frame(frame, model1, model2, args.conf1, args.conf2)

        t_now = time.perf_counter()
        fps_deque.append(1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        if len(fps_deque) > 20:
            fps_deque.pop(0)
        fps_avg = sum(fps_deque) / len(fps_deque)
        cv2.putText(annotated, f"FPS {fps_avg:.1f}", (actual_w - 110, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow("CardboardBox Realtime Demo  [Q/ESC=quit  S=snapshot]", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        if key in (ord('s'), ord('S')):
            ts = time.strftime("%Y%m%d_%H%M%S")
            snap_path = os.path.join(SNAPSHOT_DIR, f"snap_{ts}.jpg")
            cv2.imwrite(snap_path, annotated)
            print(f"[SNAP] {snap_path}")

        if args.save_all:
            ts = time.strftime("%Y%m%d_%H%M%S_%f")
            cv2.imwrite(os.path.join(SNAPSHOT_DIR, f"frame_{ts}.jpg"), annotated)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
