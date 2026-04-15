"""
09_predict.py — Two-Stage Real-Time YOLO Inference
===================================================
Stage 1: YOLO1 detects the cardboard box in full frame
Stage 2: YOLO2 detects defects (Stain / Puncture) inside the box ROI

The crop logic here MIRRORS 05_cropper_yolo2.py exactly (5% padding + 640×640 resize)
to avoid train/inference domain gap.

Usage:
    # Webcam real-time
    python 09_predict.py

    # Specific webcam index
    python 09_predict.py --source 0

    # Single image or folder
    python 09_predict.py --source path/to/image.jpg
    python 09_predict.py --source path/to/folder/

    # Custom model paths
    python 09_predict.py --yolo1 ../07_Models/yolo1/weights/best.pt \
                         --yolo2 ../07_Models/yolo2/weights/best.pt

    # Disable YOLO2 (only show box detection)
    python 09_predict.py --no-yolo2

Overlay colours (matching QA visualization conventions):
    Green  = The Box    (YOLO1)
    Blue   = Stain      (YOLO2)
    Yellow = Puncture   (YOLO2)

Keyboard shortcuts (webcam mode):
    Q / ESC   Quit
    S         Save current frame to 06_Raw_Output/predict_snapshots/
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# ── Default model paths ────────────────────────────────────────────────────
DEFAULT_YOLO1 = os.path.join(PROJECT_ROOT, "07_Models", "yolo1", "weights", "best.pt")
DEFAULT_YOLO2 = os.path.join(PROJECT_ROOT, "07_Models", "yolo2", "weights", "best.pt")
SNAPSHOT_DIR  = os.path.join(PROJECT_ROOT, "06_Raw_Output", "predict_snapshots")

# ── Overlay colours (BGR) ──────────────────────────────────────────────────
COLOR_BOX       = (0,   220,  0)    # green  — The Box
COLOR_STAIN     = (220,  50,  50)   # blue   — Stain
COLOR_PUNCTURE  = (0,   220, 220)   # yellow — Puncture
COLOR_LABEL_BG  = (20,   20,  20)

# ── Inference constants ────────────────────────────────────────────────────
PADDING_RATIO   = 0.05   # must match 05_cropper_yolo2.py
YOLO_INPUT_SIZE = 640
CONF_YOLO1      = 0.35
CONF_YOLO2      = 0.30


def parse_args():
    parser = argparse.ArgumentParser(description="Two-stage YOLO inference")
    parser.add_argument("--source",  default="0",
                        help="Camera index (0,1,...), image path, or folder path")
    parser.add_argument("--yolo1",   default=DEFAULT_YOLO1,
                        help="Path to YOLO1 best.pt")
    parser.add_argument("--yolo2",   default=DEFAULT_YOLO2,
                        help="Path to YOLO2 best.pt")
    parser.add_argument("--no-yolo2", action="store_true",
                        help="Skip YOLO2 (only show box detection)")
    parser.add_argument("--conf1",   type=float, default=CONF_YOLO1,
                        help="YOLO1 confidence threshold")
    parser.add_argument("--conf2",   type=float, default=CONF_YOLO2,
                        help="YOLO2 confidence threshold")
    parser.add_argument("--device",  default="0",
                        help="CUDA device or 'cpu'")
    parser.add_argument("--save",    action="store_true",
                        help="Save annotated output to 06_Raw_Output/predict_snapshots/")
    return parser.parse_args()


def load_models(yolo1_path: str, yolo2_path: str, use_yolo2: bool, device: str):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    print(f"[INFO] Loading YOLO1 from: {yolo1_path}")
    if not os.path.isfile(yolo1_path):
        print(f"[ERROR] YOLO1 weights not found: {yolo1_path}")
        print("        Train first: python 08_train.py --target yolo1")
        sys.exit(1)
    model1 = YOLO(yolo1_path)

    model2 = None
    if use_yolo2:
        print(f"[INFO] Loading YOLO2 from: {yolo2_path}")
        if not os.path.isfile(yolo2_path):
            print(f"[WARNING] YOLO2 weights not found: {yolo2_path}")
            print("          Continuing without YOLO2 (box detection only).")
        else:
            model2 = YOLO(yolo2_path)

    return model1, model2


def crop_box_roi(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int):
    """
    Crop the box ROI with 5% padding and resize to 640×640.
    Mirrors 05_cropper_yolo2.py logic exactly.
    Returns (roi_640, pad_x1, pad_y1, pad_x2, pad_y2) — padded bbox in original frame coords.
    """
    h, w = frame.shape[:2]

    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(bw * PADDING_RATIO)
    pad_y = int(bh * PADDING_RATIO)

    pad_x1 = max(0, x1 - pad_x)
    pad_y1 = max(0, y1 - pad_y)
    pad_x2 = min(w, x2 + pad_x)
    pad_y2 = min(h, y2 + pad_y)

    roi = frame[pad_y1:pad_y2, pad_x1:pad_x2]
    roi_640 = cv2.resize(roi, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE))
    return roi_640, pad_x1, pad_y1, pad_x2, pad_y2


def project_defect_bbox(roi_bx1, roi_by1, roi_bx2, roi_by2,
                        pad_x1, pad_y1, pad_x2, pad_y2):
    """
    Back-project a defect bbox from ROI-640 coordinates to original frame coordinates.
    """
    roi_w = pad_x2 - pad_x1
    roi_h = pad_y2 - pad_y1
    scale_x = roi_w / YOLO_INPUT_SIZE
    scale_y = roi_h / YOLO_INPUT_SIZE

    fx1 = int(pad_x1 + roi_bx1 * scale_x)
    fy1 = int(pad_y1 + roi_by1 * scale_y)
    fx2 = int(pad_x1 + roi_bx2 * scale_x)
    fy2 = int(pad_y1 + roi_by2 * scale_y)
    return fx1, fy1, fx2, fy2


def draw_label(img, text, x, y, color, font_scale=0.55, thickness=1):
    """Draw a label with a dark background for readability."""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    # Background rect
    cv2.rectangle(img, (x, y - th - baseline - 4), (x + tw + 4, y + baseline), COLOR_LABEL_BG, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)


def annotate_frame(frame: np.ndarray, model1, model2,
                   conf1: float, conf2: float) -> np.ndarray:
    """Run two-stage inference and return annotated frame."""
    out = frame.copy()
    h, w = frame.shape[:2]

    # ── Stage 1: YOLO1 — detect box ───────────────────────────────────────
    results1 = model1.predict(frame, conf=conf1, verbose=False)
    boxes1 = results1[0].boxes

    if boxes1 is None or len(boxes1) == 0:
        cv2.putText(out, "No box detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 200), 2)
        return out

    # Pick highest-confidence box
    confs1 = boxes1.conf.cpu().numpy()
    best_idx = int(np.argmax(confs1))
    bx1, by1, bx2, by2 = boxes1.xyxy[best_idx].cpu().numpy().astype(int)

    # Draw green box
    cv2.rectangle(out, (bx1, by1), (bx2, by2), COLOR_BOX, 2)
    draw_label(out, f"The Box {confs1[best_idx]:.2f}", bx1, by1, COLOR_BOX)

    if model2 is None:
        return out

    # ── Stage 2: Crop ROI → YOLO2 — detect defects ───────────────────────
    roi_640, pad_x1, pad_y1, pad_x2, pad_y2 = crop_box_roi(frame, bx1, by1, bx2, by2)

    results2 = model2.predict(roi_640, conf=conf2, verbose=False)
    boxes2 = results2[0].boxes

    CLASS_COLORS = {0: (COLOR_STAIN,    "Stain"),
                    1: (COLOR_PUNCTURE, "Puncture")}

    if boxes2 is not None and len(boxes2) > 0:
        for i in range(len(boxes2)):
            cls   = int(boxes2.cls[i].cpu().numpy())
            conf  = float(boxes2.conf[i].cpu().numpy())
            rx1, ry1, rx2, ry2 = boxes2.xyxy[i].cpu().numpy().astype(int)

            fx1, fy1, fx2, fy2 = project_defect_bbox(
                rx1, ry1, rx2, ry2, pad_x1, pad_y1, pad_x2, pad_y2)

            color, label = CLASS_COLORS.get(cls, ((128, 128, 128), f"cls{cls}"))
            cv2.rectangle(out, (fx1, fy1), (fx2, fy2), color, 2)
            draw_label(out, f"{label} {conf:.2f}", fx1, fy1, color)

    return out


def process_image(image_path: str, model1, model2, conf1: float, conf2: float,
                  save: bool):
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[WARNING] Cannot read image: {image_path}")
        return

    annotated = annotate_frame(frame, model1, model2, conf1, conf2)

    cv2.imshow("CardboardBox Predict", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if save:
        os.makedirs(SNAPSHOT_DIR, exist_ok=True)
        name = f"pred_{Path(image_path).stem}.jpg"
        out_path = os.path.join(SNAPSHOT_DIR, name)
        cv2.imwrite(out_path, annotated)
        print(f"[SAVED] {out_path}")


def run_webcam(source_idx: int, model1, model2, conf1: float, conf2: float,
               save_all: bool):
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(source_idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {source_idx}")
        sys.exit(1)

    # Try to set 640×480 for speed; fall back gracefully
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
            print("[WARNING] Frame read failed, retrying...")
            continue

        annotated = annotate_frame(frame, model1, model2, conf1, conf2)

        # FPS overlay
        t_now = time.perf_counter()
        fps_deque.append(1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        if len(fps_deque) > 20:
            fps_deque.pop(0)
        fps_avg = sum(fps_deque) / len(fps_deque)
        cv2.putText(annotated, f"FPS {fps_avg:.1f}", (actual_w - 110, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow("CardboardBox Predict  [Q/ESC=quit  S=snapshot]", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):   # Q or ESC
            break
        if key in (ord('s'), ord('S')):
            ts = time.strftime("%Y%m%d_%H%M%S")
            snap_path = os.path.join(SNAPSHOT_DIR, f"snap_{ts}.jpg")
            cv2.imwrite(snap_path, annotated)
            print(f"[SNAP] {snap_path}")

        if save_all:
            ts = time.strftime("%Y%m%d_%H%M%S_%f")
            cv2.imwrite(os.path.join(SNAPSHOT_DIR, f"frame_{ts}.jpg"), annotated)

    cap.release()
    cv2.destroyAllWindows()


def main():
    args = parse_args()
    use_yolo2 = not args.no_yolo2

    model1, model2 = load_models(args.yolo1, args.yolo2, use_yolo2, args.device)

    # ── Determine source type ─────────────────────────────────────────────
    src = args.source

    # Camera index
    if src.isdigit():
        run_webcam(int(src), model1, model2, args.conf1, args.conf2, args.save)
        return

    src_path = Path(src)
    if not src_path.exists():
        print(f"[ERROR] Source not found: {src}")
        sys.exit(1)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    if src_path.is_file():
        process_image(str(src_path), model1, model2, args.conf1, args.conf2, args.save)

    elif src_path.is_dir():
        image_files = sorted([p for p in src_path.iterdir()
                               if p.suffix.lower() in image_exts])
        if not image_files:
            print(f"[ERROR] No images found in {src}")
            sys.exit(1)
        print(f"[INFO] Processing {len(image_files)} images from {src}")
        for img_path in image_files:
            process_image(str(img_path), model1, model2, args.conf1, args.conf2, args.save)


if __name__ == "__main__":
    main()
