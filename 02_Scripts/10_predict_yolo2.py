"""
10_predict_yolo2.py — YOLO2 Single-Stage Prediction (Defect Detection)
========================================================================
Runs the trained YOLO2 model on 05_Dataset_YOLO2/images/test/ (pre-cropped
ROIs of real photos) and writes annotated outputs to
06_Raw_Output/predict_yolo2/.

The inputs here are already ROI crops — this script does NOT run YOLO1.
For end-to-end two-stage inference see 11_realtime_demo.py.

Usage:
    python 10_predict_yolo2.py                   # defaults (YOLO2 test set)
    python 10_predict_yolo2.py --conf 0.20       # lower confidence threshold
    python 10_predict_yolo2.py --weights ../07_Models/yolo2/weights/last.pt

Overlay: Blue = Stain (0)   Yellow = Puncture (1)
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

EXPERIMENT_NAME = "production_v1_realonly_fair"  # 與 08_train.py 保持一致
DEFAULT_WEIGHTS = os.path.join(PROJECT_ROOT, "07_Models", EXPERIMENT_NAME, "yolo2", "weights", "best.pt")
TEST_DIR        = os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", "production_v1_realonly", "images", "test")
OUTPUT_DIR      = os.path.join(PROJECT_ROOT, "06_Raw_Output", "predict_yolo2", EXPERIMENT_NAME)

COLOR_STAIN    = (220,  50,  50)
COLOR_PUNCTURE = (0,   220, 220)
COLOR_LABEL_BG = (20,   20,  20)
CONF_DEFAULT   = 0.30

CLASS_COLORS = {0: (COLOR_STAIN,    "Stain"),
                1: (COLOR_PUNCTURE, "Puncture")}


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO2 prediction on test set")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS,
                        help="Path to YOLO2 best.pt")
    parser.add_argument("--conf", type=float, default=CONF_DEFAULT,
                        help="Confidence threshold")
    parser.add_argument("--device", default="0",
                        help="CUDA device or 'cpu'")
    return parser.parse_args()


def draw_label(img, text, x, y, color, font_scale=0.55, thickness=1):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(img, (x, y - th - baseline - 4), (x + tw + 4, y + baseline), COLOR_LABEL_BG, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)


def annotate(frame: np.ndarray, model, conf: float) -> tuple:
    """Returns (annotated_frame, n_defects)."""
    out = frame.copy()
    results = model.predict(frame, conf=conf, verbose=False)
    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        return out, 0

    for i in range(len(boxes)):
        cls = int(boxes.cls[i].cpu().numpy())
        c   = float(boxes.conf[i].cpu().numpy())
        x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)

        color, label = CLASS_COLORS.get(cls, ((128, 128, 128), f"cls{cls}"))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        draw_label(out, f"{label} {c:.2f}", x1, y1, color)

    return out, len(boxes)


def main():
    args = parse_args()

    if not os.path.isfile(args.weights):
        print(f"[ERROR] Weights not found: {args.weights}")
        print("        Train first: python 08_train.py --target yolo2")
        sys.exit(1)

    if not os.path.isdir(TEST_DIR):
        print(f"[ERROR] Test directory not found: {TEST_DIR}")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    print(f"[INFO] Loading YOLO2 from: {args.weights}")
    model = YOLO(args.weights)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_files = sorted([p for p in Path(TEST_DIR).iterdir()
                          if p.suffix.lower() in image_exts])
    if not image_files:
        print(f"[ERROR] No images found in {TEST_DIR}")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"[INFO] Processing {len(image_files)} ROI images → {OUTPUT_DIR}")

    hits = 0
    for img_path in image_files:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"[WARN] Cannot read: {img_path.name}")
            continue

        annotated, n = annotate(frame, model, args.conf)
        if n > 0:
            hits += 1

        out_path = os.path.join(OUTPUT_DIR, f"pred_{img_path.stem}.jpg")
        cv2.imwrite(out_path, annotated)

    print(f"\n[DONE] {hits}/{len(image_files)} ROIs had defect detections")
    print(f"       Outputs → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
