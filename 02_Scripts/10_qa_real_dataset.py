"""
10_qa_real_dataset.py — Real-image Dataset QA Visualizer
=========================================================
Draws bounding-box overlays for every image in the YOLO1 and YOLO2
val / test splits so you can visually verify that labels are correct.

Output folders:
    06_Raw_Output/qa_visualization/
    ├── yolo1/
    │   ├── val/     green  = The Box  (class 0)
    │   └── test/    green  = The Box  (class 0)
    └── yolo2/
        ├── val/     blue   = Stain    (class 0)
        │            yellow = Puncture (class 1)
        └── test/    same colours

Usage:
    python 10_qa_real_dataset.py            # both YOLO1 and YOLO2
    python 10_qa_real_dataset.py --yolo 1   # only YOLO1
    python 10_qa_real_dataset.py --yolo 2   # only YOLO2
    python 10_qa_real_dataset.py --split val  # only val
"""

import argparse
import cv2
import glob
import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# ── colour / label maps ───────────────────────────────────────────────────
YOLO1_COLORS = {0: (0, 220, 0)}
YOLO1_NAMES  = {0: "Box"}

YOLO2_COLORS = {0: (220, 80,  50),   # blue  — Stain
                1: (0,  220, 220)}   # yellow — Puncture
YOLO2_NAMES  = {0: "Stain", 1: "Puncture"}


def draw_label(img, text, x, y, color):
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(img, (x, y - th - bl - 4), (x + tw + 4, y + bl), (20, 20, 20), -1)
    cv2.putText(img, text, (x + 2, y - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)


def visualise_split(img_dir, lbl_dir, out_dir, color_map, name_map, split_tag, **_):
    os.makedirs(out_dir, exist_ok=True)

    img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) +
                       glob.glob(os.path.join(img_dir, "*.png")))
    if not img_paths:
        print(f"  [SKIP] no images in {img_dir}")
        return 0

    saved = 0
    for img_path in img_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(lbl_dir, stem + ".txt")

        img = cv2.imread(img_path)
        if img is None:
            print(f"  [WARN] cannot read: {img_path}")
            continue
        H, W = img.shape[:2]

        # parse labels
        boxes = []
        if os.path.isfile(lbl_path):
            for line in open(lbl_path).read().strip().splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                cls = int(p[0])
                cx, cy, bw, bh = float(p[1]), float(p[2]), float(p[3]), float(p[4])
                x1 = int((cx - bw / 2) * W)
                y1 = int((cy - bh / 2) * H)
                x2 = int((cx + bw / 2) * W)
                y2 = int((cy + bh / 2) * H)
                boxes.append((cls, x1, y1, x2, y2))

        # draw boxes
        for cls, x1, y1, x2, y2 in boxes:
            color = color_map.get(cls, (128, 128, 128))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            draw_label(img, name_map.get(cls, f"cls{cls}"), x1, y1, color)

        # empty-label badge
        if not boxes:
            cv2.putText(img, "no label (clean)", (6, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1, cv2.LINE_AA)

        # watermark
        n_box = len(boxes)
        info  = f"{split_tag} | {stem} | {n_box} box{'es' if n_box != 1 else ''}"
        cv2.putText(img, info, (6, H - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imwrite(os.path.join(out_dir, f"qa_{stem}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        saved += 1

    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolo",  choices=["1", "2"], default=None,
                        help="Which YOLO dataset to QA (default: both)")
    parser.add_argument("--split", choices=["val", "test"], default=None,
                        help="Which split to QA (default: both)")
    args = parser.parse_args()

    targets = []

    if args.yolo in (None, "1"):
        y1_root = os.path.join(PROJECT_ROOT, "04_Dataset_YOLO1")
        qa_y1   = os.path.join(PROJECT_ROOT, "06_Raw_Output", "qa_visualization", "yolo1_real")
        for split in (["val", "test"] if args.split is None else [args.split]):
            targets.append(dict(
                img_dir   = os.path.join(y1_root, "images", split),
                lbl_dir   = os.path.join(y1_root, "labels", split),
                out_dir   = os.path.join(qa_y1, split),
                color_map = YOLO1_COLORS,
                name_map  = YOLO1_NAMES,
                split_tag = f"YOLO1/{split}",
            ))

    if args.yolo in (None, "2"):
        y2_root = os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2")
        qa_y2   = os.path.join(PROJECT_ROOT, "06_Raw_Output", "qa_visualization", "yolo2_real")
        for split in (["val", "test"] if args.split is None else [args.split]):
            targets.append(dict(
                img_dir   = os.path.join(y2_root, "images", split),
                lbl_dir   = os.path.join(y2_root, "labels", split),
                out_dir   = os.path.join(qa_y2, split),
                color_map = YOLO2_COLORS,
                name_map  = YOLO2_NAMES,
                split_tag = f"YOLO2/{split}",
            ))

    total = 0
    for t in targets:
        n = visualise_split(**t)
        print(f"  {t['split_tag']:<14} {n:>3} QA images  →  {t['out_dir']}")
        total += n

    print(f"\nDone. {total} QA images total.")
    print(f"Output root: {os.path.join(PROJECT_ROOT, '06_Raw_Output', 'qa_visualization')}")


if __name__ == "__main__":
    main()
