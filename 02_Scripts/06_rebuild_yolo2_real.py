"""
06_rebuild_yolo2_real.py — smoke_test_v2_HN Dataset Builder

Rebuilds the YOLO2 dataset for the smoke_test_v2_HN experiment:
  1. Re-crops YOLO2 val/test ROIs from raw real photos (no padding), writes to smoke_test_v2_HN
  2. Copies synthetic train data from smoke_test_v1_500SDG to smoke_test_v2_HN
  3. Adds 24 empty_background images as Hard Negatives (empty labels) to train split

Source label class mapping (real_refs/{category}/labels/):
    0 = The_Box  (discarded)
    1 = Stain    → YOLO2 class 0
    2 = Puncture → YOLO2 class 1

Usage:
    python 06_rebuild_yolo2_real.py
"""

import cv2
import os
import glob
import sys
import shutil
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

REAL_REFS_ROOT = os.path.join(PROJECT_ROOT, "01_Assets", "real_refs", "0408")
HN_BG_DIR      = os.path.join(REAL_REFS_ROOT, "empty_background")

V1_BASE = os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", "smoke_test_v1_500SDG")
V2_BASE = os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", "smoke_test_v2_HN")

# Roboflow class → YOLO2 class（0=Box 丟棄）
REMAP = {1: 0, 2: 1}


def filename_to_category(stem):
    if "both"      in stem: return "both"
    if "clean_box" in stem: return "clean_box"
    if "stain"     in stem: return "stain"
    if "puncture"  in stem: return "puncture"
    return None


def tight_crop_and_relabel(orig_img, full_labels_txt):
    """
    Crop tight ROI from full image using Box bbox (class 0), no padding.
    Transforms Stain(1)/Puncture(2) to ROI-relative YOLO2 coords.
    Returns (roi_640x640, yolo2_label_lines).
    """
    h, w = orig_img.shape[:2]
    box_bbox = None
    defect_rows = []

    for line in full_labels_txt.strip().splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        cls = int(parts[0])
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        if cls == 0:
            box_bbox = (cx, cy, bw, bh)
        elif cls in REMAP:
            defect_rows.append((REMAP[cls], cx, cy, bw, bh))

    if box_bbox is None:
        return None, []

    cx, cy, bw, bh = box_bbox
    x1 = max(0, int((cx - bw / 2) * w))
    y1 = max(0, int((cy - bh / 2) * h))
    x2 = min(w, int((cx + bw / 2) * w))
    y2 = min(h, int((cy + bh / 2) * h))
    roi_w, roi_h = x2 - x1, y2 - y1
    if roi_w <= 0 or roi_h <= 0:
        return None, []

    roi = cv2.resize(orig_img[y1:y2, x1:x2], (640, 640))

    yolo2_labels = []
    for (new_cls, fx_cx, fx_cy, fx_bw, fx_bh) in defect_rows:
        abs_cx = fx_cx * w;  abs_cy = fx_cy * h
        abs_bw = fx_bw * w;  abs_bh = fx_bh * h
        r_cx = (abs_cx - x1) / roi_w
        r_cy = (abs_cy - y1) / roi_h
        r_bw = abs_bw / roi_w
        r_bh = abs_bh / roi_h
        if not (0 <= r_cx <= 1 and 0 <= r_cy <= 1):
            continue
        r_bw = min(r_bw, 2 * min(r_cx, 1 - r_cx))
        r_bh = min(r_bh, 2 * min(r_cy, 1 - r_cy))
        if r_bw <= 0.005 or r_bh <= 0.005:
            continue
        yolo2_labels.append(f"{new_cls} {r_cx:.6f} {r_cy:.6f} {r_bw:.6f} {r_bh:.6f}")

    return roi, yolo2_labels


def rebuild_real_split(split):
    """從 v1 val/test 檔名列表出發，用原始圖重切無 padding ROI 存入 v2。"""
    src_img_dir = os.path.join(V1_BASE, "images", split)
    dst_img_dir = os.path.join(V2_BASE, "images", split)
    dst_lbl_dir = os.path.join(V2_BASE, "labels", split)
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lbl_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(src_img_dir, "*.jpg")) +
                   glob.glob(os.path.join(src_img_dir, "*.png")))
    ok = skip = 0

    for f in files:
        stem     = os.path.splitext(os.path.basename(f))[0]
        category = filename_to_category(stem)
        if not category:
            print(f"  [WARN] 無法判斷 category：{stem}")
            skip += 1; continue

        orig_img_path = os.path.join(REAL_REFS_ROOT, category, "images", stem + ".jpg")
        orig_lbl_path = os.path.join(REAL_REFS_ROOT, category, "labels", stem + ".txt")
        if not os.path.exists(orig_img_path):
            orig_img_path = orig_img_path.replace(".jpg", ".png")
        if not os.path.exists(orig_img_path) or not os.path.exists(orig_lbl_path):
            print(f"  [WARN] 原始檔不存在：{stem}")
            skip += 1; continue

        orig_img = cv2.imread(orig_img_path)
        with open(orig_lbl_path) as lf:
            full_labels = lf.read()

        roi, yolo2_labels = tight_crop_and_relabel(orig_img, full_labels)
        if roi is None:
            print(f"  [WARN] 找不到 Box bbox：{stem}")
            skip += 1; continue

        cv2.imwrite(os.path.join(dst_img_dir, stem + ".jpg"), roi)
        with open(os.path.join(dst_lbl_dir, stem + ".txt"), "w") as lf:
            lf.write("\n".join(yolo2_labels))

        ok += 1

    print(f"  {split}: {ok} 張完成，{skip} 跳過")


def copy_synthetic_train():
    """複製 v1 合成 train 到 v2（不重新 crop，合成資料已無 padding）。"""
    src = os.path.join(V1_BASE, "images", "train")
    dst = os.path.join(V2_BASE, "images", "train")
    src_lbl = os.path.join(V1_BASE, "labels", "train")
    dst_lbl = os.path.join(V2_BASE, "labels", "train")
    os.makedirs(dst, exist_ok=True)
    os.makedirs(dst_lbl, exist_ok=True)
    n = 0
    for f in glob.glob(os.path.join(src, "*")):
        shutil.copy2(f, dst); n += 1
    for f in glob.glob(os.path.join(src_lbl, "*.txt")):
        shutil.copy2(f, dst_lbl)
    print(f"  synthetic train: {n} 張複製完成")


def add_hn_backgrounds():
    """將 empty_background 加入 v2 train（Hard Negative，空 label）。"""
    dst_img = os.path.join(V2_BASE, "images", "train")
    dst_lbl = os.path.join(V2_BASE, "labels", "train")
    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_lbl, exist_ok=True)

    imgs = sorted(glob.glob(os.path.join(HN_BG_DIR, "*.jpg")) +
                  glob.glob(os.path.join(HN_BG_DIR, "*.png")))
    added = already = 0
    for img_path in imgs:
        stem      = os.path.splitext(os.path.basename(img_path))[0]
        dest_img  = os.path.join(dst_img, stem + ".jpg")
        dest_lbl  = os.path.join(dst_lbl, stem + ".txt")
        if os.path.exists(dest_img):
            already += 1; continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        cv2.imwrite(dest_img, cv2.resize(img, (640, 640)))
        open(dest_lbl, "w").close()          # 空 label = Hard Negative
        added += 1

    print(f"  HN Background: {added} 新增，{already} 已存在（跳過）")


if __name__ == "__main__":
    print("=" * 60)
    print("  smoke_test_v2_HN — YOLO2 Dataset Builder")
    print("=" * 60)

    print("\n[1/3] 重切 val/test 實拍 ROI（無 padding）...")
    rebuild_real_split("val")
    rebuild_real_split("test")

    print("\n[2/3] 複製合成 train（v1→v2）...")
    copy_synthetic_train()

    print("\n[3/3] 加入 empty_background Hard Negative...")
    add_hn_backgrounds()

    print("\n=== 最終統計 ===")
    for split in ["train", "val", "test"]:
        n_img = len(glob.glob(os.path.join(V2_BASE, "images", split, "*")))
        n_lbl = len(glob.glob(os.path.join(V2_BASE, "labels", split, "*.txt")))
        print(f"  {split}: {n_img} images, {n_lbl} labels")

    print("\n✅ 完成！接著執行：")
    print("   python 08_train.py --target yolo2")
