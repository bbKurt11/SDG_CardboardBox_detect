"""
_compare_intersection_yolo2.py — 5 組 YOLO2 模型在共同 40 張 test 上的疊圖對比

解決 L2（不同實驗 test 集大小不一致）的 apples-to-apples 比較問題。

Test set intersection = hybrid_v2 / realonly 的 40 張（其他實驗 84 張的子集）：
  5 stain + 5 puncture + 4 both + 26 clean_box

對 5 組 best.pt 各預測一次，輸出 5-panel 並排對比圖：
  realonly_fair | noaug | noultaug | hybrid_v1 | hybrid_v2

Output: 06_Raw_Output/predict_yolo2/_compare_intersection_40/cmp_<stem>.jpg
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# 5 組 best.pt（按敘事順序：差→好）
EXPERIMENTS = [
    ("realonly_fair", "production_v1_realonly_fair"),
    ("noaug",         "production_v1_noaug"),
    ("noultaug",      "production_v1_noultaug"),
    ("hybrid_v1",     "production_v1_hybrid"),
    ("hybrid_v2",     "production_v1_hybrid_v2"),
]

# Test 集交集 = hybrid_v2 的 40 張
TEST_DIR   = os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", "production_v1_hybrid_v2", "images", "test")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "predict_yolo2", "_compare_intersection_40")

CONF = 0.40

COLOR_STAIN    = (220,  50,  50)
COLOR_PUNCTURE = (0,   220, 220)
LABEL_BG       = (20,   20,  20)
CLASS_COLORS = {0: (COLOR_STAIN, "Stain"), 1: (COLOR_PUNCTURE, "Puncture")}


def annotate(img, model, conf):
    out = img.copy()
    res = model.predict(img, conf=conf, verbose=False)
    boxes = res[0].boxes
    if boxes is None or len(boxes) == 0:
        return out
    for i in range(len(boxes)):
        cls = int(boxes.cls[i].cpu().numpy())
        c   = float(boxes.conf[i].cpu().numpy())
        x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
        color, label = CLASS_COLORS.get(cls, ((128, 128, 128), f"cls{cls}"))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {c:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), LABEL_BG, -1)
        cv2.putText(out, text, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def header(img, title, hits):
    h, w = img.shape[:2]
    bar = np.zeros((28, w, 3), dtype=np.uint8)
    bar[:] = (40, 40, 40)
    text = f"{title}  [{hits}]"
    cv2.putText(bar, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load 5 models
    models = {}
    for name, exp in EXPERIMENTS:
        wp = os.path.join(PROJECT_ROOT, "07_Models", exp, "yolo2", "weights", "best.pt")
        if not os.path.isfile(wp):
            print(f"[ERROR] missing: {wp}")
            sys.exit(1)
        print(f"[INFO] loading {name}: {wp}")
        models[name] = YOLO(wp)

    test_imgs = sorted(Path(TEST_DIR).glob("*.jpg"))
    print(f"[INFO] {len(test_imgs)} intersection test imgs → {OUTPUT_DIR}")

    # Per-model TP/FP tracking
    # Test 40 = 14 defect (5 stain + 5 punct + 4 both) + 26 clean
    stats = {n: {"defect_tp": 0, "defect_total": 14, "clean_fp": 0, "clean_total": 26}
             for n, _ in EXPERIMENTS}

    for img_path in test_imgs:
        stem = img_path.stem  # e.g. Real_sample_clean_box_028
        is_clean = "clean_box" in stem
        is_defect = any(k in stem for k in ("stain", "puncture", "both")) and not is_clean

        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        panels = []
        for name, _ in EXPERIMENTS:
            res = models[name].predict(frame, conf=CONF, verbose=False)
            n = len(res[0].boxes) if res[0].boxes is not None else 0
            if n > 0:
                if is_clean:
                    stats[name]["clean_fp"] += 1
                elif is_defect:
                    stats[name]["defect_tp"] += 1
            ann = annotate(frame, models[name], CONF)
            tag = ("FP" if is_clean else "HIT") if n else "—"
            panels.append(header(ann, name, f"{n} {tag}"))

        stack = np.hstack(panels)
        out_path = os.path.join(OUTPUT_DIR, f"cmp_{img_path.stem}.jpg")
        cv2.imwrite(out_path, stack)

    # Summary
    print("\n[SUMMARY] @conf=0.40 on 40 intersection test (14 defect + 26 clean)")
    print(f"{'Experiment':<18s} | {'Defect Hit':>11s} | {'Clean FP':>10s} | Verdict")
    print("-" * 75)
    for name, _ in EXPERIMENTS:
        s = stats[name]
        dh = f"{s['defect_tp']}/{s['defect_total']} ({s['defect_tp']/s['defect_total']*100:.0f}%)"
        cf = f"{s['clean_fp']}/{s['clean_total']} ({s['clean_fp']/s['clean_total']*100:.0f}%)"
        verdict = "🏆" if (s['defect_tp']/s['defect_total'] > 0.85 and s['clean_fp']/s['clean_total'] < 0.05) else \
                  "⚠️ FP高" if s['clean_fp']/s['clean_total'] > 0.30 else \
                  "⚠️ 漏檢" if s['defect_tp']/s['defect_total'] < 0.50 else "可用"
        print(f"{name:<18s} | {dh:>11s} | {cf:>10s} | {verdict}")
    print(f"\n[DONE] {len(test_imgs)} comparison panels → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
