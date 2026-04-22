"""
_predict_compare_yolo2.py — 四組 YOLO2 實驗 test 集對比

產出：
  06_Raw_Output/predict_yolo2/<EXP>/          各組 predict 圖
  06_Raw_Output/predict_yolo2/_compare/       四組並排對比圖（baseline | noaug | noultaug | hybrid）
"""
import os, sys, cv2
import numpy as np
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# 三組實驗配置
EXPERIMENTS = [
    {
        "name"    : "production_v1_5000",
        "label"   : "Baseline (cropper + ultra)",
        "weights" : os.path.join(PROJECT_ROOT, "07_Models", "production_v1_5000", "yolo2", "weights", "best.pt"),
        "test_dir": os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", "production_v1_5000", "images", "test"),
    },
    {
        "name"    : "production_v1_noaug",
        "label"   : "NoAug (ultra only)",
        "weights" : os.path.join(PROJECT_ROOT, "07_Models", "production_v1_noaug", "yolo2", "weights", "best.pt"),
        "test_dir": os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", "production_v1_noaug", "images", "test"),
    },
    {
        "name"    : "production_v1_noultaug",
        "label"   : "NoUltraAug (cropper only)",
        "weights" : os.path.join(PROJECT_ROOT, "07_Models", "production_v1_noultaug", "yolo2", "weights", "best.pt"),
        "test_dir": os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", "production_v1_5000", "images", "test"),
    },
    {
        "name"    : "production_v1_hybrid",
        "label"   : "Hybrid (noaug + 12 real)",
        "weights" : os.path.join(PROJECT_ROOT, "07_Models", "production_v1_hybrid", "yolo2", "weights", "best.pt"),
        "test_dir": os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", "production_v1_hybrid", "images", "test"),
    },
]

CONF_THRESHOLD = 0.30
COLOR_STAIN    = (220,  50,  50)
COLOR_PUNCTURE = (0,   220, 220)
COLOR_LABEL_BG = (20,   20,  20)
CLASS_COLORS = {0: (COLOR_STAIN, "Stain"), 1: (COLOR_PUNCTURE, "Puncture")}

OUT_ROOT    = os.path.join(PROJECT_ROOT, "06_Raw_Output", "predict_yolo2")
COMPARE_DIR = os.path.join(OUT_ROOT, "_compare")
os.makedirs(COMPARE_DIR, exist_ok=True)


def draw_label(img, text, x, y, color, font_scale=0.55, thickness=1):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(img, (x, y - th - baseline - 4), (x + tw + 4, y + baseline), COLOR_LABEL_BG, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)


def annotate(frame, model, conf):
    out = frame.copy()
    results = model.predict(frame, conf=conf, verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return out, 0
    for i in range(len(boxes)):
        cls = int(boxes.cls[i].cpu().numpy())
        c   = float(boxes.conf[i].cpu().numpy())
        x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
        color, label = CLASS_COLORS.get(cls, ((128,128,128), f"cls{cls}"))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        draw_label(out, f"{label} {c:.2f}", x1, y1, color)
    return out, len(boxes)


def add_title_bar(img, title, height=36):
    """頂部黑色標題列"""
    h, w = img.shape[:2]
    bar = np.zeros((height, w, 3), dtype=np.uint8)
    cv2.putText(bar, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    from ultralytics import YOLO

    # ---------- 檢查 weights + test_dir ----------
    for exp in EXPERIMENTS:
        if not os.path.isfile(exp["weights"]):
            print(f"[ERROR] Missing weights: {exp['weights']}"); sys.exit(1)
        if not os.path.isdir(exp["test_dir"]):
            print(f"[ERROR] Missing test dir: {exp['test_dir']}"); sys.exit(1)

    # ---------- 以第一組 test_dir 取得影像清單（三組 real 照片相同）----------
    test_files = sorted([p for p in Path(EXPERIMENTS[0]["test_dir"]).iterdir()
                         if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    print(f"[INFO] {len(test_files)} test images to process\n")

    # ---------- 逐組載入模型 + 推論 ----------
    per_exp_results = {}   # exp_name → {stem: annotated_img}
    per_exp_hits    = {}

    for exp in EXPERIMENTS:
        print(f"=== {exp['name']} ===")
        print(f"  weights : {exp['weights']}")
        model = YOLO(exp["weights"])
        out_dir = os.path.join(OUT_ROOT, exp["name"])
        os.makedirs(out_dir, exist_ok=True)

        preds, hits = {}, 0
        for img_path in test_files:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            annotated, n = annotate(frame, model, CONF_THRESHOLD)
            if n > 0:
                hits += 1
            preds[img_path.stem] = annotated
            cv2.imwrite(os.path.join(out_dir, f"pred_{img_path.stem}.jpg"), annotated)
        per_exp_results[exp["name"]] = preds
        per_exp_hits[exp["name"]]    = hits
        print(f"  hits    : {hits}/{len(test_files)}  → {out_dir}\n")

    # ---------- 並排對比圖 ----------
    print("[INFO] Building side-by-side comparison images...")
    for img_path in test_files:
        stem = img_path.stem
        panels = []
        for exp in EXPERIMENTS:
            img = per_exp_results[exp["name"]].get(stem)
            if img is None:
                continue
            panels.append(add_title_bar(img, exp["label"]))

        if not panels:
            continue

        # resize 所有 panels 到相同高度（取最小高度）
        h_min = min(p.shape[0] for p in panels)
        panels = [cv2.resize(p, (int(p.shape[1] * h_min / p.shape[0]), h_min))
                  if p.shape[0] != h_min else p for p in panels]

        compare_img = np.hstack(panels)
        cv2.imwrite(os.path.join(COMPARE_DIR, f"cmp_{stem}.jpg"), compare_img)

    # ---------- 總結 ----------
    print("\n" + "="*60)
    print(f"{'Experiment':<32} {'Hits':>10}")
    print("="*60)
    for exp in EXPERIMENTS:
        print(f"{exp['name']:<32} {per_exp_hits[exp['name']]:>6}/{len(test_files)}")
    print("="*60)
    print(f"\nCompare images → {COMPARE_DIR}")


if __name__ == "__main__":
    main()
