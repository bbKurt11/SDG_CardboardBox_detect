import cv2
import numpy as np
import os
import glob
import json
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# ── 每次新實驗只改這兩行（EXPERIMENT_NAME 需與 08_train.py 的 YOLO2_DATA_EXP 一致）──
EXPERIMENT_NAME    = "production_v1_5000"
APPLY_AUGMENTATION = True   # False = 對照版（不套用 Sim-to-Real 增強，用於 production_v1_noaug）
# ──────────────────────────────────────────────────────────────────────────────────────

RAW_IMG_DIR  = os.path.join(PROJECT_ROOT, "06_Raw_Output", "images")
RAW_MASK_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "masks")
JSON_DIR     = os.path.join(PROJECT_ROOT, "06_Raw_Output", "configs")

# 原始乾淨 ROI 備份（未增強，flat 路徑，僅供目視回溯）
READY_DIR     = os.path.join(PROJECT_ROOT, "06_Raw_Output", "images_ready", "yolo2")
# YOLO2 訓練資料夾（版本化路徑，與 08_train.py 一致）
DATASET_DIR   = os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", EXPERIMENT_NAME)
YOLO2_IMG_DIR = os.path.join(DATASET_DIR, "images", "train")
YOLO2_LBL_DIR = os.path.join(DATASET_DIR, "labels", "train")
QA_DIR        = os.path.join(PROJECT_ROOT, "06_Raw_Output", "qa_visualization", "yolo2")

for d in [READY_DIR, YOLO2_IMG_DIR, YOLO2_LBL_DIR, QA_DIR]:
    os.makedirs(d, exist_ok=True)

# 若 data.yaml 不存在，自動建立（val/test 由其他腳本填入）
DATA_YAML = os.path.join(DATASET_DIR, "data.yaml")
if not os.path.exists(DATA_YAML):
    dataset_path = DATASET_DIR.replace(os.sep, '/')
    with open(DATA_YAML, "w", encoding="utf-8") as f:
        f.write(f"# YOLO2 Dataset — {EXPERIMENT_NAME}\n")
        f.write(f"path: {dataset_path}\n")
        f.write("train: images/train\n")
        f.write("val:   images/val\n")
        f.write("test:  images/test\n")
        f.write("nc: 2\n")
        f.write("names:\n  - Stain\n  - Puncture\n")
    print(f"📝 data.yaml 已建立: {DATA_YAML}")

# QA 標框顏色：Stain=藍, Puncture=黃
QA_COLORS = {0: (255, 100, 0), 1: (0, 220, 255)}
QA_NAMES  = {0: "Stain (cls0)", 1: "Puncture (cls1)"}

CLASS_LIMIT = 1000 # VISUAL_QA=20 / TEST=50 / PRODUCTION=1000
class_counts    = {"clean": 0, "stain_only": 0, "puncture_only": 0, "both": 0}
configs_seen    = {"clean": 0, "stain_only": 0, "puncture_only": 0, "both": 0}
reclassified    = {"clean": 0, "stain_only": 0, "puncture_only": 0, "both": 0}

PADDING_RATIO = 0.05


# ==========================================
# YOLO2 Sim-to-Real 增強
# 模擬：YOLO1 crop 出的 BBox 放大至 640x640 的畫質降級
# ==========================================

def augment_yolo2(img):
    """
    Sim-to-Real 增強，對齊 Acer Nitro AN515 720p CMOS webcam：
      - 固定色溫偏冷藍（無自動白平衡） → 略升 Blue、略降 Red
      - 輕微對比壓縮（webcam 動態範圍比 Blender 窄） → 略降整體對比
      - ksize=3 柔焦（720p crop 放大後的解析度降級）
      - JPEG 輕壓縮（H.264 串流壓縮色塊）
      - 輕量噪點（CMOS 基礎感光元件）
    """
    b, g, r = cv2.split(img.astype(np.int32))
    # 冷色偏移：+10 Blue、-6 Red
    r = np.clip(r - 6,  0, 255)
    b = np.clip(b + 10, 0, 255)
    img = cv2.merge([b.astype(np.uint8), g.astype(np.uint8), r.astype(np.uint8)])
    # 對比壓縮：0.9× + 13（壓縮高光/陰影，模擬動態範圍較窄的 webcam）
    img = np.clip(img.astype(np.float32) * 0.90 + 13, 0, 255).astype(np.uint8)
    # 柔焦
    img = cv2.GaussianBlur(img, (3, 3), 0)
    # JPEG 壓縮
    _, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    # 輕量噪點
    noise = np.random.normal(0, 4, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


# ==========================================
# 主流程
# ==========================================

print("✂️ 開始處理 YOLO2 ROI 裁切與資料平衡...")

for json_path in glob.glob(os.path.join(JSON_DIR, "*.json")):
    with open(json_path, 'r') as f:
        config = json.load(f)

    category = config["category"]
    configs_seen[category] = configs_seen.get(category, 0) + 1
    if class_counts[category] >= CLASS_LIMIT:
        continue

    base_name = config['frame_id']
    img_path = os.path.join(RAW_IMG_DIR, f"{base_name}.png")
    box_mask_path = os.path.join(RAW_MASK_DIR, f"{base_name}_mask_0_The_Box.png")

    if not os.path.exists(img_path) or not os.path.exists(box_mask_path):
        continue

    # --- 步驟 1: 找出紙箱並加上 Padding ---
    img = cv2.imread(img_path)
    img_h, img_w, _ = img.shape

    box_mask = cv2.imread(box_mask_path, cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(box_mask, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        continue

    bx, by, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))

    # --- Padding 擴框（備用，等 5000 張正式跑再依實拍效果決定是否啟用）---
    # pad_x, pad_y = int(bw * PADDING_RATIO), int(bh * PADDING_RATIO)
    # roi_x1 = max(0, bx - pad_x)
    # roi_y1 = max(0, by - pad_y)
    # roi_x2 = min(img_w, bx + bw + pad_x)
    # roi_y2 = min(img_h, by + bh + pad_y)

    # 目前 500 張測試：Box BBox 非常精準，不加 padding
    roi_x1, roi_y1 = bx, by
    roi_x2, roi_y2 = bx + bw, by + bh

    roi_width  = roi_x2 - roi_x1
    roi_height = roi_y2 - roi_y1

    roi_img = img[roi_y1:roi_y2, roi_x1:roi_x2]

    # --- 步驟 2: 重算瑕疵的新 YOLO 座標 ---
    yolo2_labels = []

    defect_masks = glob.glob(os.path.join(RAW_MASK_DIR, f"{base_name}_mask_*_*.png"))
    for d_mask_path in defect_masks:
        if "The_Box" in d_mask_path:
            continue

        d_class_id = -1
        if "Stain" in d_mask_path:    d_class_id = 0
        elif "Puncture" in d_mask_path: d_class_id = 1
        if d_class_id == -1:
            continue

        d_mask = cv2.imread(d_mask_path, cv2.IMREAD_GRAYSCALE)
        bin_thresh = 8 if d_class_id == 0 else 25
        _, d_binary = cv2.threshold(d_mask, bin_thresh, 255, cv2.THRESH_BINARY)

        # Stain 用 7×7 連接跨面碎片；Puncture 用 5×5 保持邊緣精準
        k_size = 7 if d_class_id == 0 else 5
        kernel = np.ones((k_size, k_size), np.uint8)
        d_binary = cv2.morphologyEx(d_binary, cv2.MORPH_CLOSE, kernel)

        coords = cv2.findNonZero(d_binary)
        if coords is None:
            continue

        dx, dy, dw, dh = cv2.boundingRect(coords)

        if dw * dh < 60 or dw < 6 or dh < 6:
            continue

        dx1 = max(dx,      roi_x1) - roi_x1
        dy1 = max(dy,      roi_y1) - roi_y1
        dx2 = min(dx + dw, roi_x2) - roi_x1
        dy2 = min(dy + dh, roi_y2) - roi_y1

        if dx2 <= dx1 or dy2 <= dy1:
            continue

        yolo_cx = (dx1 + dx2) / 2.0 / roi_width
        yolo_cy = (dy1 + dy2) / 2.0 / roi_height
        yolo_w  = (dx2 - dx1) / roi_width
        yolo_h  = (dy2 - dy1) / roi_height

        yolo2_labels.append(f"{d_class_id} {yolo_cx:.6f} {yolo_cy:.6f} {yolo_w:.6f} {yolo_h:.6f}")

    # --- 步驟 3: 防禦機制 + 儲存 ---
    if category != "clean" and len(yolo2_labels) == 0:
        actual_category = "clean"
        reclassified[category] = reclassified.get(category, 0) + 1
    else:
        actual_category = category

    if class_counts[actual_category] < CLASS_LIMIT:
        # 備份原始乾淨 ROI
        cv2.imwrite(os.path.join(READY_DIR, f"{base_name}.png"), roi_img)

        # 寫入 YOLO2 訓練資料夾（APPLY_AUGMENTATION=False 時直接用原始 ROI）
        out_img = augment_yolo2(roi_img) if APPLY_AUGMENTATION else roi_img
        cv2.imwrite(os.path.join(YOLO2_IMG_DIR, f"{base_name}.png"), out_img)

        if yolo2_labels:
            with open(os.path.join(YOLO2_LBL_DIR, f"{base_name}.txt"), "w") as f:
                f.write("\n".join(yolo2_labels))

        # QA：只對有瑕疵的圖存（用訓練圖標框，所見即所訓練）
        if not yolo2_labels:
            class_counts[actual_category] += 1
            continue

        qa_img = out_img.copy()
        qa_h, qa_w = qa_img.shape[:2]
        for lbl in yolo2_labels:
            parts = lbl.split()
            cls_id = int(parts[0])
            lcx, lcy, lw, lh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            bx1 = int((lcx - lw / 2) * qa_w)
            by1 = int((lcy - lh / 2) * qa_h)
            bx2 = int((lcx + lw / 2) * qa_w)
            by2 = int((lcy + lh / 2) * qa_h)
            color = QA_COLORS.get(cls_id, (200, 200, 200))
            cv2.rectangle(qa_img, (bx1, by1), (bx2, by2), color, 2)
            cv2.putText(qa_img, QA_NAMES.get(cls_id, f"cls{cls_id}"),
                        (bx1, max(by1 - 8, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        cv2.imwrite(os.path.join(QA_DIR, f"qa_{base_name}.png"), qa_img)

        class_counts[actual_category] += 1

print(f"\n{'─'*64}")
print(f"  {'類別':<14} {'目標':>4}  {'JSON配置':>6}  {'已保存':>5}  {'再分類':>5}  {'缺口':>4}")
print(f"{'─'*64}")
any_shortfall = False
for cat in class_counts:
    target = CLASS_LIMIT
    seen   = configs_seen.get(cat, 0)
    saved  = class_counts[cat]
    reclas = reclassified.get(cat, 0)
    gap    = target - saved
    flag   = "  ⚠️" if gap > 0 else ""
    if gap > 0:
        any_shortfall = True
    print(f"  {cat:<14} {target:>4}  {seen:>6}  {saved:>5}  {reclas:>5}  {gap:>4}{flag}")
print(f"{'─'*64}")
if any_shortfall:
    print("⚠️  部分類別未達目標！請提高 SAFETY_MARGIN（01_orchestrator.py）後重跑。")
else:
    print("✅ 所有類別均達到目標數量。")
print(f"\n   備份（原始 ROI）: {READY_DIR}")
print(f"   訓練資料夾（增強後）: {YOLO2_IMG_DIR}")
print(f"   QA 視覺化: {QA_DIR}")
