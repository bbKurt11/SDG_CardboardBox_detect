import cv2
import os
import glob
import shutil
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# ── 每次新實驗只改這一行（需與 08_train.py 的 YOLO1_DATA_EXP 一致）──
EXPERIMENT_NAME = "production_v1_5000"
# ──────────────────────────────────────────────────────────────────────

RAW_IMG_DIR  = os.path.join(PROJECT_ROOT, "06_Raw_Output", "images")
RAW_MASK_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "masks")

# 原始乾淨圖備份（未增強，flat 路徑，僅供目視回溯）
READY_DIR     = os.path.join(PROJECT_ROOT, "06_Raw_Output", "images_ready", "yolo1")
# YOLO1 訓練資料夾（版本化路徑，與 08_train.py 一致）
DATASET_DIR   = os.path.join(PROJECT_ROOT, "04_Dataset_YOLO1", EXPERIMENT_NAME)
YOLO1_IMG_DIR = os.path.join(DATASET_DIR, "images", "train")
YOLO1_LBL_DIR = os.path.join(DATASET_DIR, "labels", "train")
QA_DIR        = os.path.join(PROJECT_ROOT, "06_Raw_Output", "qa_visualization", "yolo1")

for d in [READY_DIR, YOLO1_IMG_DIR, YOLO1_LBL_DIR, QA_DIR]:
    os.makedirs(d, exist_ok=True)

# 若 data.yaml 不存在，自動建立（val/test 由其他腳本填入）
DATA_YAML = os.path.join(DATASET_DIR, "data.yaml")
if not os.path.exists(DATA_YAML):
    dataset_path = DATASET_DIR.replace(os.sep, '/')
    with open(DATA_YAML, "w", encoding="utf-8") as f:
        f.write(f"# YOLO1 Dataset — {EXPERIMENT_NAME}\n")
        f.write(f"path: {dataset_path}\n")
        f.write("train: images/train\n")
        f.write("val:   images/val\n")
        f.write("test:  images/test\n")
        f.write("nc: 1\n")
        f.write("names:\n  - The_Box\n")
    print(f"📝 data.yaml 已建立: {DATA_YAML}")

print("📦 開始處理 YOLO1 數據 (全圖找紙箱)...")

for img_path in glob.glob(os.path.join(RAW_IMG_DIR, "*.png")):
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    box_mask_path = os.path.join(RAW_MASK_DIR, f"{base_name}_mask_0_The_Box.png")

    if not os.path.exists(box_mask_path):
        continue

    mask = cv2.imread(box_mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"⚠️ 無法讀取 Mask，跳過: {box_mask_path}")
        continue
    _, binary = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        continue

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    img_h, img_w = mask.shape

    cx, cy = (x + w/2) / img_w, (y + h/2) / img_h
    yolo_w, yolo_h = w / img_w, h / img_h
    yolo_label = f"0 {cx:.6f} {cy:.6f} {yolo_w:.6f} {yolo_h:.6f}\n"

    # 備份原始乾淨圖到 images_ready/yolo1/
    shutil.copy(img_path, os.path.join(READY_DIR, f"{base_name}.png"))

    # YOLO1 無增強，直接複製原圖進 train 資料夾
    shutil.copy(img_path, os.path.join(YOLO1_IMG_DIR, f"{base_name}.png"))
    with open(os.path.join(YOLO1_LBL_DIR, f"{base_name}.txt"), "w") as f:
        f.write(yolo_label)

    # QA 視覺化
    qa_img = cv2.imread(img_path)
    if qa_img is not None:
        qa_h, qa_w = qa_img.shape[:2]
        x1 = int((cx - yolo_w / 2) * qa_w)
        y1 = int((cy - yolo_h / 2) * qa_h)
        x2 = int((cx + yolo_w / 2) * qa_w)
        y2 = int((cy + yolo_h / 2) * qa_h)
        cv2.rectangle(qa_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(qa_img, "The Box (class 0)", (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(QA_DIR, f"qa_{base_name}.png"), qa_img)

print("✅ YOLO1 數據處理完成！")
print(f"   備份（原始）: {READY_DIR}")
print(f"   訓練資料夾  : {YOLO1_IMG_DIR}")
print(f"   QA 視覺化   : {QA_DIR}")
