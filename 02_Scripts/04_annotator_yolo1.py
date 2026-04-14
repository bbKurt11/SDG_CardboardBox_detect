import cv2
import os
import glob
import shutil

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

RAW_IMG_DIR  = os.path.join(PROJECT_ROOT, "06_Raw_Output", "images")
RAW_MASK_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "masks")
YOLO1_IMG_DIR = os.path.join(PROJECT_ROOT, "04_Dataset_YOLO1", "images", "train")
YOLO1_LBL_DIR = os.path.join(PROJECT_ROOT, "04_Dataset_YOLO1", "labels", "train")
QA_DIR        = os.path.join(PROJECT_ROOT, "06_Raw_Output", "qa_visualization", "yolo1")

os.makedirs(YOLO1_IMG_DIR, exist_ok=True)
os.makedirs(YOLO1_LBL_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)

print("📦 開始處理 YOLO1 數據 (全圖找紙箱)...")

for img_path in glob.glob(os.path.join(RAW_IMG_DIR, "*.png")):
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    box_mask_path = os.path.join(RAW_MASK_DIR, f"{base_name}_mask_0_The_Box.png")
    
    if not os.path.exists(box_mask_path):
        continue

    # 讀取 Box Mask 並二值化
    mask = cv2.imread(box_mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"⚠️ 無法讀取 Mask，跳過: {box_mask_path}")
        continue
    _, binary = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        continue

    # 取得最大輪廓 (紙箱)
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    img_h, img_w = mask.shape

    # 轉換為 YOLO 格式 (class_id = 0)
    cx, cy = (x + w/2) / img_w, (y + h/2) / img_h
    yolo_w, yolo_h = w / img_w, h / img_h
    yolo_label = f"0 {cx:.6f} {cy:.6f} {yolo_w:.6f} {yolo_h:.6f}\n"

    # 複製圖片與寫入標籤
    shutil.copy(img_path, os.path.join(YOLO1_IMG_DIR, f"{base_name}.png"))
    with open(os.path.join(YOLO1_LBL_DIR, f"{base_name}.txt"), "w") as f:
        f.write(yolo_label)

    # QA 視覺化：在原圖上畫出紙箱 BBox，供人眼確認標框正確性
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
print(f"   QA 視覺化圖存於: {QA_DIR}")