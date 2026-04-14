import cv2
import numpy as np
import os
import glob
import json

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

RAW_IMG_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "images")
RAW_MASK_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "masks")
JSON_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "configs")

YOLO2_IMG_DIR = os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", "images", "train")
YOLO2_LBL_DIR = os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", "labels", "train")
QA_DIR        = os.path.join(PROJECT_ROOT, "06_Raw_Output", "qa_visualization", "yolo2")

os.makedirs(YOLO2_IMG_DIR, exist_ok=True)
os.makedirs(YOLO2_LBL_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)

# QA 標框顏色：Stain=藍, Puncture=黃
QA_COLORS = {0: (255, 100, 0), 1: (0, 220, 255)}
QA_NAMES  = {0: "Stain (cls0)", 1: "Puncture (cls1)"}

# 類別對應: YOLO2 中，Stain 為 0，Puncture 為 1
DEFECT_CLASS_MAP = {"Stain_Decal": 0, "Puncture_Decal": 1}

# 🌟 資料平衡器 (Undersampling) 🌟
# 防止 Clean 被過度採樣，嚴格限制各類數量
CLASS_LIMIT = 50   # TEST=50 / PRODUCTION=1000
class_counts = {"clean": 0, "stain_only": 0, "puncture_only": 0, "both": 0}

# 🌟 邊界保護 (Padding) 🌟
# 往外擴張 5% 像素，確保瑕疵不被切斷
PADDING_RATIO = 0.05 

print("✂️ 開始處理 YOLO2 ROI 裁切與資料平衡...")

for json_path in glob.glob(os.path.join(JSON_DIR, "*.json")):
    with open(json_path, 'r') as f:
        config = json.load(f)
    
    category = config["category"]
    # 如果這個類別已經收滿 600 張了，就直接跳過
    if class_counts[category] >= CLASS_LIMIT:
        continue

    base_name = config['frame_id']   # str: "train_0000"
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
    
    if not contours: continue
    
    bx, by, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
    
    # 計算 Padding 並確保不超出原圖範圍
    pad_x, pad_y = int(bw * PADDING_RATIO), int(bh * PADDING_RATIO)
    roi_x1 = max(0, bx - pad_x)
    roi_y1 = max(0, by - pad_y)
    roi_x2 = min(img_w, bx + bw + pad_x)
    roi_y2 = min(img_h, by + bh + pad_y)
    
    roi_width = roi_x2 - roi_x1
    roi_height = roi_y2 - roi_y1
    
    # 切下 ROI 圖片
    roi_img = img[roi_y1:roi_y2, roi_x1:roi_x2]
    
    # --- 步驟 2: 重算瑕疵的新 YOLO 座標 ---
    yolo2_labels = []
    
    # 尋找所有屬於這張圖的瑕疵 Mask
    defect_masks = glob.glob(os.path.join(RAW_MASK_DIR, f"{base_name}_mask_*_*.png"))
    for d_mask_path in defect_masks:
        if "The_Box" in d_mask_path: continue # 略過紙箱 Mask
        
        # 判斷類別
        d_class_id = -1
        if "Stain" in d_mask_path: d_class_id = 0
        elif "Puncture" in d_mask_path: d_class_id = 1
        
        if d_class_id == -1: continue

        d_mask = cv2.imread(d_mask_path, cv2.IMREAD_GRAYSCALE)

        # Stain mask 由 alpha-preserved emission 產生，強度較弱，給較低 threshold
        # Puncture mask 較銳利，門檻可高一點
        bin_thresh = 8 if d_class_id == 0 else 25
        _, d_binary = cv2.threshold(d_mask, bin_thresh, 255, cv2.THRESH_BINARY)

        # Morphological closing：填補跨面邊緣的小縫隙，把分散像素連起來
        kernel = np.ones((5, 5), np.uint8)
        d_binary = cv2.morphologyEx(d_binary, cv2.MORPH_CLOSE, kernel)

        # findNonZero 取全部非零像素，boundingRect 一次框住跨面所有部分
        # (原本 max(contours) 只取最大輪廓，跨面的第二塊會被丟棄)
        coords = cv2.findNonZero(d_binary)
        if coords is None:
            continue

        dx, dy, dw, dh = cv2.boundingRect(coords)

        # 品質過濾：排除噪點/過小的假陽性
        if dw * dh < 60 or dw < 6 or dh < 6:
            continue

        # 座標轉換到 ROI 座標系，並 clip 至 ROI 邊界內
        dx1 = max(dx,      roi_x1) - roi_x1
        dy1 = max(dy,      roi_y1) - roi_y1
        dx2 = min(dx + dw, roi_x2) - roi_x1
        dy2 = min(dy + dh, roi_y2) - roi_y1

        if dx2 <= dx1 or dy2 <= dy1:
            continue

        # 轉換為 YOLO 的 0~1 正規化比例
        yolo_cx = (dx1 + dx2) / 2.0 / roi_width
        yolo_cy = (dy1 + dy2) / 2.0 / roi_height
        yolo_w  = (dx2 - dx1) / roi_width
        yolo_h  = (dy2 - dy1) / roi_height

        yolo2_labels.append(f"{d_class_id} {yolo_cx:.6f} {yolo_cy:.6f} {yolo_w:.6f} {yolo_h:.6f}")

    # --- 步驟 3: 防禦機制檢查與儲存 ---
    # 如果這個 JSON 說它有瑕疵，但重算後發現沒有(可能被紙箱遮擋擋掉了)，則當作 Clean
    if category != "clean" and len(yolo2_labels) == 0:
        actual_category = "clean"
    else:
        actual_category = category

    # 檢查修正後的類別是否已滿
    if class_counts[actual_category] < CLASS_LIMIT:
        cv2.imwrite(os.path.join(YOLO2_IMG_DIR, f"{base_name}.png"), roi_img)
        if yolo2_labels:
            with open(os.path.join(YOLO2_LBL_DIR, f"{base_name}.txt"), "w") as f:
                f.write("\n".join(yolo2_labels))

        # QA 視覺化：只對有瑕疵的圖存 (Clean 圖無框可確認，略過)
        if not yolo2_labels:
            class_counts[actual_category] += 1
            continue
        qa_img = roi_img.copy()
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

print(f"✅ YOLO2 數據生成完成！最終各類數量：{class_counts}")
print(f"   QA 視覺化圖存於: {QA_DIR}")