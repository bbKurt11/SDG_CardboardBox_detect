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

os.makedirs(YOLO2_IMG_DIR, exist_ok=True)
os.makedirs(YOLO2_LBL_DIR, exist_ok=True)

# 類別對應: YOLO2 中，Stain 為 0，Puncture 為 1
DEFECT_CLASS_MAP = {"Stain_Decal": 0, "Puncture_Decal": 1}

# 🌟 資料平衡器 (Undersampling) 🌟
# 防止 Clean 被過度採樣，嚴格限制各類數量
CLASS_LIMIT = 5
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

    base_name = f"{config['frame_id']:05d}"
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
        _, d_binary = cv2.threshold(d_mask, 10, 255, cv2.THRESH_BINARY)
        d_contours, _ = cv2.findContours(d_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not d_contours: continue
        
        # 這是在「原圖」上的瑕疵座標
        dx, dy, dw, dh = cv2.boundingRect(max(d_contours, key=cv2.contourArea))
        
        # 🌟 座標重算魔法 (轉換到 ROI 內的座標系) 🌟
        # 計算瑕疵中心點在 ROI 內的相對位置
        rel_cx = (dx + dw/2) - roi_x1
        rel_cy = (dy + dh/2) - roi_y1
        
        # 如果瑕疵不在 ROI 內 (防呆機制)
        if rel_cx < 0 or rel_cx > roi_width or rel_cy < 0 or rel_cy > roi_height:
            continue
            
        # 轉換為 YOLO 的 0~1 正規化比例
        yolo_cx = rel_cx / roi_width
        yolo_cy = rel_cy / roi_height
        yolo_w = dw / roi_width
        yolo_h = dh / roi_height
        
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
        
        class_counts[actual_category] += 1

print(f"✅ YOLO2 數據生成完成！最終各類數量：{class_counts}")