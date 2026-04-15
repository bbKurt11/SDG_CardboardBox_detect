import cv2
import numpy as np
import os
import glob

# ==========================================
# 1. 動態路徑解析與類別設定
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
IMG_DIR = os.path.join(PROJECT_ROOT, "04_Output_Dataset", "images", "train")
MASK_DIR = os.path.join(PROJECT_ROOT, "05_Output_Material", "defect_mask", "train")
LBL_BLENDER_DIR = os.path.join(PROJECT_ROOT, "05_Output_Material", "labels_BlenderWorld", "train")
LBL_YOLO_DIR = os.path.join(PROJECT_ROOT, "04_Output_Dataset", "labels", "train")
QA_DIR = os.path.join(PROJECT_ROOT, "05_Output_Material", "qa_visualization")

os.makedirs(LBL_YOLO_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)

# 💡 類別視覺化設定 (已重新排列 ID，確保 YOLO 訓練時 ID 連續)
CLASSES_META = {
    0: {"name": "The Box", "color": (0, 255, 0)},
    1: {"name": "Stain", "color": (255, 0, 0)},
    2: {"name": "Puncture", "color": (255, 255, 0)}
}

# 💡 檔名反向映射表
MASK_NAME_TO_CLASS_ID = {
    "Stain_Decal": 1,
    "Puncture_Decal": 2
}

# ==========================================
# 2. 嚴格的 Sim2Real 質檢標準
# ==========================================
MIN_AREA = 80             
MIN_EDGE_LENGTH = 8       
MAX_ASPECT_RATIO = 6.0    
MIN_ENERGY = 30.0         

# ==========================================
# 3. 核心標註引擎
# ==========================================
def process_auto_annotation():
    print("🧠 啟動 OpenCV 自動標註大腦 (專項檢測版)...")
    
    image_paths = sorted(glob.glob(os.path.join(IMG_DIR, "*.png")) + glob.glob(os.path.join(IMG_DIR, "*.jpg")))
    
    total_images = len(image_paths)
    processed_defects = 0
    discarded_defects = 0

    for img_path in image_paths:
        filename = os.path.basename(img_path)
        base_name = os.path.splitext(filename)[0]
        
        img = cv2.imread(img_path)
        if img is None: continue
        h, w, _ = img.shape
        
        final_yolo_labels = []
        
        # --- 步驟一：處理母體紙箱 (Class 0) ---
        txt_blender_path = os.path.join(LBL_BLENDER_DIR, f"{base_name}.txt")
        if os.path.exists(txt_blender_path):
            with open(txt_blender_path, 'r') as f:
                box_label = f.read().strip()
                if box_label:
                    final_yolo_labels.append(box_label)
                    parts = box_label.split()
                    cx, cy, bw, bh = map(float, parts[1:])
                    x_min, y_min = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
                    x_max, y_max = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
                    cv2.rectangle(img, (x_min, y_min), (x_max, y_max), CLASSES_META[0]["color"], 2)
                    cv2.putText(img, CLASSES_META[0]["name"], (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, CLASSES_META[0]["color"], 2)

        # --- 步驟二：處理實例級遮罩 (Instance-Level Masks) ---
        mask_pattern = os.path.join(MASK_DIR, f"{base_name}_mask_*.png")
        instance_masks = glob.glob(mask_pattern)
        
        for mask_path in instance_masks:
            mask_filename = os.path.basename(mask_path)
            parts = mask_filename.replace(".png", "").split("_mask_")
            if len(parts) < 2: continue
            
            defect_identifier = parts[1].split("_", 1)[1] 
            class_id = MASK_NAME_TO_CLASS_ID.get(defect_identifier)
            if class_id is None: continue

            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            processed_defects += 1
            
            # 針對 Stain (現在為 Class 1) 給予較低的二值化門檻
            bin_thresh = 10 if class_id == 1 else 30
            _, pure_thresh = cv2.threshold(mask, bin_thresh, 255, cv2.THRESH_BINARY)
            
            closing_size = 5 
            kernel = np.ones((closing_size, closing_size), np.uint8)
            
            mask_closed = cv2.morphologyEx(pure_thresh, cv2.MORPH_CLOSE, kernel)
            
            coords = cv2.findNonZero(mask_closed)
            
            if coords is not None:
                cx_box, cy_box, cw, ch = cv2.boundingRect(coords)
                box_area = cw * ch
                
                if box_area < 60: 
                    discarded_defects += 1
                    continue
                
                if cw < MIN_EDGE_LENGTH or ch < MIN_EDGE_LENGTH:
                    discarded_defects += 1
                    continue
                    
                aspect_ratio = max(cw / float(ch), ch / float(cw))
                if aspect_ratio > MAX_ASPECT_RATIO:
                    discarded_defects += 1
                    continue
                    
                mask_roi = mask[cy_box:cy_box+ch, cx_box:cx_box+cw]
                
                _, original_thresh_roi = cv2.threshold(mask_roi, 15, 255, cv2.THRESH_BINARY)
                
                mean_intensity = cv2.mean(mask_roi, mask=original_thresh_roi)[0]
                
                energy_threshold = 15.0 if class_id == 1 else MIN_ENERGY
                if mean_intensity < energy_threshold:
                    discarded_defects += 1
                    continue
                    
                # ---------------------------------------------------------
                # ✅ 通過所有安檢，寫入 YOLO 格式
                # ---------------------------------------------------------
                yolo_cx, yolo_cy = (cx_box + cw / 2.0) / w, (cy_box + ch / 2.0) / h
                yolo_w, yolo_h = cw / float(w), ch / float(h)
                
                final_yolo_labels.append(f"{class_id} {yolo_cx:.6f} {yolo_cy:.6f} {yolo_w:.6f} {yolo_h:.6f}")
                
                color = CLASSES_META[class_id]["color"]
                name = CLASSES_META[class_id]["name"]
                cv2.rectangle(img, (cx_box, cy_box), (cx_box + cw, cy_box + ch), color, 2)
                label_text = f"{name} (E:{int(mean_intensity)})"
                cv2.putText(img, label_text, (cx_box, cy_box - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            else:
                discarded_defects += 1

        # --- 步驟三：輸出最終成果 ---
        if final_yolo_labels:
            with open(os.path.join(LBL_YOLO_DIR, f"{base_name}.txt"), "w") as f:
                f.write("\n".join(final_yolo_labels))
            
            cv2.imwrite(os.path.join(QA_DIR, f"qa_{filename}"), img)

    print(f"\n🎉 質檢與標註完畢！共處理了 {total_images} 張圖片。")
    print(f"📦 總計檢測出 {processed_defects} 個物理瑕疵。")
    
    rejection_rate = (discarded_defects / processed_defects * 100) if processed_defects > 0 else 0
    print(f"🛡️ 智慧資料清洗：無情淘汰了 {discarded_defects} 個不符人類視覺標準的劣質特徵！(淘汰率: {rejection_rate:.1f}%)")

if __name__ == "__main__":
    process_auto_annotation()