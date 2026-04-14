import bpy
import os
import json
import glob

# --- 1. 路徑設定改到 06_Raw_Output ---
project_root = r"D:\CardboardBox_detect" # 確保這裡寫死為絕對路徑最保險
CONFIG_DIR = os.path.join(project_root, "06_Raw_Output", "configs")
OUTPUT_IMG_DIR = os.path.join(project_root, "06_Raw_Output", "images")
OUTPUT_MASK_DIR = os.path.join(project_root, "06_Raw_Output", "masks")

for path in [OUTPUT_IMG_DIR, OUTPUT_MASK_DIR]:
    os.makedirs(path, exist_ok=True)

# --- 2. 迴圈開頭加入斷點續傳 ---
json_files = sorted(glob.glob(os.path.join(CONFIG_DIR, "*.json")))
import bpy
import os
import json
import glob

# ... 前面的路徑設定維持不變 ...

print("\n==================================")
print("🟢 [Blender 內部報告] 我成功啟動了，正在執行算圖腳本！")
print(f"🟢 [Blender 內部報告] 我正在去這個路徑找劇本: {CONFIG_DIR}")

json_files = sorted(glob.glob(os.path.join(CONFIG_DIR, "*.json")))

print(f"🟢 [Blender 內部報告] 報告老闆！我總共找到了 {len(json_files)} 個 JSON 檔案！")
print("==================================\n")

for json_file in json_files:
    # ... 下面的迴圈維持不變 ...
    
for json_file in json_files:
    with open(json_file, 'r') as f:
        target_config = json.load(f)
        
    frame_id = target_config["frame_id"]
    
    # 🌟 斷點續傳機制：如果這張圖已經算過了，直接跳過！🌟
    final_img_path = os.path.join(OUTPUT_IMG_DIR, f"{frame_id:05d}.png")
    if os.path.exists(final_img_path):
        print(f"⏩ {frame_id:05d}.png 已存在，跳過...")
        continue

    # ... (以下接續你原本完美的材質生成、相機設置、與算圖輸出邏輯) ...