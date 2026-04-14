import os
import json
import random
import math

# ==========================================
# 1. 系統常量與分配比例
# ==========================================
TOTAL_IMAGES = 1000
# 配比設定: [Clean, Only_Stain, Only_Puncture, Both]
DISTRIBUTION = {
    "clean": 500,
    "stain_only": 200,
    "puncture_only": 200,
    "both": 100
}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "05_Output_Material", "configs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

GROUND_DIR = os.path.join(PROJECT_ROOT, "01_Assets", "Ground")
GROUND_TYPES = [d for d in os.listdir(GROUND_DIR) if os.path.isdir(os.path.join(GROUND_DIR, d))] if os.path.exists(GROUND_DIR) else ["Ground_001"]

FACES = ['TOP', 'BOTTOM', 'FRONT', 'BACK', 'LEFT', 'RIGHT']

# ==========================================
# 2. 劇本生成大腦
# ==========================================
def generate_config(frame_id, category):
    config = {
        "frame_id": frame_id,
        "category": category,
        "box": {
            "location_xy": [random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5)], # XY平面隨機位移
            "rotation_z": random.uniform(0, 2 * math.pi) # 僅保留 Z 軸旋轉
        },
        "camera": {
            "radius": random.uniform(1.2, 2.5),
            "azimuth": random.uniform(0, 360),
            "elevation": random.uniform(30, 70),
            "target_jitter": [random.uniform(-0.02, 0.02) for _ in range(3)]
        },
        "environment": {
            "hdri_rotation_z": random.uniform(0, 360),
            "ground": {
                "pbr_folder": random.choice(GROUND_TYPES),
                "uv_scale": random.uniform(10.0, 15.0),
                "uv_rotation_z": random.uniform(0, 360)
            }
        },
        "objects": []
    }

    # 瑕疵生成邏輯
    defect_pool = []
    if category == "stain_only" or category == "both":
        # 隨機 1-3 個 Stain (Rule A)
        for i in range(random.randint(1, 3)):
            defect_pool.append({
                "type": "defect", "name": "Stain_Decal", "rule": "A",
                "empty_rotation": [random.uniform(0, 2*math.pi) for _ in range(3)],
                "scale": random.uniform(0.5, 0.8), "z_index": i + 1
            })
    
    if category == "puncture_only" or category == "both":
        # 隨機 1-2 個 Puncture (Rule B)
        for i in range(random.randint(1, 2)):
            defect_pool.append({
                "type": "defect", "name": "Puncture_Decal", "rule": "B",
                "face": random.choice(FACES),
                "u": random.uniform(-0.7, 0.7), "v": random.uniform(-0.7, 0.7),
                "rotation": random.uniform(0, 360), "scale": random.uniform(0.2, 0.4), "z_index": i + 5
            })

    config["objects"] = defect_pool
    return config

if __name__ == "__main__":
    print(f"🎬 開始生成 1500 張劇本，嚴格配比中...")
    count = 0
    for cat, num in DISTRIBUTION.items():
        for _ in range(num):
            fid = f"train_{count:04d}"
            cfg = generate_config(fid, cat)
            with open(os.path.join(OUTPUT_DIR, f"{fid}.json"), "w") as f:
                json.dump(cfg, f, indent=4)
            count += 1
    print(f"🎉 生成完畢！總計 {count} 份劇本已存至 configs 資料夾。")