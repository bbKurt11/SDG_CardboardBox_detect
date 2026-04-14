import os
import json
import random
import math

# ==========================================
# 1. 系統常量與分配比例
# ==========================================
TOTAL_IMAGES = 50  # 目標總數拉高到 5000

# 配比設定: 5:2:2:1 
DISTRIBUTION = {
    "clean": 25,
    "stain_only": 10,
    "puncture_only": 10,
    "both": 5
}

# 直接寫死專案根目錄，終結所有路徑 Bug
PROJECT_ROOT = r"D:\CardboardBox_detect"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "configs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

FACES = ['TOP', 'BOTTOM', 'FRONT', 'BACK', 'LEFT', 'RIGHT']

# ==========================================
# 2. 劇本生成邏輯 (維持你原本的優秀邏輯)
# ==========================================
def generate_config(frame_id, category):
    config = {
        "frame_id": frame_id,
        "category": category,
        "environment": {
            "hdri_rotation": random.uniform(0, 360),
            "light_energy": random.uniform(0.5, 2.5)
        },
        "camera": {
            "location": [random.uniform(-4, 4), random.uniform(-4, 4), random.uniform(1, 4)],
            "target_offset": {"x": random.uniform(-0.5, 0.5), "y": random.uniform(-0.5, 0.5), "z": random.uniform(-0.5, 0.5)}
        },
        "objects": []
    }

    defect_pool = []
    if category in ["stain_only", "both"]:
        for i in range(random.randint(1, 3)):
            defect_pool.append({
                "type": "defect", "name": "Stain_Decal", "rule": "A",
                "empty_rotation": [random.uniform(0, 2*math.pi) for _ in range(3)],
                "scale": random.uniform(0.5, 0.8), "z_index": i + 1
            })
    
    if category in ["puncture_only", "both"]:
        for i in range(random.randint(1, 2)):
            defect_pool.append({
                "type": "defect", "name": "Puncture_Decal", "rule": "B",
                "face": random.choice(FACES),
                "u": random.uniform(-0.7, 0.7), "v": random.uniform(-0.7, 0.7),
                "rotation": random.uniform(0, 360), "scale": random.uniform(0.2, 0.4), "z_index": i + 5
            })

    config["objects"] = defect_pool
    return config

# ==========================================
# 3. 執行生成
# ==========================================
if __name__ == "__main__":
    frame_id = 1
    for category, count in DISTRIBUTION.items():
        for _ in range(count):
            config_data = generate_config(frame_id, category)
            with open(os.path.join(OUTPUT_DIR, f"{frame_id:05d}.json"), 'w') as f:
                json.dump(config_data, f, indent=4)
            frame_id += 1
    print(f"✅ 成功生成 {TOTAL_IMAGES} 份場景劇本！")