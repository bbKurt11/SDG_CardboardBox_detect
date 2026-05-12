"""
01_orchestrator.py
Usage: python 01_orchestrator.py

Generates per-frame scene-script JSONs for the Blender rendering pipeline.
Each JSON fully describes one frame: camera angle, HDRI, ground material,
and defect decal positions/scales. Output: 06_Raw_Output/configs/

--- Scale switch ---
Adjust DISTRIBUTION (and SAFETY_MARGIN) to switch between test and production:
  TEST:       {clean:25, stain_only:10, puncture_only:10, both:5}
  PRODUCTION: {clean:2000, stain_only:1000, puncture_only:1000, both:1000}
"""

import os
import json
import random
import math
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# ==========================================
# 1. 常數設定
# ==========================================
DISTRIBUTION = {               # VISUAL_QA / TEST  / PRODUCTION
    "clean":        2000,      #        50 /  250  / 2000
    "stain_only":   1000,      #        20 /  100  / 1000
    "puncture_only":1000,      #        20 /  100  / 1000
    "both":         1000,      #        10 /   50  / 1000
}

# defect 類別的算圖安全緩衝倍率，補償 mask 面積過濾造成的損失
# clean 不需緩衝（Box Mask 幾乎不失敗）；defect 類別依歷史損耗率設定
SAFETY_MARGIN = 1.30   # 1.30 = 預留 30% 緩衝（視實際損耗可調整）

# 補跑時設定此偏移，避免與已有 configs 的 frame_id 衝突
# 正常新實驗時保持 0；補跑時設定為現有最大 frame index + 1（例如 5900）
FRAME_START_OFFSET = 0

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "06_Raw_Output", "configs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

GROUND_DIR   = os.path.join(PROJECT_ROOT, "01_Assets", "Ground")
GROUND_TYPES = (
    [d for d in os.listdir(GROUND_DIR) if os.path.isdir(os.path.join(GROUND_DIR, d))]
    if os.path.exists(GROUND_DIR) else ["Ground_001"]
)

FACES = ['TOP', 'BOTTOM', 'FRONT', 'BACK', 'LEFT', 'RIGHT']

# ==========================================
# 2. 劇本生成
# ==========================================
def generate_config(frame_id: str, category: str) -> dict:
    """
    生成一幀的完整隨機場景設定。
    frame_id: 字串，例如 "train_0000"
    所有欄位名稱需與 02_blender_render.py 的 config 讀取保持一致。
    """
    config = {
        "frame_id": frame_id,
        "category": category,
        "box": {
            "location_xy": [random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5)],
            "rotation_z":  random.uniform(0, 2 * math.pi),
        },
        "camera": {
            "radius":        random.uniform(1.2, 2.5),
            "azimuth":       random.uniform(0, 360),
            "elevation":     random.uniform(20, 80),   # 擴大俯仰角：覆蓋低角度側視與高角度俯視
            "target_jitter": [random.uniform(-0.02, 0.02) for _ in range(3)],
        },
        "environment": {
            "hdri_rotation_z": random.uniform(0, 360),
            "bg_strength":     random.uniform(0.8, 1.5),   # 世界光強度下限，避免過暗 HDRI
            "ground": {
                "pbr_folder":    random.choice(GROUND_TYPES),
                "uv_scale":      random.uniform(10.0, 15.0),
                "uv_rotation_z": random.uniform(0, 360),
            },
        },
        "objects": [],
    }

    defect_pool = []

    # Rule A：投影式 Stain（empty pivot 旋轉決定投影方向）
    if category in ("stain_only", "both"):
        for i in range(random.randint(1, 3)):
            defect_pool.append({
                "type":           "defect",
                "name":           "Stain_Decal",
                "rule":           "A",
                "empty_rotation": [random.uniform(0, 2 * math.pi) for _ in range(3)],
                "scale":          random.uniform(0.5, 0.8),
                "z_index":        i + 1,
            })

    # Rule B：面定位式 Puncture
    if category in ("puncture_only", "both"):
        for i in range(random.randint(1, 2)):
            defect_pool.append({
                "type":     "defect",
                "name":     "Puncture_Decal",
                "rule":     "B",
                "face":     random.choice(FACES),
                "u":        random.uniform(-0.7, 0.7),
                "v":        random.uniform(-0.7, 0.7),
                "rotation": random.uniform(0, 360),
                "scale":    random.uniform(0.25, 0.4),   # 下限 0.25 → 避免 BBox 過小難偵測
                "z_index":  i + 5,
            })

    config["objects"] = defect_pool
    return config


# ==========================================
# 3. 主執行
# ==========================================
if __name__ == "__main__":
    # defect 類別加上安全緩衝，確保 YOLO2 cropper 過濾後仍能達到目標數量
    render_counts = {
        cat: num if cat == "clean" else math.ceil(num * SAFETY_MARGIN)
        for cat, num in DISTRIBUTION.items()
    }
    total_render      = sum(render_counts.values())
    total_yolo2_target = sum(DISTRIBUTION.values())

    print(f"🎬 開始生成劇本...")
    print(f"   YOLO2 目標數量: {DISTRIBUTION}（總計 {total_yolo2_target} 張）")
    print(f"   實際渲染數量  : {render_counts}（總計 {total_render} 張，defect ×{SAFETY_MARGIN} 緩衝）")
    print(f"   輸出至: {OUTPUT_DIR}\n")

    count = FRAME_START_OFFSET
    for category, num in render_counts.items():
        for _ in range(num):
            frame_id = f"train_{count:04d}"
            cfg = generate_config(frame_id, category)
            out_path = os.path.join(OUTPUT_DIR, f"{frame_id}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=4, ensure_ascii=False)
            count += 1

    print(f"✅ 生成完畢！{count} 份劇本已存至: {OUTPUT_DIR}")
    print(f"   （YOLO1 訓練量: 全 {count} 張；YOLO2 每類上限依 CLASS_LIMIT 設定）")
