"""
03_render_operator.py
Usage: python 03_render_operator.py

Fully-automated render pipeline manager:
  1. Runs 01_orchestrator.py to generate scene scripts if configs are missing or invalid
  2. Repeatedly launches Blender until TOTAL_TARGET frames are rendered
  3. Force-restarts Blender if no new frames appear within TIMEOUT_SECONDS
  4. Built-in resume-from-checkpoint and timing log (render_timing.json)
"""

import os
import subprocess
import time
import glob
import json
import sys
from datetime import datetime, timedelta

# Windows CP950 終端無法顯示 emoji，強制改為 UTF-8
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# ==========================================
# 路徑設定 (絕對路徑，避免所有相對路徑 Bug)
# ==========================================
PROJECT_ROOT   = r"D:\CardboardBox_detect"
BLENDER_EXE    = r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"
BLEND_FILE     = r"D:\CardboardBox_detect\03_Blender_Project\AICV_MotherFile_Cardboard_detect.blend"

ORCHESTRATOR   = os.path.join(PROJECT_ROOT, "02_Scripts", "01_orchestrator.py")
RENDER_SCRIPT  = os.path.join(PROJECT_ROOT, "02_Scripts", "02_blender_render.py")
CONFIG_DIR     = os.path.join(PROJECT_ROOT, "06_Raw_Output", "configs")
OUTPUT_DIR     = os.path.join(PROJECT_ROOT, "06_Raw_Output", "images")

TOTAL_TARGET    = 5900  # VISUAL_QA=100 / TEST=500 / PRODUCTION=5900（clean 2000 + defect 3000×1.30=3900）
TIMEOUT_SECONDS = 300   # 單次 Blender 執行上限（秒）

TIMING_LOG = os.path.join(PROJECT_ROOT, "06_Raw_Output", "render_timing.json")


# ==========================================
# 計時工具（僅記錄，不干擾主流程輸出）
# ==========================================
def init_timing(start_count: int) -> dict:
    """若 timing log 不存在則新建；已存在代表斷點續跑，保留原始起點。"""
    if os.path.exists(TIMING_LOG):
        with open(TIMING_LOG, "r", encoding="utf-8") as f:
            return json.load(f)
    record = {
        "experiment": "production_v1_5000",
        "target": TOTAL_TARGET,
        "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "start_count": start_count,
    }
    with open(TIMING_LOG, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print(f"⏱️  計時開始：{record['start_time']}（起始張數 {start_count}）")
    return record


def finalize_timing(record: dict, final_count: int):
    """完成時寫入結束資訊並印出摘要。"""
    start = datetime.strptime(record["start_time"], "%Y-%m-%d %H:%M:%S")
    elapsed = datetime.now() - start
    done = final_count - record["start_count"]
    elapsed_h = elapsed.total_seconds() / 3600

    record["end_time"]             = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record["end_count"]            = final_count
    record["images_rendered"]      = done
    record["total_hours"]          = round(elapsed_h, 2)
    record["avg_images_per_hour"]  = round(done / elapsed_h, 1) if elapsed_h > 0 else 0
    record["avg_seconds_per_image"] = round(elapsed.total_seconds() / done, 1) if done > 0 else 0

    with open(TIMING_LOG, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*50}")
    print(f"  渲染計時摘要（{record['experiment']}）")
    print(f"{'='*50}")
    print(f"  開始：{record['start_time']}  結束：{record['end_time']}")
    print(f"  張數：{record['start_count']} → {final_count}（共 {done} 張）")
    print(f"  耗時：{str(elapsed).split('.')[0]}")
    print(f"  速度：{record['avg_images_per_hour']} 張/小時（{record['avg_seconds_per_image']} 秒/張）")
    print(f"  記錄：{TIMING_LOG}")
    print(f"{'='*50}\n")


# ==========================================
# 工具函式
# ==========================================
def count_rendered_images() -> int:
    if not os.path.exists(OUTPUT_DIR):
        return 0
    return len(glob.glob(os.path.join(OUTPUT_DIR, "*.png")))


def configs_are_valid() -> bool:
    """
    確認 configs 存在且格式正確（含 box、camera.radius、environment.ground 欄位）。
    只檢查第一個 JSON 即可代表整批。
    """
    json_files = glob.glob(os.path.join(CONFIG_DIR, "*.json"))
    if not json_files:
        return False
    try:
        with open(json_files[0], 'r') as f:
            cfg = json.load(f)
        # 必要欄位檢查
        assert "box" in cfg
        assert "radius" in cfg["camera"]
        assert "ground" in cfg["environment"]
        assert isinstance(cfg["frame_id"], str)   # "train_0000" 格式
        return True
    except Exception:
        return False


def run_orchestrator():
    """呼叫 01_orchestrator.py 生成劇本 JSON"""
    print("🔧 configs 不存在或格式不符，自動執行 01_orchestrator.py ...")

    # 清除舊的格式不符 configs
    old_jsons = glob.glob(os.path.join(CONFIG_DIR, "*.json"))
    for f in old_jsons:
        os.remove(f)
    if old_jsons:
        print(f"   🗑️  已清除 {len(old_jsons)} 份舊劇本")

    result = subprocess.run(
        [sys.executable, ORCHESTRATOR],
        capture_output=True, text=True
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"❌ 01_orchestrator.py 執行失敗！\n{result.stderr}")
        sys.exit(1)


# ==========================================
# 主流程
# ==========================================
print(f"\n{'='*50}")
print(f"🛡️  Render Operator 啟動！目標: {TOTAL_TARGET} 張")
print(f"⏱️  單次 Blender 逾時限制: {TIMEOUT_SECONDS} 秒")
print(f"{'='*50}\n")

# Step 1: 確認/生成 configs
if not configs_are_valid():
    run_orchestrator()

config_count = len(glob.glob(os.path.join(CONFIG_DIR, "*.json")))
print(f"✅ configs 就緒：{config_count} 份劇本\n")

# 計時初始化（斷點續跑時保留原始起點）
timing_record = init_timing(count_rendered_images())

# Step 2: 確認 Blender 與 .blend 存在
if not os.path.exists(BLENDER_EXE):
    print(f"❌ 找不到 Blender！請確認路徑：\n   {BLENDER_EXE}")
    sys.exit(1)
if not os.path.exists(BLEND_FILE):
    print(f"❌ 找不到 .blend 檔！請確認路徑：\n   {BLEND_FILE}")
    sys.exit(1)

# Step 3: 渲染迴圈
cmd = [
    BLENDER_EXE,
    "-b",
    BLEND_FILE,
    "--factory-startup",    # 禁用外掛，防止背景模式卡死
    "--enable-autoexec",    # 允許執行場景內建腳本
    "--python",
    RENDER_SCRIPT,
]

while True:
    current_count = count_rendered_images()

    if current_count >= TOTAL_TARGET:
        print(f"\n🎉 完成！{current_count} / {TOTAL_TARGET} 張已渲染。Render Operator 下班。")
        finalize_timing(timing_record, current_count)
        break

    print(f"📊 進度: {current_count} / {TOTAL_TARGET}　→ 啟動 Blender...")

    try:
        process = subprocess.run(cmd, timeout=TIMEOUT_SECONDS)
        print(f"⚠️  Blender 結束，Exit Code: {process.returncode}")
    except subprocess.TimeoutExpired:
        print(f"🚨 Blender 超過 {TIMEOUT_SECONDS} 秒未完成，強制終止並重啟...")
    except Exception as e:
        print(f"❌ 未知錯誤: {e}")

    new_count = count_rendered_images()
    print(f"   本次新增: {new_count - current_count} 張（累計 {new_count} 張）")
    print("⏳ 3 秒後重新檢查...\n")
    time.sleep(3)
