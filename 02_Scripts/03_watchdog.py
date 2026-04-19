"""
03_watchdog.py
用法: python 03_watchdog.py

全自動流水線守衛：
  1. 自動執行 01_orchestrator.py 生成劇本（若 configs 不存在或格式有誤）
  2. 不斷啟動 Blender 渲染，直到達到 TOTAL_TARGET 張
  3. 超過 TIMEOUT_SECONDS 沒有新圖產生時強制重啟 Blender
"""

import os
import subprocess
import time
import glob
import json
import sys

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
print(f"🛡️  Watchdog 啟動！目標: {TOTAL_TARGET} 張")
print(f"⏱️  單次 Blender 逾時限制: {TIMEOUT_SECONDS} 秒")
print(f"{'='*50}\n")

# Step 1: 確認/生成 configs
if not configs_are_valid():
    run_orchestrator()

config_count = len(glob.glob(os.path.join(CONFIG_DIR, "*.json")))
print(f"✅ configs 就緒：{config_count} 份劇本\n")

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
        print(f"\n🎉 完成！{current_count} / {TOTAL_TARGET} 張已渲染。Watchdog 下班。")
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
