import os
import subprocess
import time
import glob

# ==========================================
# 自動化守衛腳本 (Watchdog) - 50 張進化版 🛡️
# ==========================================
TOTAL_TARGET = 50       # 測試目標張數
TIMEOUT_SECONDS = 300   # 🌟 新增防呆：如果 Blender 卡住超過 5 分鐘，直接強制砍掉重練！

# --- 路徑設定區 (已寫死為絕對路徑) ---
PROJECT_ROOT = r"D:\CardboardBox_detect" 

# ⚠️ 請確認版本號，若不是 4.0 請自行修改
BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe" 

# ⚠️ 請把 "your_scene.blend" 換成你專案內真實的 Blender 檔名！
# 請保留前面的 r，並把你複製的路徑貼在雙引號裡面
BLEND_FILE = r"D:\CardboardBox_detect\03_Blender_Project\AICV_MotherFile_Cardboard_detect.blend"

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "images")
RENDER_SCRIPT = os.path.join(PROJECT_ROOT, "02_Scripts", "02_blender_render.py") 

def count_rendered_images():
    # 檢查資料夾是否存在，不存在就回傳 0
    if not os.path.exists(OUTPUT_DIR): 
        return 0
    # 計算裡面有幾張 png 圖片
    return len(glob.glob(os.path.join(OUTPUT_DIR, "*.png")))

print(f"🛡️ 終極 Watchdog 守衛啟動！目標 {TOTAL_TARGET} 張。")
print(f"⏱️ 啟用防卡死機制：單次執行超過 {TIMEOUT_SECONDS} 秒將強制重啟。")

while True:
    current_count = count_rendered_images()
    
    if current_count >= TOTAL_TARGET:
        print(f"🎉 恭喜！{TOTAL_TARGET} 張圖片已全數生成完畢！守衛下班。")
        break
        
    print(f"📊 目前進度: {current_count} / {TOTAL_TARGET}")
    print("🚀 啟動 Blender (背景模式)...")
    
    # -b 代表背景模式 (不開啟 GUI)
    cmd = [
    BLENDER_EXE, 
    "-b", 
    BLEND_FILE, 
    "--factory-startup", # 🌟 關鍵 1：以原廠預設啟動，暫時禁用 Gscatter 等所有插件，防止它們在背景模式下卡死
    "--enable-autoexec", # 🌟 關鍵 2：強制允許執行檔案內建的驅動(Drivers)與腳本，避免被安全機制擋下
    "--python", 
    RENDER_SCRIPT
    ]
    
    try:
        # 🌟 這裡加入了 timeout 參數
        process = subprocess.run(cmd, timeout=TIMEOUT_SECONDS)
        print(f"⚠️ Blender 進程結束，Exit Code: {process.returncode}")
        
    except subprocess.TimeoutExpired:
        # 如果超過時間沒跑完，就會觸發這裡
        print(f"🚨 警告：Blender 執行超過 {TIMEOUT_SECONDS} 秒卡死，已被 Watchdog 強制終止！")
    except Exception as e:
        print(f"❌ 發生未知錯誤: {e}")
        
    print("⏳ 等待 3 秒後重新檢查並重啟...\n")
    time.sleep(3)