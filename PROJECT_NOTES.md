# CardboardBox_detect — 專案說明文件

## 專案最終目標

使用筆電視訊鏡頭，即時執行兩階段 YOLO 推論：
1. **YOLO1** 偵測畫面中的紙箱，框出 The Box（class 0）
2. **Crop Program** 將 YOLO1 的 BBox ROI 裁切出來
3. **YOLO2** 在 ROI 內偵測瑕疵：Stain（class 0）、Puncture（class 1）

用戶拿著紙箱出現在鏡頭前，系統即時框出紙箱位置與所有瑕疵。

**核心 Feature：使用 Synthetic Data Generation（合成資料）來解決真實標記資料不足的問題。**

---

## 兩階段 YOLO 模型規格

| 模型 | 架構 | 輸入 | 偵測目標 | Class ID |
|------|------|------|----------|----------|
| YOLO1 | YOLOv8n | 全幀畫面 | 紙箱 (The Box) | 0 |
| YOLO2 | YOLOv8n | YOLO1 裁切的紙箱 ROI | Stain、Puncture | Stain=0, Puncture=1 |

---

## 目錄結構

```
CardboardBox_detect/
├── 01_Assets/                      # 素材庫
│   ├── Ground/                     # 地面材質 (29 種，每種含 Color/Normal/Roughness)
│   ├── HDRIs/                      # 環境光照 (20 個 .exr 檔)
│   ├── decals/
│   │   ├── defects/                # 瑕疵 Decal 貼圖 (64 張)
│   │   │   ├── Stain/              # 污漬 (20 張)
│   │   │   ├── Puncture/           # 破孔 (7 張)
│   │   │   ├── Ink/                # 墨水 (12 張)
│   │   │   ├── Scratch/            # 刮痕 (16 張)
│   │   │   └── Surface_Damage/     # 表面損傷 (9 張)
│   │   └── interference/           # 干擾貼圖 (條碼/標籤/彩色標籤)
│   └── real_refs/
│       └── 0408/                   # 真實參考照片資料集
│           ├── Roboflow_Ready/     # 已整理好可用的 124 張真實圖 (含各類別)
│           ├── images/             # 114 張真實圖
│           ├── labels/             # 對應 YOLO 標記 (class: 0=Box, 1=Stain, 2=Puncture)
│           └── labels_origin/      # 原始多類別標記備份
│
├── 02_Scripts/                     # 流水線腳本 (依序執行)
│   ├── 01_orchestrator.py          # 生成場景 JSON 劇本
│   ├── 02_blender_render.py        # Blender 內部執行：算圖 + 輸出 Mask
│   ├── 03_watchdog.py              # 外部守衛：自動重啟 Blender 至完成
│   ├── 04_annotator_yolo1.py       # 從 Mask 生成 YOLO1 標記 (全圖紙箱 BBox)
│   └── 05_cropper_yolo2.py         # 裁切 ROI + 生成 YOLO2 標記 (瑕疵座標)
│
├── 03_Blender_Project/
│   └── AICV_MotherFile_Cardboard_detect.blend   # Blender 主場景
│
├── 04_Dataset_YOLO1/               # YOLO1 訓練資料集
│   ├── images/train/
│   └── labels/train/
│
├── 05_Dataset_YOLO2/               # YOLO2 訓練資料集
│   ├── images/train/
│   └── labels/train/
│
├── 06_Raw_Output/                  # Blender 原始輸出
│   ├── configs/                    # 場景劇本 JSON (50 份，已生成)
│   ├── images/                     # 算圖輸出 PNG
│   └── masks/                      # Segmentation Mask PNG
│
└── venv/                           # Python 虛擬環境
```

---

## 合成資料生成流水線

### 流程圖

```
[01_orchestrator.py]
  └─ 生成 N 份 JSON 劇本 (camera/light/defect 隨機參數)
        ↓
[03_watchdog.py] ← 外部守衛
  └─ 持續呼叫 Blender (背景模式)
        ↓
[02_blender_render.py] ← Blender 內部執行
  └─ 讀取 JSON → 設置場景 → 算圖 → 輸出 PNG + Mask
        ↓
[04_annotator_yolo1.py]
  └─ 讀取 Box Mask → 計算 BBox → 寫入 YOLO1 labels
        ↓
[05_cropper_yolo2.py]
  └─ 裁切紙箱 ROI → 重算瑕疵座標 → 寫入 YOLO2 labels
        ↓
[訓練 YOLO1 & YOLO2]
        ↓
[即時推論腳本 (待開發)]
  └─ 鏡頭 → YOLO1 → Crop → YOLO2 → 疊加顯示
```

### 場景劇本分類（01_orchestrator.py）

| Category | 說明 | 目前設定比例 |
|----------|------|-------------|
| `clean` | 無瑕疵紙箱 | 50% (25/50) |
| `stain_only` | 只有污漬 | 20% (10/50) |
| `puncture_only` | 只有破孔 | 20% (10/50) |
| `both` | 污漬 + 破孔 | 10% (5/50) |

> **注意：** 目前 `TOTAL_IMAGES = 50` 為測試用小批次。正式訓練應調高至 2000–5000 張。

### Blender 渲染腳本（02_blender_render.py）

- 含**斷點續傳**：若 PNG 已存在則跳過，可中斷後繼續執行
- 輸出：`06_Raw_Output/images/{frame_id:05d}.png`
- 輸出：`06_Raw_Output/masks/{frame_id:05d}_mask_0_The_Box.png` 等

### Watchdog（03_watchdog.py）

- 路徑：`C:\Program Files\Blender Foundation\Blender 4.2\blender.exe`（請確認版本號）
- `.blend` 檔：`03_Blender_Project/AICV_MotherFile_Cardboard_detect.blend`
- 使用 `--factory-startup` 停用插件防卡死
- 單次超過 **300 秒** 強制重啟

---

## 真實參考資料

位於 `01_Assets/real_refs/0408/`，已收集 **114 張**真實照片，附 YOLO 格式標記：

| 類別 | 數量 |
|------|------|
| clean_box | 60 張 |
| stain | 24 張 |
| puncture | 20 張 |
| both | 8 張 |
| empty_background | 22 張 |

`Roboflow_Ready/` 資料夾內有整理好可直接使用的版本（124 張）。

真實資料的 label 原始格式（三類）：class 0=Box, 1=Stain, 2=Puncture。
混合進訓練集時需注意 class ID 對齊。

---

## 目前進度（截至 2026-04-14）

| 步驟 | 狀態 |
|------|------|
| 01 生成 JSON 劇本 (50 份) | **✅ 完成** |
| 02/03 Blender 批次算圖 | **⏳ 尚未執行** |
| 04 生成 YOLO1 資料集 | **⏳ 等待算圖完成** |
| 05 生成 YOLO2 資料集 | **⏳ 等待算圖完成** |
| YOLO1 模型訓練 | **⏳ 待開發** |
| YOLO2 模型訓練 | **⏳ 待開發** |
| 即時推論腳本（視訊鏡頭） | **⏳ 待開發** |

**當前卡點：** 需執行 `03_watchdog.py` 啟動 Blender 批次算圖。

---

## 下一步行動清單

1. **確認 Blender 路徑** — 確保 `03_watchdog.py` 中的版本號正確
2. **執行算圖** — `python 02_Scripts/03_watchdog.py`
3. **確認 .blend 場景** — 場景內需能正確讀取 JSON 並輸出各物件的 Mask Pass
4. **執行標記腳本** — `python 02_Scripts/04_annotator_yolo1.py`
5. **執行裁切腳本** — `python 02_Scripts/05_cropper_yolo2.py`
6. **訓練 YOLO1** — `yolo train model=yolov8n.pt data=yolo1.yaml`
7. **訓練 YOLO2** — `yolo train model=yolov8n.pt data=yolo2.yaml`
8. **開發即時推論腳本** — 串接鏡頭 + 兩段 YOLO + 即時框選顯示

---

## 重要設定與常數

```python
# 03_watchdog.py
BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"
BLEND_FILE  = r"D:\CardboardBox_detect\03_Blender_Project\AICV_MotherFile_Cardboard_detect.blend"
TOTAL_TARGET = 50        # 正式訓練請調高
TIMEOUT_SECONDS = 300    # Blender 卡死超時門檻

# 05_cropper_yolo2.py
PADDING_RATIO = 0.05     # ROI 往外擴 5% 防止瑕疵被切邊
CLASS_LIMIT = 5          # 每類最多採樣數（測試值，正式調高）
```

---

## YOLO 訓練資料格式說明

### YOLO1（全圖 → 找紙箱）
- images: `04_Dataset_YOLO1/images/train/*.png`
- labels: `04_Dataset_YOLO1/labels/train/*.txt`
- 格式：`0 cx cy w h`（class 0 = The Box）

### YOLO2（紙箱 ROI → 找瑕疵）
- images: `05_Dataset_YOLO2/images/train/*.png`
- labels: `05_Dataset_YOLO2/labels/train/*.txt`
- 格式：`0 cx cy w h` / `1 cx cy w h`（class 0 = Stain, class 1 = Puncture）
- clean 圖片：labels 檔案為空（或不存在）
