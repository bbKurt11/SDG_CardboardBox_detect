# CardboardBox_detect — 專案說明文件

## 專案最終目標

使用筆電視訊鏡頭，即時執行兩階段 YOLO 推論：
1. **YOLO1** 偵測畫面中的紙箱，框出 The Box（class 0）
2. **Crop Program** 依照 YOLO1 輸出的 BBox 裁切出紙箱 ROI
3. **YOLO2** 在 ROI 內偵測瑕疵：Stain（class 0）、Puncture（class 1）

用戶拿著紙箱出現在鏡頭前，系統以肉眼可感受的 Realtime 同時框出 The Box / Stain / Puncture。

**核心 Feature：使用 Synthetic Data Generation（合成資料）來解決真實標記資料不足的問題。**

**方法論：Zero-shot Sim-to-Real Transfer** — 訓練集 100% 使用合成資料，透過 Domain Randomization
（隨機相機、光照、地面材質、瑕疵位置/大小/貼圖）使模型直接泛化至真實場景。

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
├── 01_Assets/                          # 素材庫
│   ├── Ground/                         # 地面材質 (29 種，每種含 Color/Normal/Roughness)
│   ├── HDRIs/                          # 環境光照 (20 個 .exr 檔)
│   ├── decals/
│   │   ├── defects/                    # 瑕疵 Decal 貼圖 (64 張)
│   │   │   ├── Stain/                  # 污漬 (20 張)
│   │   │   ├── Puncture/               # 破孔 (7 張)
│   │   │   ├── Ink/                    # 墨水 (12 張)
│   │   │   ├── Scratch/                # 刮痕 (16 張)
│   │   │   └── Surface_Damage/         # 表面損傷 (9 張)
│   │   └── interference/               # 干擾貼圖 (條碼/標籤/彩色標籤)
│   └── real_refs/
│       └── 0408/                       # 真實參考照片 (Val / Test 專用，不入訓練)
│           ├── Roboflow_Ready/         # 124 張 (各類別)
│           ├── images/                 # 114 張原始真實圖
│           ├── labels/                 # YOLO 格式標記
│           └── labels_origin/          # 原始多類別標記備份
│
├── 02_Scripts/                         # 流水線腳本 (依序執行)
│   ├── 00_scene_health_check.py        # Blender 場景健檢，輸出 scene_spec.md
│   ├── 01_orchestrator.py              # 劇本生成器 (正式版，輸出到 06_Raw_Output/configs)
│   ├── 02_blender_render.py            # Blender 內部執行：算圖 + 輸出 Mask
│   ├── 03_watchdog.py                  # 外部守衛：自動重啟 Blender 至完成
│   ├── 04_annotator_yolo1.py           # Mask → YOLO1 全圖 BBox labels
│   ├── 05_cropper_yolo2.py             # 裁切 ROI → 重算座標 → YOLO2 labels
│   ├── 06_build_dataset.py             # (待開發) 整合 train/val/test 分割 + 複製真實圖
│   │
│   ├── [參考用，勿修改]
│   ├── object_orchestrator_v7.py       # 舊版劇本生成器 (上一代架構，參考邏輯用)
│   └── hsd_pipeline_mvp_v15.py         # 上一代完整 Blender 渲染腳本 (參考邏輯用)
│
├── 03_Blender_Project/
│   └── AICV_MotherFile_Cardboard_detect.blend   # Blender 主場景 (不入版控)
│
├── 04_Dataset_YOLO1/                   # YOLO1 訓練資料集
│   ├── images/
│   │   ├── train/                      # 3000 張合成圖
│   │   ├── val/                        # 30 張 (20 真實 + 10 合成)
│   │   └── test/                       # 100 張 (80 真實 clean + 20 真實 defect)
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
│
├── 05_Dataset_YOLO2/                   # YOLO2 訓練資料集 (紙箱 ROI)
│   ├── images/
│   │   ├── train/                      # 3000 張合成 ROI
│   │   ├── val/                        # 30 張 (10 真實 clean + 20 合成 clean)
│   │   └── test/                       # 80 張 (40 真實 clean + 40 真實 defect)
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
│
├── 06_Raw_Output/                      # Blender 原始輸出 (不入版控)
│   ├── configs/                        # 場景劇本 JSON
│   ├── images/                         # 算圖輸出 PNG (全圖)
│   └── masks/                          # Segmentation Mask PNG
│
└── 07_Models/                          # 訓練完成的模型權重
    ├── yolo1/
    └── yolo2/
```

---

## Dataset 規劃（正式版）

### 總算圖量：5000 張（一次渲染同時服務 YOLO1 + YOLO2）

| Category | 數量 | YOLO1 用途 | YOLO2 用途 |
|----------|------|-----------|-----------|
| `clean` | 2000 張 | 紙箱正樣本 | 負樣本（空 label）|
| `stain_only` | 1000 張 | 紙箱正樣本 | Stain 偵測 |
| `puncture_only` | 1000 張 | 紙箱正樣本 | Puncture 偵測 |
| `both` | 1000 張 | 紙箱正樣本 | Stain + Puncture 多類別 |
| **Total** | **5000 張** | | |

> **設計原則：一次 Blender 全圖渲染 → 程式碼裁切 ROI**
> 不在 Blender 內對準 ROI 渲染，理由：訓練時的 ROI 裁切邏輯應與推論時的 YOLO1 → crop 完全鏡像，
> 避免訓練/推論的 ROI 分布不一致產生額外的 domain gap。

---

### YOLO1 Dataset 分割

| Split | 來源 | 數量 | 說明 |
|-------|------|------|------|
| **train** | 合成圖（全類別）| **3000 張** | 2000 clean + 1000 含 decal |
| **val** | 真實照片 + 合成 | **30 張** | 20 張真實 clean + 10 張合成 clean |
| **test** | 真實照片 | **100 張** | 80 張真實 clean + 20 張真實 defect |

- Labels 格式：`0 cx cy w h`（class 0 = The Box）
- Val/Test 的真實照片來自 `01_Assets/real_refs/0408/`

---

### YOLO2 Dataset 分割

| Split | 來源 | 數量 | 說明 |
|-------|------|------|------|
| **train** | 合成 ROI（有瑕疵）| **3000 張** | 1000 stain + 1000 puncture + 1000 both |
| **val** | 真實 + 合成 clean ROI | **30 張** | 10 張真實 clean + 20 張合成 clean |
| **test** | 真實照片 ROI | **80 張** | 40 張真實 clean + 40 張真實 defect |

- Labels 格式：`0 cx cy w h`（Stain）/ `1 cx cy w h`（Puncture）
- clean 圖片的 label 檔案為空
- ROI 裁切含 **5% padding** 防止瑕疵被切邊

---

## 腳本設計規劃

> **參考檔案（勿修改）：**
> - `object_orchestrator_v7.py` — 舊版劇本生成器，路徑與常數與本專案不符，僅供邏輯參考
> - `hsd_pipeline_mvp_v15.py` — 舊版完整 Blender 腳本，本專案的 02_blender_render.py 以此為基礎改寫

---

### 01_orchestrator.py（正式劇本生成器）

基於 `object_orchestrator_v7.py` 邏輯，修正輸出路徑至 `06_Raw_Output/configs`。

```python
TOTAL_IMAGES = 50              # TEST=50 / PRODUCTION=5000
DISTRIBUTION = {               # TEST           / PRODUCTION
    "clean":          25,      # 25             / 2000
    "stain_only":     10,      # 10             / 1000
    "puncture_only":  10,      # 10             / 1000
    "both":            5,      #  5             / 1000
}
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "configs")
```

---

### 02_blender_render.py（Blender 算圖主腳本）

每幀三個 Pass：
1. **PASS 1** — 主圖（Cycles 64 samples + Denoising）→ `06_Raw_Output/images/{frame_id}.png`
2. **PASS 2** — 紙箱 Mask（白色 Emission，8 samples）→ `06_Raw_Output/masks/{frame_id}_mask_0_The_Box.png`
3. **PASS 3** — 瑕疵 Mask（逐一 Alpha-Preserved Emission，8 samples）→ `06_Raw_Output/masks/{frame_id}_mask_{i}_{class_name}.png`

---

### 04_annotator_yolo1.py（需擴充）

目前只產生 train split。未來需新增：
- `cv2.imread` 後的 None 防呆檢查（已修復）
- 從 `real_refs` 複製 20 張 clean 到 YOLO1 `val/`

---

### 05_cropper_yolo2.py（ROI 裁切）

```python
PADDING_RATIO = 0.05  # 維持
CLASS_LIMIT   = 5     # TEST=5 / PRODUCTION=1000
```

---

### 06_build_dataset.py（待開發）

整合腳本，負責：
1. 從 `06_Raw_Output/images/` 按 JSON category 分類
2. 依比例分配 train / val / test
3. 從 `real_refs/Roboflow_Ready/` 複製真實圖到 val / test
4. 對齊 YOLO1 和 YOLO2 的 label 格式

---

## Blender 場景規格（由 scene_spec.md 確認）

| 物件 | 名稱 | 說明 |
|------|------|------|
| 紙箱 | `Cardboard_Box` | MESH，0.303×0.265×0.210 m |
| 相機 | `Camera` | PERSP，85mm |
| 地面 | `Ground` | 20×20 m，Dynamic PBR |
| 污漬 | `Stain_Decal` | Defects Collection，Rule A（投影式）|
| 破孔 | `Puncture_Decal` | Defects Collection，Rule B（面定位式）|
| 膠帶 | `Tape_1`, `Tape_2` | Cardboard_Box 子物件 |
| 算圖 | Cycles | 1024×1024，RGBA，PNG |

---

## 真實參考資料（Val / Test 專用）

位於 `01_Assets/real_refs/0408/`：

| 類別 | 數量 | 用途 |
|------|------|------|
| clean_box | 60 張 | YOLO1 val(20) + test(80 中的 clean 部分) |
| stain | 24 張 | YOLO1 test(defect) / YOLO2 test |
| puncture | 20 張 | YOLO1 test(defect) / YOLO2 test |
| both | 8 張 | YOLO1 test(defect) / YOLO2 test |
| empty_background | 22 張 | 不使用 |

> 真實資料**全部用於 Val / Test，不混入 Train。**

---

## 目前進度（截至 2026-04-14）

| 步驟 | 狀態 |
|------|------|
| 00_scene_health_check.py | **✅ 完成** |
| 01_orchestrator.py | **✅ 完成（50 張測試版）** |
| 02_blender_render.py | **✅ 完成（重寫，三 Pass 架構）** |
| 03_watchdog.py | **✅ 完成（TOTAL_TARGET=50 測試中）** |
| 04_annotator_yolo1.py | **✅ 修復 None 檢查** |
| 05_cropper_yolo2.py | **✅ 修復 frame_id 格式 Bug** |
| Blender 算圖（50 張驗證）| **⏳ 待執行測試** |
| Blender 算圖（5000 張正式）| **⏳ 待 50 張驗證通過後執行** |
| 06_build_dataset.py | **⏳ 待開發** |
| YOLO1 訓練 | **⏳ 待執行** |
| YOLO2 訓練 | **⏳ 待執行** |
| 即時推論腳本 | **⏳ 待開發** |

**已驗證：** 636 張合成圖訓練，YOLO1 在合成圖達 0.97 信心值；Stain 達 0.40（需更多資料）。

---

## 重要設定與常數

```python
# 01_orchestrator.py (TEST → 改回 PRODUCTION 時)
TOTAL_IMAGES = 5000
DISTRIBUTION = {"clean": 2000, "stain_only": 1000, "puncture_only": 1000, "both": 1000}

# 03_watchdog.py (TEST → 改回 PRODUCTION 時)
BLENDER_EXE     = r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"
BLEND_FILE      = r"D:\CardboardBox_detect\03_Blender_Project\AICV_MotherFile_Cardboard_detect.blend"
TOTAL_TARGET    = 5000          # 測試時為 50
TIMEOUT_SECONDS = 300

# 02_blender_render.py
scene.cycles.samples = 64       # 主圖；Mask Pass 固定為 8

# 05_cropper_yolo2.py (TEST → 改回 PRODUCTION 時)
PADDING_RATIO = 0.05
CLASS_LIMIT   = 1000            # 測試時為 5
```

---

## 硬體規格

| 項目 | 規格 | 可行性 |
|------|------|--------|
| GPU | NVIDIA RTX 4050（6GB VRAM）| — |
| YOLOv8n 訓練 | batch=16, 640px → ~3.5GB | ✅ 足夠 |
| Blender Cycles 算圖 | 建議 samples=64 | ✅ 可行 |
| 即時雙段 YOLO 推論 | <1.5GB VRAM | ✅ 輕鬆 |
