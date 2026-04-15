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

| 模型 | 架構 | 輸入尺寸 | 偵測目標 | Class ID |
|------|------|----------|----------|----------|
| YOLO1 | YOLOv8n | 640×640（全幀） | 紙箱 (The Box) | 0 |
| YOLO2 | YOLOv8n | 640×640（紙箱 ROI） | Stain、Puncture | Stain=0, Puncture=1 |

> **YOLO2 的訓練輸入是 YOLO1 的輸出 crop，推論流程必須與訓練完全鏡像。**

---

## 目錄結構（實際）

```
CardboardBox_detect/
├── 01_Assets/                              # 素材庫
│   ├── Ground/                             # 地面 PBR 材質 (29 種，各含 Color/Normal/Roughness .jpg)
│   ├── HDRIs/                              # 環境光照 (.exr，20 個)
│   ├── decals/
│   │   ├── defects/                        # 瑕疵 Decal 貼圖
│   │   │   ├── Stain/                      # 污漬 (20 張 .png，帶 Alpha)
│   │   │   ├── Puncture/                   # 破孔 (7 張)
│   │   │   ├── Ink/                        # 墨水 (12 張)
│   │   │   ├── Scratch/                    # 刮痕 (16 張)
│   │   │   └── Surface_Damage/             # 表面損傷 (9 張)
│   │   └── interference/                   # 干擾貼圖
│   │       ├── Barcode/
│   │       ├── Colored_Labels/
│   │       └── Shipping Label/
│   └── real_refs/
│       └── 0408/                           # 真實參考照片 (Val / Test 專用，不入訓練)
│           ├── Roboflow_Ready/             # 124 張，已標記
│           ├── images/                     # 114 張原始真實圖
│           ├── labels/                     # YOLO 格式標記
│           ├── labels_origin/              # 原始多類別標記備份
│           ├── clean_box/                  # 60 張
│           ├── stain/                      # 24 張
│           ├── puncture/                   # 20 張
│           ├── both/                       # 8 張
│           └── empty_background/           # 22 張 (不使用)
│
├── 02_Scripts/                             # 流水線腳本 (依序執行)
│   ├── 00_scene_health_check.py            # Blender 場景健檢，輸出 scene_spec.md / .json
│   ├── 01_orchestrator.py                  # 劇本生成器：輸出 JSON 到 06_Raw_Output/configs/
│   ├── 02_blender_render.py                # Blender 內部腳本：三 Pass 算圖 + Mask 輸出
│   ├── 03_watchdog.py                      # 外部守衛：驗證 configs → 啟動 Blender → 自動重啟
│   ├── 04_annotator_yolo1.py               # Box Mask → YOLO1 全圖 BBox labels + QA 視覺化（無增強）
│   ├── 05_cropper_yolo2.py                 # 裁切紙箱 ROI → 增強 → YOLO2 labels + QA 視覺化
│   ├── 06_build_dataset.py                 # (待開發) train/val/test 分割 + 複製真實圖
│   ├── 07_augment_test.py                  # 影像增強視覺測試工具（比較原圖/YOLO1/YOLO2 效果）
│   ├── scene_spec.md                       # 00_scene_health_check 輸出的場景規格文件
│   ├── scene_spec.json                     # 同上，JSON 格式
│   │
│   └── [參考用，勿修改]
│       ├── object_orchestrator_v7.py       # 舊版劇本生成器（路徑/格式已不適用，邏輯參考）
│       ├── hsd_pipeline_mvp_v15.py         # 上一代 Blender 渲染腳本（02_blender_render.py 的原型）
│       └── auto_annotator_v6_0407.py       # 上一代 OpenCV 標註腳本（mask 處理邏輯參考）
│
├── 03_Blender_Project/
│   └── AICV_MotherFile_Cardboard_detect.blend   # Blender 主場景（不入版控）
│
├── 04_Dataset_YOLO1/                       # YOLO1 訓練資料集
│   ├── images/train/                       # 合成全圖 640×640
│   ├── images/val/                         # 真實 + 合成 clean
│   ├── images/test/                        # 真實照片
│   ├── labels/train/                       # class 0：The Box
│   ├── labels/val/
│   └── labels/test/
│
├── 05_Dataset_YOLO2/                       # YOLO2 訓練資料集（紙箱 ROI）
│   ├── images/train/                       # 合成 ROI（裁切自 YOLO1 Box BBox + 5% padding）
│   ├── images/val/
│   ├── images/test/
│   ├── labels/train/                       # class 0：Stain，class 1：Puncture
│   ├── labels/val/
│   └── labels/test/
│
├── 06_Raw_Output/                          # Blender 原始輸出（不入版控）
│   ├── configs/                            # 場景劇本 JSON（01_orchestrator.py 輸出）
│   ├── images/                             # 全圖 PNG（640×640，RGBA）
│   ├── masks/                              # Segmentation Mask PNG
│   ├── annotation/                         # (預留)
│   ├── images_ready/                       # 增強前的乾淨圖備份（供回溯比較）
│   │   ├── yolo1/                          # 04_annotator 輸出：原始全圖
│   │   └── yolo2/                          # 05_cropper 輸出：原始乾淨 ROI
│   ├── images_enhancement_test/            # 07_augment_test.py 輸出的視覺比較圖
│   └── qa_visualization/
│       ├── yolo1/                          # 04_annotator 輸出：綠框標紙箱，人眼 QA
│       └── yolo2/                          # 05_cropper 輸出：藍框 Stain / 黃框 Puncture（增強後），人眼 QA
│
└── 07_Models/                              # 訓練完成的模型權重（待建立）
    ├── yolo1/
    └── yolo2/
```

---

## Dataset 規劃（正式版 5000 張）

### 渲染分配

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

### YOLO1 Dataset 分割（目標：最大化紙箱偵測泛化能力）

| Split | 來源 | 數量 | 說明 |
|-------|------|------|------|
| **train** | 合成圖（全類別）| **3000 張** | 2000 clean + 1000 含 decal，強化各角度/光照/地面變化 |
| **val** | 真實照片 + 合成 | **30 張** | 20 張真實 clean + 10 張合成 clean |
| **test** | 真實照片 | **100 張** | 80 張真實 clean + 20 張真實 defect |

- Labels 格式：`0 cx cy w h`（class 0 = The Box）
- Val/Test 真實照片來自 `01_Assets/real_refs/0408/`

---

### YOLO2 Dataset 分割（目標：最大化瑕疵偵測精度）

| Split | 來源 | 數量 | 說明 |
|-------|------|------|------|
| **train** | 合成 ROI | **3000 張** | 1000 stain + 1000 puncture + 1000 both，類別平衡 |
| **val** | 真實 + 合成 clean ROI | **30 張** | 10 張真實 clean + 20 張合成 clean |
| **test** | 真實照片 ROI | **80 張** | 40 張真實 clean + 40 張真實 defect |

- Labels 格式：`0 cx cy w h`（Stain）/ `1 cx cy w h`（Puncture）
- Clean 圖 label 檔案為空（負樣本）
- ROI 裁切含 **5% padding** 防止瑕疵被切邊

---

## 腳本說明（當前實作）

> **參考檔案（勿修改）：**
> - `object_orchestrator_v7.py` — 舊版劇本生成器，邏輯參考用
> - `hsd_pipeline_mvp_v15.py` — 舊版 Blender 腳本，`02_blender_render.py` 的原型
> - `auto_annotator_v6_0407.py` — 舊版 OpenCV 標註，mask 處理邏輯參考

---

### 01_orchestrator.py

生成 Blender 場景劇本 JSON，每個 JSON 描述一幀的完整隨機設定。

```python
TOTAL_IMAGES = 500             # TEST=500 / PRODUCTION=5000
DISTRIBUTION = {               # 500 張測試          / 5000 張正式
    "clean":          250,     # 250                 / 2000
    "stain_only":     100,     # 100                 / 1000
    "puncture_only":  100,     # 100                 / 1000
    "both":            50,     #  50                 / 1000
}
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "configs")
```

JSON 欄位結構（須與 `02_blender_render.py` 完全對齊）：
```json
{
  "frame_id": "train_0000",
  "category": "stain_only",
  "box":         { "location_xy": [...], "rotation_z": ... },
  "camera":      { "radius": ..., "azimuth": ..., "elevation": ..., "target_jitter": [...] },
  "environment": { "hdri_rotation_z": ..., "ground": { "pbr_folder": ..., "uv_scale": ..., "uv_rotation_z": ... } },
  "objects":     [ { "type": "defect", "name": "Stain_Decal", "rule": "A", ... } ]
}
```

---

### 02_blender_render.py

Blender 內部腳本，由 `03_watchdog.py` 透過 `-b --python` 啟動。每幀三個 Pass：

| Pass | 目的 | samples | Denoising | 輸出 |
|------|------|---------|-----------|------|
| PASS 1 | 主圖（彩色） | 64 | ✅ 開 | `06_Raw_Output/images/{frame_id}.png` |
| PASS 2 | 紙箱 Mask（白色 Emission） | 8 | ❌ 關 | `masks/{frame_id}_mask_0_The_Box.png` |
| PASS 3 | 瑕疵 Mask（逐一 Alpha-Preserved Emission） | 8 | ❌ 關 | `masks/{frame_id}_mask_{i}_{class}.png` |

重要設計：
- 解析度：**640×640**（直接對齊 YOLO 輸入，省去後處理 resize）
- 斷點續傳：已存在的 `{frame_id}.png` 自動跳過
- Spawn & Destroy：複製母體 `Cardboard_Box`，部署 Decal，渲染，清除
- Rule A（Stain）：Empty Pivot 投影式 Shrinkwrap
- Rule B（Puncture）：面定位式，`uv_to_local_coords` + `apply_face_rotation`
- PASS 3 只渲染有 active_defects 的幀（clean 幀跳過）

---

### 03_watchdog.py

單一入口，`python 03_watchdog.py` 啟動整個流水線。

流程：
1. `configs_are_valid()` 驗證 JSON 格式（含 box/camera.radius/environment.ground/frame_id 為字串）
2. 若無效 → 自動清除舊 configs → 執行 `01_orchestrator.py` 重新生成
3. 確認 Blender 執行檔與 `.blend` 存在
4. 渲染迴圈：啟動 Blender → 計算新增張數 → 未達 TOTAL_TARGET 則重啟

```python
TOTAL_TARGET    = 500   # TEST=500 / PRODUCTION=5000
TIMEOUT_SECONDS = 300   # 單次 Blender 執行上限（秒）
```

---

### 04_annotator_yolo1.py

讀取 `06_Raw_Output/masks/{frame_id}_mask_0_The_Box.png`，用 OpenCV `findContours` 找最大輪廓，輸出 YOLO1 全圖 BBox。

**YOLO1 不套用影像增強**（全圖偵測紙箱，合成圖與真實圖差距不大，增強無益）。

資料流：
```
06_Raw_Output/images/        → 06_Raw_Output/images_ready/yolo1/   (乾淨備份)
                             → 04_Dataset_YOLO1/images/train/       (直接複製，無增強)
```

輸出：
- `06_Raw_Output/images_ready/yolo1/{frame_id}.png`（備份原圖）
- `04_Dataset_YOLO1/images/train/{frame_id}.png`（訓練圖，與原圖相同）
- `04_Dataset_YOLO1/labels/train/{frame_id}.txt`（`0 cx cy w h`）
- `06_Raw_Output/qa_visualization/yolo1/qa_{frame_id}.png`（綠框，人眼 QA）

---

### 05_cropper_yolo2.py

從全圖裁切紙箱 ROI，套用 Sim-to-Real 增強後輸出 YOLO2 訓練資料。

**關鍵設計（防止標框錯誤）：**

| 問題 | 解法 |
|------|------|
| 跨面 Stain 只框到最大輪廓 | `findNonZero` + `boundingRect(all_coords)` 框住所有非零像素 |
| Stain mask 強度弱被截掉 | Stain threshold=8 / Puncture threshold=25（各別調整）|
| 跨面邊緣碎片沒連起來 | `MORPH_CLOSE` 5×5 kernel |
| 假陽性噪點 | 面積 < 60px 或邊長 < 6px 丟棄 |
| Clean 圖出現在 QA 資料夾 | 無標框圖直接跳過 QA 存檔 |

```python
PADDING_RATIO = 0.05   # 維持
CLASS_LIMIT   = 50     # TEST=50 / PRODUCTION=1000
```

資料流：
```
06_Raw_Output/images/  →  [crop ROI]
                       →  06_Raw_Output/images_ready/yolo2/    (乾淨 ROI 備份，未增強)
                       →  [augment_yolo2()]
                       →  05_Dataset_YOLO2/images/train/       (增強後進訓練)
```

輸出：
- `06_Raw_Output/images_ready/yolo2/{frame_id}.png`（備份原始 ROI）
- `05_Dataset_YOLO2/images/train/{frame_id}.png`（增強後訓練圖）
- `05_Dataset_YOLO2/labels/train/{frame_id}.txt`（有瑕疵才建檔）
- `06_Raw_Output/qa_visualization/yolo2/qa_{frame_id}.png`（增強後標框，藍=Stain，黃=Puncture）

---

### Sim-to-Real 影像增強策略

> **⚠️ 注意：目前增強參數為初始校準版本，效果尚未完整驗證。**
> **待 YOLO1 / YOLO2 fine-tune 後，依據 val/test 數據結果（mAP、混淆矩陣）回頭微調增強強度。**

**增強對象：僅 YOLO2 train 的合成 ROI**

| 對象 | 策略 | 理由 |
|------|------|------|
| YOLO1 train | 無增強 | 全圖偵測紙箱，合成/真實差距可接受 |
| YOLO2 train | 見下表 | ROI 為 YOLO1 crop 放大，真實畫質明顯降級 |
| Val / Test | 絕對不增強 | 為真實照片，需誠實反映部署效果 |

**YOLO2 增強參數（對齊 Acer Nitro AN515 720p CMOS webcam）：**

```python
# 推論裝置：Acer Nitro AN515，720p 基礎 CMOS，無 AWB，H.264 串流壓縮
def augment_yolo2(img):
    # 冷色偏移（固定色溫無 AWB，室內偏冷藍）
    R -= 6,  B += 10
    # 對比壓縮（webcam 動態範圍比 Blender 渲染窄）
    img = img * 0.90 + 13
    # 輕微柔焦（720p crop 放大後解析度降級）
    GaussianBlur ksize=3
    # JPEG 壓縮（H.264 串流色塊）
    JPEG quality=72
    # 輕量噪點（基礎 CMOS 感光元件）
    Gaussian noise std=4
```

**07_augment_test.py**：視覺測試工具，從 `06_Raw_Output/images/` 取樣 6 張，
輸出「原圖 | YOLO1 | YOLO2」三欄比較圖到 `06_Raw_Output/images_enhancement_test/`。

---

### 06_build_dataset.py（待開發）

整合腳本，負責：
1. 從 `06_Raw_Output/images/` 按 JSON category 分類
2. 依比例分配 train / val / test
3. 從 `real_refs/0408/` 複製真實圖到 val / test
4. 對齊 YOLO1 和 YOLO2 的 label 格式與資料夾結構

---

## Blender 場景規格（由 scene_spec.md 確認）

| 物件 | 名稱 | 說明 |
|------|------|------|
| 紙箱 | `Cardboard_Box` | MESH，0.303×0.265×0.210 m |
| 相機 | `Camera` | PERSP，85mm |
| 地面 | `Ground` | 20×20 m，Dynamic PBR（29 種隨機切換）|
| 污漬 | `Stain_Decal` | Defects Collection，Rule A（投影式 Shrinkwrap）|
| 破孔 | `Puncture_Decal` | Defects Collection，Rule B（面定位式 Shrinkwrap）|
| 膠帶 | `Tape_1`, `Tape_2` | Cardboard_Box 子物件 |
| 算圖 | Cycles | **640×640**，RGBA，PNG |

---

## 真實參考資料（Val / Test 專用）

位於 `01_Assets/real_refs/0408/`：

| 類別 | 數量 | 用途 |
|------|------|------|
| clean_box | 60 張 | YOLO1 val(20) + test(80 中 clean 部分) |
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
| 01_orchestrator.py | **✅ 完成（500 張測試版）** |
| 02_blender_render.py | **✅ 完成（三 Pass，640×640）** |
| 03_watchdog.py | **✅ 完成（含 config 驗證、UTF-8 fix）** |
| 04_annotator_yolo1.py | **✅ 完成（無增強，備份至 images_ready/yolo1）** |
| 05_cropper_yolo2.py | **✅ 完成（findNonZero 跨面修復 + Sim-to-Real 增強 + 備份）** |
| 07_augment_test.py | **✅ 完成（視覺測試工具，增強參數待 YOLO fine-tune 後微調）** |
| Blender 算圖（50 張驗證）| **✅ 畫面品質確認通過** |
| Blender 算圖（500 張測試）| **⏳ 下一步執行** |
| Blender 算圖（5000 張正式）| **⏳ 待 500 張驗證通過後執行** |
| 06_build_dataset.py | **⏳ 待開發** |
| YOLO1 訓練 | **⏳ 待執行** |
| YOLO2 訓練 | **⏳ 待執行** |
| 即時推論腳本 | **⏳ 待開發** |

---

## 500 張測試切換設定

修改以下三個常數後直接執行 `python 03_watchdog.py`：

```python
# 01_orchestrator.py
TOTAL_IMAGES = 500
DISTRIBUTION = {"clean": 250, "stain_only": 100, "puncture_only": 100, "both": 50}

# 03_watchdog.py
TOTAL_TARGET = 500

# 05_cropper_yolo2.py
CLASS_LIMIT = 50
```

---

## 正式版 5000 張切換設定

```python
# 01_orchestrator.py
TOTAL_IMAGES = 5000
DISTRIBUTION = {"clean": 2000, "stain_only": 1000, "puncture_only": 1000, "both": 1000}

# 03_watchdog.py
TOTAL_TARGET    = 5000
TIMEOUT_SECONDS = 300

# 02_blender_render.py
scene.cycles.samples = 64   # 主圖；Mask Pass 固定為 8

# 05_cropper_yolo2.py
CLASS_LIMIT = 1000
```

---

## 硬體規格

| 項目 | 規格 | 可行性 |
|------|------|--------|
| GPU | NVIDIA RTX 4050（6GB VRAM）| — |
| YOLOv8n 訓練 | batch=16, 640px → ~3.5GB | ✅ 足夠 |
| Blender Cycles 算圖 | 640×640，64 samples | ✅ 可行 |
| 即時雙段 YOLO 推論 | <1.5GB VRAM | ✅ 輕鬆 |
