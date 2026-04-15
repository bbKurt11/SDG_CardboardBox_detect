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
│           ├── Roboflow_Ready/             # 134 張原始 Roboflow 匯出（含 hash 檔名，備用）
│           ├── Cardboard_project.yolov8 (1)/  # 最新 Roboflow 下載（含 labels，來源）
│           ├── labels/                     # 處理後 YOLO labels（class remap 版）
│           ├── labels_origin/              # Roboflow 原始 labels 備份（勿修改）
│           ├── clean_box/                  # 62 張  ← images/ + labels/ 已整理
│           ├── stain/                      # 24 張  ← images/ + labels/ 已整理
│           ├── puncture/                   # 20 張  ← images/ + labels/ 已整理
│           ├── both/                       # 8 張   ← images/ + labels/ 已整理
│           └── empty_background/           # 22 張  ← 備用（Hybrid Synthetic 實驗）
│
├── 02_Scripts/                             # 流水線腳本 (依序執行)
│   ├── 00_scene_health_check.py            # Blender 場景健檢，輸出 scene_spec.md / .json
│   ├── 01_orchestrator.py                  # 劇本生成器：輸出 JSON 到 06_Raw_Output/configs/
│   ├── 02_blender_render.py                # Blender 內部腳本：三 Pass 算圖 + Mask 輸出
│   ├── 03_watchdog.py                      # 外部守衛：驗證 configs → 啟動 Blender → 自動重啟
│   ├── 04_annotator_yolo1.py               # Box Mask → YOLO1 全圖 BBox labels + QA 視覺化（無增強）
│   ├── 05_cropper_yolo2.py                 # 裁切紙箱 ROI → 增強 → YOLO2 labels + QA 視覺化
│   ├── 06_build_dataset.py                 # (已部分取代) val/test 實拍圖現由內嵌腳本直接處理
│   ├── 07_augment_test.py                  # 影像增強視覺測試工具（比較原圖/YOLO1/YOLO2 效果）
│   ├── 08_train.py                         # 統一訓練腳本：--target yolo1|yolo2（RTX 4050 最佳化）
│   ├── 09_predict.py                       # 雙段即時推論：Webcam/圖片，YOLO1→ROI crop→YOLO2
│   ├── 10_qa_real_dataset.py               # 實拍 val/test 標注視覺化（人眼 QA）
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
│       ├── yolo1/                          # 04_annotator 輸出：合成訓練圖，綠框標紙箱
│       ├── yolo2/                          # 05_cropper 輸出：合成 ROI，藍框 Stain / 黃框 Puncture
│       ├── yolo1_real/val/ + test/         # 10_qa_real_dataset.py：實拍 YOLO1 val/test 標注 QA
│       └── yolo2_real/val/ + test/         # 10_qa_real_dataset.py：實拍 YOLO2 val/test 標注 QA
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
| **val** | 真實照片 | **40 張** | 20 張真實 clean + 20 張真實 defect（全為 class 0，讓模型學會帶瑕疵也要框紙箱）|
| **test** | 真實照片（全部）| **114 張** | clean_box(62) + stain(24) + puncture(20) + both(8)，全部放入 |

- Labels 格式：`0 cx cy w h`（class 0 = The Box，Stain/Puncture annotation 丟棄）
- Val/Test 真實照片來自 `01_Assets/real_refs/0408/`

---

### YOLO2 Dataset 分割（目標：最大化瑕疵偵測精度）

| Split | 來源 | 數量 | 說明 |
|-------|------|------|------|
| **train** | 合成 ROI | **3000 張** | 1000 stain + 1000 puncture + 1000 both，類別平衡 |
| **val** | 真實照片 ROI | **40 張** | 20 張真實 clean（空 label）+ 20 張真實 defect（class 0=Stain, class 1=Puncture）|
| **test** | 真實照片 ROI（全部）| **114 張** | 全部有紙箱的圖片，ROI crop 後放入 |

- Labels 格式：`0 cx cy w h`（Stain）/ `1 cx cy w h`（Puncture）
- Clean 圖 label 檔案為空（負樣本）
- ROI 裁切含 **5% padding** 防止瑕疵被切邊
- val/test 不套用 Sim-to-Real 增強（誠實反映真實場景表現）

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

### 08_train.py

統一訓練腳本，`--target yolo1|yolo2` 切換。

```bash
python 08_train.py --target yolo1          # YOLO1 訓練（預設 yolov8n, batch=32, epochs=300）
python 08_train.py --target yolo2          # YOLO2 訓練
python 08_train.py --target yolo1 --model yolov8s.pt   # 升級架構
python 08_train.py --target yolo1 --resume              # 斷點續訓
```

- 輸出到 `07_Models/yolo1/` 或 `07_Models/yolo2/`（`best.pt` / `last.pt`）
- `exist_ok=True`：同名 run 不報錯，直接覆蓋
- 自動開啟 `plots=True`（confusion matrix、PR curve、results.csv）

---

### 09_predict.py

雙段即時推論，鏡像 05_cropper_yolo2.py 的 5% padding ROI crop 邏輯。

```bash
python 09_predict.py                        # Webcam 即時（Q/ESC 退出，S 截圖）
python 09_predict.py --source path/img.jpg  # 單張圖片
python 09_predict.py --source path/folder/  # 資料夾批次
python 09_predict.py --no-yolo2             # 只看 YOLO1 紙箱偵測
```

Overlay 顏色：綠 = The Box（YOLO1）、藍 = Stain（YOLO2）、黃 = Puncture（YOLO2）

---

### 10_qa_real_dataset.py

為 `04_Dataset_YOLO1` 和 `05_Dataset_YOLO2` 的 val/test 實拍圖生成標注視覺化。

```bash
python 10_qa_real_dataset.py               # 全部（YOLO1+2, val+test）
python 10_qa_real_dataset.py --yolo 2      # 只看 YOLO2
python 10_qa_real_dataset.py --split val   # 只看 val
```

輸出到 `06_Raw_Output/qa_visualization/yolo1_real/` 和 `yolo2_real/`。

---

### 06_build_dataset.py（已部分取代）

原規劃為 train/val/test 整合腳本，現已由各處理腳本直接寫入對應資料夾。
保留備用，如需重新整合可參考其邏輯。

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
| clean_box | 62 張 | YOLO1 val(20) + test(all) / YOLO2 val(20) + test(all) |
| stain | 24 張 | YOLO1/2 val(20 中取部分) + test(all) |
| puncture | 20 張 | YOLO1/2 val(20 中取部分) + test(all) |
| both | 8 張 | YOLO1/2 val(20 中取部分) + test(all) |
| empty_background | 22 張 | 備用（Hybrid Synthetic / 負樣本強化實驗用）|

> 真實資料**全部用於 Val / Test，不混入 Train。**

---

## 目前進度（截至 2026-04-15）

### 流水線腳本

| 步驟 | 狀態 |
|------|------|
| 00_scene_health_check.py | **✅ 完成** |
| 01_orchestrator.py | **✅ 完成（500 張測試版）** |
| 02_blender_render.py | **✅ 完成（三 Pass，640×640）** |
| 03_watchdog.py | **✅ 完成（含 config 驗證、UTF-8 fix）** |
| 04_annotator_yolo1.py | **✅ 完成（無增強，備份至 images_ready/yolo1）** |
| 05_cropper_yolo2.py | **✅ 完成（findNonZero 跨面修復 + Sim-to-Real 增強 + 備份）** |
| 06_build_dataset.py | **⚠️ 已部分取代**（val/test 實拍圖已由內嵌腳本直接寫入，原腳本邏輯保留備用）|
| 07_augment_test.py | **✅ 完成（視覺測試工具，增強參數待 YOLO fine-tune 後微調）** |
| 08_train.py | **✅ 完成（統一訓練腳本，--target yolo1\|yolo2）** |
| 09_predict.py | **✅ 完成（雙段即時推論，Webcam / 圖片 / 資料夾）** |
| 10_qa_real_dataset.py | **✅ 完成（實拍 val/test QA 視覺化）** |

### 渲染 & 資料生成

| 步驟 | 狀態 |
|------|------|
| Blender 算圖（50 張驗證）| **✅ 畫面品質確認通過** |
| Blender 算圖（500 張測試）| **✅ 完成（501 張已存於 06_Raw_Output/images/）** |
| YOLO1 合成 train 標注 | **✅ 完成（501 張全圖 BBox）** |
| YOLO2 合成 train 裁切 + 增強 | **✅ 完成（197 張 ROI，147 有瑕疵 label，50 clean 空 label）** |
| Blender 算圖（5000 張正式）| **⏳ 待 500 張 smoke test 驗證通過後執行** |

### 實拍資料整理

| 步驟 | 狀態 |
|------|------|
| 實拍圖分類（5 類 × images/ + labels/）| **✅ 完成（136 張）** |
| Class remap（Roboflow 0↔2 → 統一格式）| **✅ 完成** |
| data.yaml（YOLO1 / YOLO2）| **✅ 完成** |
| YOLO1 val/test 填入 | **✅ 完成（val 40 張 / test 114 張）** |
| YOLO2 val/test 填入（ROI crop）| **✅ 完成（val 40 張 / test 114 張）** |
| 實拍 QA 視覺化（yolo1_real / yolo2_real）| **✅ 完成（308 張）** |

### 訓練 & 推論

| 步驟 | 狀態 |
|------|------|
| YOLO1 訓練 | **⏳ 下一步（`python 08_train.py --target yolo1`）** |
| YOLO2 訓練 | **⏳ 待 YOLO1 smoke test 通過後執行** |
| 增強參數微調（依 val mAP 回頭調整）| **⏳ 待訓練結果** |
| 飄浮模式 Dataset 實驗 | **⏳ 待 mAP 基準數字後評估** |
| 即時雙段推論測試（09_predict.py）| **⏳ 待模型權重就位** |
| Blender 算圖（5000 張正式）| **⏳ 待 smoke test 通過** |

---

## 當前 Dataset 實際數量（2026-04-15）

| Dataset | Split | 圖片 | Labels | 備註 |
|---------|-------|------|--------|------|
| YOLO1 | train | 501 | 501 | 合成全圖，class 0 = Box |
| YOLO1 | val | 40 | 40 | 20 clean + 20 defect（全 class 0）|
| YOLO1 | test | 114 | 114 | 全部實拍（全 class 0）|
| YOLO2 | train | 197 | 197 | 147 有瑕疵 / 50 clean（空 label）|
| YOLO2 | val | 40 | 40 | 20 clean 空 label + 20 defect ROI |
| YOLO2 | test | 114 | 114 | 62 clean 空 label + 52 defect ROI |

> **⚠️ YOLO2 train 197 張為 500 張 smoke test 結果，遠低於正式目標（3000 張）。**
> 正式訓練前須先跑 5000 張算圖並重跑 05_cropper_yolo2.py。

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

# 02_blender_render.py  ← samples 已在 500 張測試時升至 128，正式版維持
scene.cycles.samples = 128   # 主圖（GPU OptiX 加速後成本可接受）；Mask Pass 固定為 8

# 05_cropper_yolo2.py
CLASS_LIMIT = 1000
```

---

## YOLO 訓練指令備忘（升級 3）

```bash
# RTX 4050 6GB — YOLOv8n，batch=32，混合精度省 ~30% VRAM
yolo train model=yolov8n.pt data=data.yaml imgsz=640 batch=32 amp=True epochs=300

# 升級 4（待 500 張 smoke test 後視 mAP 決定是否切換）
# YOLOv8s：~3.8GB VRAM @batch=32，預期 +3-5% mAP，訓練時間 x2
yolo train model=yolov8s.pt data=data.yaml imgsz=640 batch=32 amp=True epochs=300
```

---

## 待驗證實驗：飄浮模式 Dataset（待 500 張 smoke test 後執行）

### 背景

目前 dataset 全為「落地模式」（紙箱放地面，相機俯視），但部署場景為**手持紙箱對鏡頭**。
實拍時紙箱六個面都會被拍到，訓練資料缺乏側面/底面視角可能造成 domain gap。

Nvidia Omniverse Replicator 的業界做法即為物件任意飄浮（不貼地）+ 全軸旋轉，
以強迫模型見到各種姿態。

### 執行前置條件

- [ ] 500 張 smoke test 跑完，YOLO1 mAP@50 有基準數字
- [ ] 研究文獻確認飄浮 vs 貼地對 YOLO 效能的具體影響（目前缺乏直接數據）
- [ ] 決定比例：建議先測 `FLOAT_RATIO = 0.40`（四成飄浮）

### 飄浮模式實作要點（已設計，待啟用）

```python
# 01_orchestrator.py 新增常數
FLOAT_RATIO = 0.40   # 0.0=全落地 / 1.0=全飄浮

# generate_config() 新增邏輯
is_floating = random.random() < FLOAT_RATIO

if is_floating:
    rot_x    = random.uniform(-math.pi, math.pi)   # 任意俯仰
    rot_y    = random.uniform(-math.pi, math.pi)   # 任意側滾
    z_offset = random.uniform(0.4, 1.2)            # 高度 0.4-1.2m（手持範圍）
    elevation = random.uniform(5, 85)              # 相機可接近水平
else:
    rot_x    = random.uniform(-math.radians(12), math.radians(12))  # 輕微傾斜
    rot_y    = random.uniform(-math.radians(12), math.radians(12))
    z_offset  = 0.0
    elevation = random.uniform(20, 80)             # 現有擴大範圍

# 新 box 欄位
"box": {
    ...,
    "rotation_x": rot_x,    # 新增
    "rotation_y": rot_y,    # 新增
    "z_offset":   z_offset  # 新增：0=貼地, >0=飄浮高度(m)
}
```

```python
# 02_blender_render.py 落地/飄浮邏輯
rot_x    = config["box"].get("rotation_x", 0.0)
rot_y    = config["box"].get("rotation_y", 0.0)
z_offset = config["box"].get("z_offset",   0.0)

box_copy.rotation_euler = (rot_x, rot_y, rot_z)
bpy.context.view_layer.update()

if z_offset > 0:
    box_copy.location.z = z_offset          # 飄浮：直接設高度
else:
    lowest_z = min([...bound_box...])
    box_copy.location.z -= lowest_z         # 落地：貼齊地面
```

### 方法論一致性評估

| 問題 | 評估 |
|------|------|
| 手持場景 → 飄浮訓練資料是否合理？| ✅ 部署場景即為手持（非地面），飄浮更貼近真實 |
| 背景問題（地面 HDRI vs 室內背景）| ⚠️ 飄浮時地面材質仍可見，需加入室內牆面 HDRI |
| YOLO1 學習混淆風險 | ⚠️ 若大量飄浮，「紙箱在地面」反而成少見情境，需保留落地比例 |
| GitHub demo 效果 | ✅ 手持展示時各面都能被偵測到 |

---

## 硬體規格

| 項目 | 規格 | 可行性 |
|------|------|--------|
| GPU | NVIDIA RTX 4050（6GB VRAM）| — |
| YOLOv8n 訓練 | batch=32, 640px, amp=True → ~3.5GB | ✅ 可提升至 batch=32 |
| Blender Cycles 算圖 | 640×640，128 samples，OptiX | ✅ GPU 加速後可行 |
| 即時雙段 YOLO 推論 | <1.5GB VRAM | ✅ 輕鬆 |

---

## 系統架構圖

### 1. 全流水線總覽

```
╔══════════════════════════════════════════════════════════════════════════════════╗
║                        CardboardBox_detect  全流水線                            ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║                                                                                  ║
║  ┌─────────────────────────────────────────────────────────────────────────┐    ║
║  │  PHASE 0 ── 場景健檢                                                     │    ║
║  │  00_scene_health_check.py  →  scene_spec.md / scene_spec.json           │    ║
║  │  確認 Blender 場景物件名稱、相機、地面、貼圖皆符合規格                    │    ║
║  └──────────────────────────────┬──────────────────────────────────────────┘    ║
║                                 │                                                ║
║                                 ▼                                                ║
║  ┌─────────────────────────────────────────────────────────────────────────┐    ║
║  │  PHASE 1 ── 劇本生成                                                     │    ║
║  │  01_orchestrator.py                                                      │    ║
║  │  輸出 500 / 5000 個 JSON 到 06_Raw_Output/configs/                       │    ║
║  │  每個 JSON 描述：box 位置、camera 視角、HDRI、地面材質、瑕疵 decal 規格  │    ║
║  └──────────────────────────────┬──────────────────────────────────────────┘    ║
║                                 │                                                ║
║                                 ▼                                                ║
║  ┌─────────────────────────────────────────────────────────────────────────┐    ║
║  │  PHASE 2 ── Blender 渲染（守衛啟動）                                     │    ║
║  │  03_watchdog.py  →  02_blender_render.py (Blender -b --python)          │    ║
║  │  每幀三個 Pass：主圖 / Box Mask / 瑕疵 Mask(s)                           │    ║
║  │  輸出到 06_Raw_Output/images/ + masks/                                   │    ║
║  └──────────────────────────────┬──────────────────────────────────────────┘    ║
║                                 │                                                ║
║                    ┌────────────┴────────────┐                                  ║
║                    ▼                         ▼                                   ║
║  ┌─────────────────────────┐   ┌─────────────────────────────────────────┐      ║
║  │  PHASE 3a ── YOLO1 標注  │   │  PHASE 3b ── YOLO2 裁切 + 增強         │      ║
║  │  04_annotator_yolo1.py  │   │  05_cropper_yolo2.py                    │      ║
║  │  Box Mask → BBox label  │   │  Box BBox → ROI crop → Sim-to-Real 增強 │      ║
║  │  無增強，直接複製        │   │  → 瑕疵 Mask → YOLO2 label             │      ║
║  └────────────┬────────────┘   └──────────────────┬──────────────────────┘      ║
║               │                                   │                              ║
║               ▼                                   ▼                              ║
║  ┌─────────────────────────┐   ┌─────────────────────────────────────────┐      ║
║  │  04_Dataset_YOLO1/      │   │  05_Dataset_YOLO2/                      │      ║
║  │  images/train/          │   │  images/train/  (增強後 ROI)            │      ║
║  │  labels/train/          │   │  labels/train/  (Stain cls0/Punct cls1) │      ║
║  └────────────┬────────────┘   └──────────────────┬──────────────────────┘      ║
║               │                                   │                              ║
║               └──────────────┬────────────────────┘                             ║
║                              ▼                                                   ║
║  ┌─────────────────────────────────────────────────────────────────────────┐    ║
║  │  PHASE 4 ── Dataset 整合（06_build_dataset.py ─ 待開發）                │    ║
║  │  加入 real_refs/0408/ 真實圖 → val / test split                         │    ║
║  │  對齊 YOLO1 / YOLO2 資料夾結構與 data.yaml                              │    ║
║  └──────────────────────────────┬──────────────────────────────────────────┘    ║
║                                 │                                                ║
║                    ┌────────────┴────────────┐                                  ║
║                    ▼                         ▼                                   ║
║  ┌─────────────────────────┐   ┌─────────────────────────────────────────┐      ║
║  │  PHASE 5a               │   │  PHASE 5b                               │      ║
║  │  YOLO1 訓練             │   │  YOLO2 訓練                             │      ║
║  │  YOLOv8n, 640×640       │   │  YOLOv8n, 640×640                      │      ║
║  │  class: The Box (0)     │   │  class: Stain(0), Puncture(1)           │      ║
║  │  → 07_Models/yolo1/     │   │  → 07_Models/yolo2/                    │      ║
║  └────────────┬────────────┘   └──────────────────┬──────────────────────┘      ║
║               │                                   │                              ║
║               └──────────────┬────────────────────┘                             ║
║                              ▼                                                   ║
║  ┌─────────────────────────────────────────────────────────────────────────┐    ║
║  │  PHASE 6 ── 即時雙段推論（即時推論腳本 ─ 待開發）                       │    ║
║  │  Webcam → YOLO1 偵測紙箱 → Crop ROI → YOLO2 偵測瑕疵 → 疊框輸出       │    ║
║  └─────────────────────────────────────────────────────────────────────────┘    ║
║                                                                                  ║
╚══════════════════════════════════════════════════════════════════════════════════╝
```

---

### 2. Blender 渲染詳細資料流

```
01_Assets/                          03_Blender_Project/
├── HDRIs/          ───────┐        └── *.blend
├── Ground/ (PBR)  ───────┤                │
├── decals/defects/ ──────┤                │  02_blender_render.py
│   ├── Stain/      ──────┼────────────────┤  (Blender -b --python)
│   ├── Puncture/   ──────┤                │
│   └── ...         ──────┘                │
                                           │
06_Raw_Output/configs/{frame_id}.json ─────┘
(由 01_orchestrator.py 生成的場景劇本)
         │
         │  每幀執行三個 Render Pass
         │
         ├── PASS 1 (samples=64, Denoising ON)
         │    └── 06_Raw_Output/images/{frame_id}.png          ← 主圖 640×640 RGBA
         │
         ├── PASS 2 (samples=8, Denoising OFF)
         │    └── 06_Raw_Output/masks/{frame_id}_mask_0_The_Box.png   ← 紙箱白色 Emission Mask
         │
         └── PASS 3 (samples=8, Denoising OFF) ← 僅 stain/puncture/both 幀執行
              ├── 06_Raw_Output/masks/{frame_id}_mask_1_Stain.png
              └── 06_Raw_Output/masks/{frame_id}_mask_2_Puncture.png
```

---

### 3. 標注流水線詳細資料流

```
                    06_Raw_Output/
                    ├── images/{frame_id}.png
                    └── masks/
                        ├── {frame_id}_mask_0_The_Box.png
                        ├── {frame_id}_mask_1_Stain.png     (若有)
                        └── {frame_id}_mask_2_Puncture.png  (若有)
                               │
          ┌────────────────────┴────────────────────┐
          │                                         │
          ▼  04_annotator_yolo1.py                  ▼  05_cropper_yolo2.py
          │                                         │
          │  Box Mask → findContours                │  Box Mask → BBox (+ 5% padding)
          │  → BBox 正規化 → YOLO格式              │  → 裁切 ROI 640×640
          │                                         │
          │  【無增強，直接複製】                   │  缺陷 Mask 處理：
          │                                         │  ├── threshold: Stain=8, Puncture=25
          │                                         │  ├── MORPH_CLOSE 5×5（連接碎片）
          │                                         │  ├── findNonZero → boundingRect
          │                                         │  └── 濾除雜訊 (面積<60px / 邊長<6px)
          │                                         │
          ├── 備份                                  ├── 備份（未增強）
          │   06_Raw_Output/images_ready/yolo1/     │   06_Raw_Output/images_ready/yolo2/
          │                                         │
          ├── 訓練圖                                ├── augment_yolo2() 增強：
          │   04_Dataset_YOLO1/images/train/        │   ├── 冷色偏移 (R-6, B+10)
          │                                         │   ├── 對比壓縮 (×0.90 + 13)
          ├── 訓練標注                              │   ├── GaussianBlur ksize=3
          │   04_Dataset_YOLO1/labels/train/        │   ├── JPEG quality=72
          │   格式: 0 cx cy w h                     │   └── Gaussian noise std=4
          │                                         │
          └── QA 視覺化                             ├── 訓練圖（增強後）
              06_Raw_Output/qa_visualization/yolo1/ │   05_Dataset_YOLO2/images/train/
              綠框 = The Box                        │
                                                    ├── 訓練標注
                                                    │   05_Dataset_YOLO2/labels/train/
                                                    │   格式: 0 cx cy w h (Stain)
                                                    │         1 cx cy w h (Puncture)
                                                    │
                                                    └── QA 視覺化
                                                        06_Raw_Output/qa_visualization/yolo2/
                                                        藍框=Stain / 黃框=Puncture
```

---

### 4. Dataset 分割規劃（含真實資料整合）

```
                    合成資料來源                           真實資料來源
              04_Dataset_YOLO1/train/             01_Assets/real_refs/0408/
              (500 張測試 / 5000 張正式)           ├── clean_box/  (60 張)
              ├── clean        250 / 2000          ├── stain/      (24 張)
              ├── stain_only   100 / 1000          ├── puncture/   (20 張)
              ├── puncture_only 100 / 1000         └── both/       ( 8 張)
              └── both          50 / 1000
                      │                                    │
                      └──────────────┬─────────────────────┘
                                     │  06_build_dataset.py (待開發)
                                     │
              ┌──────────────────────┼──────────────────────┐
              │                      │                      │
              ▼                      ▼                      ▼
        ┌───────────┐          ┌───────────┐          ┌───────────┐
        │  YOLO1    │          │  YOLO1    │          │  YOLO1    │
        │  train    │          │  val      │          │  test     │
        │  合成全類  │          │  真實 20  │          │  真實 100 │
        │  3000 張  │          │  合成 10  │          │  clean 80 │
        └───────────┘          └───────────┘          │  defect 20│
                                                       └───────────┘

              ┌──────────────────────┼──────────────────────┐
              │                      │                      │
              ▼                      ▼                      ▼
        ┌───────────┐          ┌───────────┐          ┌───────────┐
        │  YOLO2    │          │  YOLO2    │          │  YOLO2    │
        │  train    │          │  val      │          │  test     │
        │  合成 ROI  │          │  真實 10  │          │  真實 80  │
        │  3000 張  │          │  合成 20  │          │  clean 40 │
        │  類別平衡  │          │  clean 限定│          │  defect 40│
        └───────────┘          └───────────┘          └───────────┘

  注意：真實資料全部用於 val / test，絕對不混入 train。
```

---

### 5. 即時雙段推論架構（目標狀態）

```
  Acer Nitro AN515 Webcam (720p, H.264)
          │
          │  frame (1280×720 or 640×480)
          ▼
  ┌──────────────────────────────────┐
  │  PRE-PROCESS                     │
  │  resize → 640×640                │
  └──────────────────┬───────────────┘
                     │
                     ▼
  ┌──────────────────────────────────┐
  │  YOLO1  (YOLOv8n)               │
  │  07_Models/yolo1/best.pt         │
  │  Input:  640×640 全幀            │
  │  Output: BBox [x1,y1,x2,y2]     │
  │          class 0 = The Box       │
  └──────────────────┬───────────────┘
                     │  BBox (含 5% padding)
                     ▼
  ┌──────────────────────────────────┐
  │  CROP PROGRAM                    │
  │  裁切紙箱 ROI → resize 640×640  │
  │  （與訓練時 05_cropper 邏輯鏡像）│
  └──────────────────┬───────────────┘
                     │
                     ▼
  ┌──────────────────────────────────┐
  │  YOLO2  (YOLOv8n)               │
  │  07_Models/yolo2/best.pt         │
  │  Input:  640×640 ROI             │
  │  Output: BBox list               │
  │          class 0 = Stain         │
  │          class 1 = Puncture      │
  └──────────────────┬───────────────┘
                     │  BBox 座標反投影回全幀
                     ▼
  ┌──────────────────────────────────┐
  │  OVERLAY RENDER                  │
  │  綠框 = The Box  (YOLO1)         │
  │  藍框 = Stain    (YOLO2)         │
  │  黃框 = Puncture (YOLO2)         │
  └──────────────────────────────────┘
          │
          ▼
    螢幕即時顯示（目標 ≥15 FPS）
```

---

### 6. 目錄依賴關係圖

```
  01_Assets/          02_Scripts/              06_Raw_Output/         Datasets/
  ──────────          ───────────              ──────────────         ─────────
  HDRIs/ ──────────► 02_blender_render.py ──► images/      ──►──┐
  Ground/ ─────────►    (via Blender)       ► masks/        ──►──┤
  decals/ ─────────►                                             │
  real_refs/ ─────────────────────────────────────────────────►──┼──► 06_build_dataset.py
                     01_orchestrator.py  ──► configs/       ──►──┤       │
                     03_watchdog.py ────►    (劇本 JSON)         │       ▼
                     04_annotator_yolo1.py ◄─ images/ + masks/ ──┘  04_Dataset_YOLO1/
                          │                                     ──►  05_Dataset_YOLO2/
                          └──► images_ready/yolo1/                        │
                               04_Dataset_YOLO1/                          ▼
                               qa_visualization/yolo1/              07_Models/
                                                                    yolo1/best.pt
                     05_cropper_yolo2.py ◄── images/ + masks/      yolo2/best.pt
                          │
                          └──► images_ready/yolo2/
                               05_Dataset_YOLO2/
                               qa_visualization/yolo2/
```
