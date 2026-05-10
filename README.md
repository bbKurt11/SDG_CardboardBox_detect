# CardboardBox Defect Detection

> 用 Synthetic Data Generation 解決製造業瑕疵偵測的真實標註稀缺問題
> Two-Stage YOLO（紙箱定位 → 瑕疵分類）｜ Sim-to-Real Transfer ｜ Negative Anchor

---

## TL;DR

- **問題**：紙箱瑕疵偵測，真實標註資料稀缺（手上只有 44 張）
- **方法**：Blender 合成 4000 張 ROI + 44 張真實圖混合訓練（**1.1% 真實佔比**，對齊 NVIDIA SDG 基準）
- **結果**：mAP50 = **0.89**，瑕疵命中 **93%**，乾淨紙箱誤報 **0%**
- **核心發現**：合成資料的價值不是「從零到一」，是**把 50 張原型推向部署級**

| 對比 | 純實拍 (44 張) | + 4000 合成 | 增益 |
|------|---------------|-------------|------|
| Val mAP50 | 0.69 | **0.89** | +0.20 |
| 瑕疵總命中 | 71% | **93%** | +22 pp |
| 乾淨紙箱誤報 | 23% | **0%** | −23 pp |
| Stain 召回 | 40% | **80%** | ×2 |

![SDG Value](08_records/charts/figures/H3_sdg_value.png)

---

## 四大非顯而易見的工程發現

### Finding 1：Real Negative Anchor 是 Hybrid 成敗關鍵（不是正例多寡）

業界 SDG 教學普遍只講「合成 + 少量真實 fine-tune」，沒講清楚**負例的關鍵性**：

| 設定 | Train 組成 | Clean 紙箱誤報 |
|------|-----------|--------------|
| Hybrid v1（失敗）| 4000 合成 + 12 真實正例 | **76%** ❌ |
| **Hybrid v2 🏆** | 4000 合成 + 12 正例 + **20 真實 clean negative anchor** | **0%** ✅ |

**差別只有 20 張真實 clean ROI，效果從「不可部署」到「生產級」**。
加正例不加負例會讓 decision threshold 崩潰，模型把任何紙板紋理（印刷字、摺痕）都當瑕疵。

![Anchor Decides Hybrid](08_records/charts/figures/H1_anchor_decides_hybrid.png)

### Finding 2：P001 Epoch-Early Lock — 訓練分布形狀比資料量更重要

我發現 Ultralytics YOLOv8 的 fitness 公式（`0.1×mAP50 + 0.9×mAP50-95`）+ 小 val 集（30 張）+ patience 邏輯三者疊加會把 `best.pt` 鎖死在 epoch 1-2，部署用戶會以為自己的模型在工作但其實是 COCO pretrained。

| 規模 | 無 HN 空背景 | + 22 HN 空背景 |
|------|------------|---------------|
| 500 張 train | best=epoch 1 🔒 | best=epoch 30 ✅ |
| 6427 張 train | best=epoch 2 🔒 | **best=epoch 10 ✅** |

**規模 13× 解不了；22 張 HN（0.34%）卻能解** — 訓練分布形狀比體積更重要。

![P001 2x2 Ablation](08_records/charts/figures/H2_p001_2x2.png)
![YOLO1 Test Results](08_records/charts/figures/Y1_yolo1_test_results.png)

### Finding 3：雙層 Augmentation 會打壞細微特徵

當 pipeline 自己有 Sim-to-Real 增強（冷色 / blur / JPEG / noise），**還疊上 Ultralytics 預設 aug**（mosaic, hsv, erasing, randaugment），對小特徵（如 Puncture 圓形破口）是過度擾動：

| Aug 配置 | Val Puncture mAP50 | 倍增 |
|---------|-------------------|------|
| 雙層全開（baseline）| 0.10 | 1.0× |
| 關掉 pipeline aug（noaug） | 0.385 | 3.8× |
| **關掉 Ultralytics aug（noultaug）** | **0.76** | **7.6×** |

多數 SDG 教學忽略此細節，但決定能否擺脫純合成的 val 過擬合。

![Double Aug 2x2](08_records/charts/figures/G3_double_aug_2x2.png)

### Finding 4：Sim-to-Real Gap 不均勻 — 特徵顯著性決定 SDG 效益

同樣是純合成訓練，**任務間** 與 **任務內** 都呈現巨大落差：

| 對象 | 純合成表現 | 解讀 |
|------|-----------|------|
| YOLO1（紙箱定位）| mAP50 ≈ 0.95+，test recall 94% | 大尺度幾何 + 平面紋理，shader 與真實差距小 |
| YOLO2 / Puncture（圓形深色破口）| 100% hit | 邊緣銳利、特徵集中，shader 容易表達 |
| YOLO2 / Stain（半透明漸層色塊）| 純真實 40%、純合成 0%、hybrid 80% | 細微反光與漸層難以被 PBR shader 模擬 |

「合成資料夠不夠用」這個問題沒有單一答案，要看特徵類型對 shader 的可表達性。
**工程啟示**：新專案先盤點瑕疵特徵類型，再決定純合成 / hybrid / fine-tune 的資料策略。

![Cross-Task SDG](08_records/charts/figures/Y2_cross_task_sdg.png)

---

## 5 組 Apple-to-Apple Ablation（共同 40 張 test）

40 張交集（5 stain + 5 punct + 4 both + 26 clean），所有實驗皆未見過，公平對比：

| 實驗 | Train 組成 | Defect Hit | Clean FP | 評價 |
|------|-----------|-----------|----------|------|
| realonly_fair | 0 合成 + 44 真實 | 71% | 23% | 原型可用、FP 偏高 |
| noaug | 4000 合成（無 cropper aug）| 0% | 0% | 雙層 aug 讓 val 過擬合 |
| **noultaug** | 4000 合成（無 ult aug）| **86%** | 8% | ✅ **純合成最佳基線** |
| hybrid v1 | 4000 + 12 正例 | 100% | 62% | ❌ FP 爆炸假象 |
| **hybrid_v2** 🏆 | 4000 + 12 正 + 20 anchor | **93%** | **0%** | ✅ **唯一可部署** |

![5-way Apple-to-Apple](08_records/charts/figures/G1_yolo2_apple_to_apple.png)

> **Caveat — Confusion matrix vs 部署 conf**：Ultralytics 訓練時生成的 confusion matrix 預設使用 conf ≈ 0.001（保留所有低分預測）以同時計算 PR/F1 曲線；該圖顯示的 background→Puncture 比率不等於實際部署誤報率。本表「Clean FP」欄是 `10_predict_yolo2.py --conf 0.40` 在 40 張 test 集的實證結果。

### 訓練動態與 Confusion Matrix

![Loss Curves](08_records/charts/figures/C1_loss_curves.png)
![Confusion Matrix - Pure Baselines](08_records/charts/figures/CM1a_pure_baselines.png)
![Confusion Matrix - Hybrid Anchor Effect](08_records/charts/figures/CM1b_hybrid_anchor_effect.png)

---

## 🏗️ 推論架構

```
Webcam frame (640×480)
    │
    ▼
YOLO1（production_v2_HN/best.pt） ── 框出紙箱 BBox（class 0, conf≥0.50）
    │
    ▼  tight crop（0% padding）+ resize 640×640
YOLO2（production_v1_hybrid_v2/best.pt） ── 偵測 Stain / Puncture（conf≥0.40）
    │
    ▼
Overlay：綠 = The Box，藍 = Stain，黃 = Puncture
```

**關鍵設計：訓練 ROI 與推論 ROI 嚴格鏡像**（無 padding、相同 resize），避免 train/inference domain gap。

---

## 🛠️ Quickstart

### 環境
- Python 3.11 / Windows 11
- NVIDIA RTX 4050 Laptop（6GB VRAM）/ CUDA 12.1
- Blender 4.x / Ultralytics 8.4.38

### 跑一輪完整 pipeline

```powershell
# 1. Activate venv
.\venv\Scripts\Activate.ps1
cd 02_Scripts

# 2. 產生合成資料（5900 張 Blender 渲染，~6 小時）
python 03_render_operator.py

# 3. 產 YOLO1 / YOLO2 train labels
python 04_annotator_yolo1.py
python 05_cropper_yolo2.py

# 4. 訓練（YOLO1: ~30 分鐘 / YOLO2: ~10 分鐘）
python 08_train.py --target yolo1 --patience 20
python 08_train.py --target yolo2 --patience 20 --no-yolo-aug

# 5. Webcam 即時 demo
python 11_realtime_demo.py
```

### 直接用最佳 weights demo

```powershell
python 11_realtime_demo.py
# 自動載入：
#   YOLO1 = production_v2_HN/best.pt（94% test recall）
#   YOLO2 = production_v1_hybrid_v2/best.pt（93% defect hit, 0% FP）
# 按 Q 退出、S 截圖
```

---

## 📂 Repo 結構

```
CardboardBox_detect/
├── 01_Assets/              # PBR 地面 / HDRI / decal / 真實參考照片
├── 02_Scripts/             # Pipeline 與訓練 / 推論腳本（00~12）
├── 03_Blender_Project/     # Blender 主場景（不入版控）
├── 04_Dataset_YOLO1/       # 紙箱偵測資料集（按實驗版本化）
├── 05_Dataset_YOLO2/       # 瑕疵偵測資料集（按實驗版本化）
├── 06_Raw_Output/          # Blender 渲染原始輸出 + QA / predict 結果
├── 07_Models/              # 訓練完成的權重（按實驗版本化）
└── 08_records/             # 圖表 / 紀錄
    └── charts/             # 對外圖表（data.py + scripts + figures）
```

完整專案說明見 [PROJECT_NOTES.md](PROJECT_NOTES.md)（10 組實驗完整 ablation + P001~P014 工程踩雷紀錄）。

---

## 🔬 與 NVIDIA SDG 方法論對照

| 維度 | NVIDIA 官方研究 | 本專案 |
|------|----------------|--------|
| 合成資料 | 1500 張 | 4000 張 |
| 真實資料 | 50 張 | 44 張 |
| 真實佔比 | 3.3% | 1.1% |
| 方法 | 兩階段 fine-tune（pretrain → freeze + low-LR FT）| Single-stage hybrid + fine-tune 對照 |
| 結論 | 純 50 真實失敗，合成預訓練救命 | 純 44 真實有限可用（mAP50=0.69），合成 + anchor 達部署級（0.89）|

獨立復現 NVIDIA 方法論，並補上「real negative anchor 比正例更關鍵」這個次級發現。

---

## ⚠️ Limitations（誠實列表）

| # | 限制 | 影響 |
|---|------|------|
| L1 | Val 集只有 30 張，統計不穩定 | mAP 對單張表現敏感 |
| L2 | 不同實驗 test 集大小不一致（72/84/40）| 已用 40 張交集做 apple-to-apple 緩解 |
| L3 | 沒做 multiple seeds 平均 | hybrid_v2 vs noultaug 差距無 confidence interval |
| L4 | 缺乏統計顯著性檢定（無 p-value）| 結論為 point estimate |
| L5 | 沒跨相機 / 跨紙箱 domain 驗證 | 換 webcam 表現未知 |
| L6 | 單一架構（YOLOv8n），未測 v8s/v8m | 結論可能對小模型敏感 |
| L7 | Two-stage fine-tune 的 lr0 被 `optimizer=auto` 覆蓋（P014）| Sequential FT 結論需保留誤差空間 |
| L8 | Augmentation 參數憑直覺，未做 sweep | 0.89 可能還能更高 |

---

## 🛠️ Tech Stack

| 類別 | 工具 |
|------|------|
| 3D 渲染 | Blender 4.x（Cycles, OptiX）|
| 場景隨機化 | 自製 orchestrator + render operator |
| Domain Randomization | HDRI（20 個）+ PBR 地面（29 種）+ Decal 隨機投影 |
| Sim-to-Real Aug | OpenCV（冷色偏移 + 對比 + blur + JPEG + noise）|
| 模型 | YOLOv8n（Ultralytics 8.4.38）|
| 部署 | OpenCV webcam + 雙模型實時推論 |

---

## 📝 Citations / 參考

- [NVIDIA Omniverse Replicator](https://developer.nvidia.com/omniverse/replicator)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Tobin et al., "Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World", IROS 2017

---

## 🤝 作者

**bbKurt11** — 紙箱瑕疵偵測 Sim-to-Real 個人研究專案（2026）

此專案展示從合成資料生成 → Domain Randomization → Sim-to-Real Transfer 的完整工程流水線，
並在 9 組 YOLO2 ablation × 4 組 YOLO1 ablation 的嚴謹對照下得出四個非顯而易見的工程發現。

---

## ✍️ AI 工具使用聲明

本專案使用 AI coding assistant 作為研究助理，協助處理：腳本重構、log 分析、實驗結果整理、
README/圖表撰寫。**所有實驗設計、ablation 策略、P001~P014 問題診斷與工程結論皆為作者本人主導**，
AI 僅為加速文件化與程式碼樣板的工具。研究脈絡、決策依據與結論詮釋的責任完全在作者。
