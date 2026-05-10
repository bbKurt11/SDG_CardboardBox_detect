# Chart Data Brief — for re-rendering as editable charts

> **目的**：把 `08_records/charts/figures/` 下每張圖的「資料 + 視覺規格」用 AI 可解析的形式寫一次。
> 拿這份文件丟進任何能畫圖的 AI 工具（Claude Design / Excel / Sheets / Figma plugins…），
> 就能產出可編輯的版本，使用者再自己排版。
>
> **每張圖的 7 件事都會列**：
> 1. 圖 ID
> 2. 圖類型（bar / grouped bar / heatmap / line / paired bar）
> 3. 標題（英文，畫進圖）
> 4. 副標（英文，1–2 句，畫進圖）
> 5. 資料表（markdown table，AI 可直接讀）
> 6. 配色（hex + 語意）
> 7. 主註解 / 箭頭 / footnote

---

## 0. 全域配色 / 用語

| 語意 | Hex | 用在哪 |
|------|-----|--------|
| 純真實基線 | `#888888`（灰）| Real-Only / realonly_fair |
| 純合成 | `#1f77b4`（藍）| noultaug / noaug |
| 純合成（淺）| `#5fa4d4` | noultaug 區別於 noaug |
| Hybrid 失敗 | `#d62728`（紅）| hybrid_v1（無 anchor） |
| Hybrid 成功 | `#2ca02c`（綠）| hybrid_v2（+anchor）|
| HN（解 P001）| `#ff7f0e`（橘）| YOLO1 +HN 系列 |
| Locked / 警示 | `#d62728`（紅）|
| Unlocked / 成功 | `#2ca02c`（綠）|
| Defect Hit | `#2ca02c`（綠）|
| Clean FP | `#d62728`（紅）|

**字級基準（16:9 圖）**：title 18pt bold｜subtitle 12pt italic｜axis label 13pt｜tick 12pt｜bar 數字 12pt bold｜footnote 11.5pt italic。

**術語**：
- **HN** = Hard Negative，22 張真實空背景照（無紙箱），用於 YOLO1 train，empty label。
- **Anchor** = Real Clean Anchor，20 張真實乾淨紙箱 ROI（已 crop、無瑕疵），用於 YOLO2 train，empty label。
- **P001** = best.pt epoch-1 鎖死現象（COCO pretrain leakage + 小 val 集 + Ultralytics fitness 公式 → best.pt 卡在第 1–2 epoch）。
- **40-image apple-to-apple test** = 14 defect（5 stain + 5 punct + 4 both）+ 26 clean，5 組實驗共同測試集。
- **Conf threshold**：所有 test 數字使用 conf=0.35（Y1）/ 0.40（其他），val confusion matrix 由 Ultralytics 在 conf=0.001 內部計算。

---

## C1 — YOLO2 訓練動態

- **類型**：line chart × 4 panels（2×2 grid）
- **Title**：`YOLO2 Training Dynamics: Stable Train Loss, Oscillating Val Metrics`
- **Subtitle**：
  ```
  Train box loss decreases monotonically across all three experiments.
  Val box loss and val mAP50 oscillate sharply — an artifact of the small 30-image val set
  (L1 limitation), not genuine training instability.
  ```
- **Footnote**：`Val set = 30 real images. Sharp mAP50 swings are statistical noise from small N, not a sign of overfitting or instability in training.`

**4 個 panel**：
1. Train Box Loss
2. Val Box Loss
3. Val mAP50（y 軸 0–1）
4. Val mAP50-95（y 軸 0–1）

**3 條曲線（每 panel 共用顏色與 legend）**：

| Series | Color | 來源 results.csv |
|--------|-------|------------------|
| hybrid_v2 | `#2ca02c` 綠 | `07_Models/production_v1_hybrid_v2/yolo2/results.csv` |
| realonly_fair | `#888888` 灰 | `07_Models/production_v1_realonly_fair/yolo2/results.csv` |
| noultaug | `#1f77b4` 藍 | `07_Models/production_v1_noultaug/yolo2/results.csv` |

> **資料量**：3 個 CSV 各約 100–170 epochs。X = epoch（int），Y = `train/box_loss`、`val/box_loss`、`metrics/mAP50(B)`、`metrics/mAP50-95(B)`。
> 若不想嵌入長序列，給 AI 看趨勢就好：train loss 從 ~2.3 單調降到 ~0.7；val loss / mAP 在後期高頻震盪（30 張 val 太小）。

---

## CM1a — YOLO2 Confusion Matrices: Pure Baselines

- **類型**：3 並排 confusion matrix heatmap（3×3：Stain / Puncture / background）
- **Title**：`YOLO2 Confusion Matrices — Pure Baselines`
- **Subtitle**：
  ```
  Diagonal = per-class recall.  Off-diagonal background row = false negative rate.
  Background column = false positive rate (at conf=0.001; deployment conf is 0.30–0.50).
  ```
- **Footnote**：`Ultralytics computes confusion matrices at conf=0.001 to generate full PR/F1 curves. Refer to apple-to-apple 40-image test (G1) for FP at deployment threshold (0.40).`

**Panel 標題色 = 該實驗 EXP_COLOR**：

| Panel | 標題（兩行）| 顏色 |
|-------|------------|------|
| 1 | `Real-Only`<br>`(0 syn + 44 real, aug ON)` | `#888888` |
| 2 | `Pure-Syn noaug`<br>`(4000 syn, no cropper aug)` | `#1f77b4` |
| 3 | `Pure-Syn noultaug`<br>`(4000 syn, no ult aug)` | `#5fa4d4` |

**3×3 矩陣值（Predicted × True，Ultralytics 0–1 normalized，conf=0.001）**：

### Real-Only（realonly_fair）
| Pred ↓ \ True → | Stain | Puncture | background |
|---|---|---|---|
| Stain | **0.60** | 0.00 | 0.75 |
| Puncture | 0.00 | **0.75** | 0.25 |
| background | 0.40 | 0.25 | — |

### Pure-Syn noaug（production_v1_noaug）
| Pred ↓ \ True → | Stain | Puncture | background |
|---|---|---|---|
| Stain | **0.00** | 0.00 | 0.00 |
| Puncture | 0.00 | **0.06** | 0.00 |
| background | 1.00 | 0.94 | — |

### Pure-Syn noultaug（production_v1_noultaug）
| Pred ↓ \ True → | Stain | Puncture | background |
|---|---|---|---|
| Stain | **0.30** | 0.00 | 0.42 |
| Puncture | 0.10 | **0.69** | 0.58 |
| background | 0.60 | 0.31 | — |

> Heatmap 顏色：白 (0) → 深藍 (1)，Blues colormap。對角線越深 = recall 越高。
> 真實圖檔位置：`07_Models/<exp>/yolo2/confusion_matrix_normalized.png`

---

## CM1b — YOLO2 Confusion Matrices: Hybrid

- **類型**：2 並排 heatmap，中間有 `+20 real clean ROIs (anchor) ─▶` 的紅色強調框
- **Title**：`YOLO2 Confusion Matrices — Hybrid: No Anchor vs +20 Anchor`
- **Subtitle**：
  ```
  Same base training (4000 synthetic + 12 real positives).
  Adding 20 real clean ROIs as anchor suppresses background→defect FP and sharpens
  diagonal recall across both classes.
  ```
- **Footnote**：`Anchor (YOLO2) = 20 real clean cardboard ROIs (cropped, defect-free). Teaches YOLO2 that real cardboard texture is not a defect.`

| Panel | 標題（兩行）| 顏色 |
|-------|------------|------|
| 1（左）| `Hybrid v1 — No Anchor`<br>`(4000 syn + 12 real, no anchor)` | `#d62728` 紅 |
| 2（右）| `Hybrid v2 — With Anchor`<br>`(4000 syn + 24 real + 20 anchor)` | `#2ca02c` 綠 |

### Hybrid v1（production_v1_hybrid，無 anchor）
| Pred ↓ \ True → | Stain | Puncture | background |
|---|---|---|---|
| Stain | **0.20** | 0.00 | 0.16 |
| Puncture | 0.00 | **0.94** | 0.84 |
| background | 0.80 | 0.06 | — |

### Hybrid v2（production_v1_hybrid_v2，+anchor）
| Pred ↓ \ True → | Stain | Puncture | background |
|---|---|---|---|
| Stain | **0.80** | 0.00 | 0.20 |
| Puncture | 0.00 | **0.87** | 0.80 |
| background | 0.20 | 0.12 | — |

**中間裝飾**：紅框白底圓角，文字 `+20 real\nclean ROIs\n(anchor)\n━━▶`，黑紅描邊 lw=2.2。

---

## G1 — YOLO2 5 組 Apple-to-Apple 總表（既有圖）

- **類型**：grouped bar，3 panel（Defect Hit / Clean FP / val mAP50）× 5 group
- **Title**：`YOLO2 — 5 Experiments on the Same 40-Image Test`
- **Subtitle**：5 組實驗在共同 40 張 test 集（14 defect + 26 clean）上的對比；val mAP50 取 best.pt epoch。

**5 組 × 3 指標**：

| Experiment | Defect Hit (n/14) | Defect Hit % | Clean FP (n/26) | Clean FP % | val mAP50 |
|---|---|---|---|---|---|
| Real-Only (44 real) | 10/14 | 71.4% | 6/26 | 23.1% | 0.69 |
| Pure-Syn noaug | 0/14 | 0.0% | 0/26 | 0.0% | 0.38 |
| Pure-Syn noultaug | 12/14 | 85.7% | 2/26 | 7.7% | 0.21 |
| Hybrid v1 (no anchor) | 14/14 | 100.0% | 16/26 | 61.5% | 0.06 |
| **Hybrid v2 (+anchor)** | 13/14 | 92.9% | 0/26 | 0.0% | **0.89** |

**配色（每組統一）**：Real-Only 灰｜noaug 藍｜noultaug 淺藍｜hybrid_v1 紅｜hybrid_v2 綠。

**強調**：hybrid_v2 在 Defect Hit 與 Clean FP 兩面同時最佳；val mAP50 = 0.89 為全表最高。

---

## G2 — YOLO1 4 組訓練曲線（P001 鎖死 vs 解鎖）

- **類型**：line chart × 2 panels（Fitness / Val mAP50）
- **Title**：`YOLO1 Training Curves: Dashed = No HN (Locked), Solid = +HN (Unlocked)`
- **Subtitle**：
  ```
  Locked runs (dashed): best.pt jumps to epoch 1–2 from COCO pretrain leakage,
  training progress is invisible to the checkpoint.
  HN runs (solid): best.pt correctly reflects genuine training gains at epoch 10–30.
  ```
- **Footnote**：`HN (YOLO1) = 22 real empty-background photos (no cardboard in frame). Trains YOLO1 to suppress detections in cardboard-free scenes.`

**X 軸**：Epoch（0–80+）｜**Y 軸 panel 1**：Fitness = 0.1·mAP50 + 0.9·mAP50-95｜**Y 軸 panel 2**：Val mAP50（0–1）

**4 條曲線**：

| Run | Color | Linestyle | Best epoch | results.csv |
|-----|-------|-----------|-----------|-------------|
| v1 500 (no HN) | `#d62728`（locked 紅）| `--` 虛線 | ep1 🔒 | `07_Models/smoke_test_v1_500SDG/yolo1/results.csv` |
| v2 500 +HN | `#ff7f0e`（HN 橘）| `-` 實線 | ep30 ✅ | `07_Models/smoke_test_v2_HN/yolo1/results.csv` |
| v1 5000 (no HN) | `#a02020`（深紅）| `--` 虛線 | ep2 🔒 | `07_Models/production_v1_5000/yolo1/results.csv` |
| v2 5000 +HN | `#2ca02c`（unlocked 綠）| `-` 實線 | ep10 ✅ | `07_Models/production_v2_HN/yolo1/results.csv` |

**Annotation**：每條線在 best.pt epoch 處放圓點（同色），加 `best@ep{N}` 標籤。所有標籤朝下放，並以 (close-x, mid-y) / (far-x, deep-y) 兩維錯開避免重疊。

---

## G3 — YOLO2 雙層 Augmentation 2×2 Ablation

- **類型**：2×2 heatmap with arrow annotations
- **Title**：`Double Augmentation Damages Fine Features in YOLO2 Training`
- **Subtitle**：
  ```
  Val Puncture mAP50 across the 2×2 augmentation ablation.
  Stacking both pipeline Sim-to-Real aug and Ultralytics default aug collapses
  Puncture mAP50 to 0.10. Removing either one gives 3.8× or 7.6× improvement.
  ```
- **Footnote**：`Cropper aug = pipeline Sim-to-Real augmentation (cold tint, blur, JPEG, noise) in 05_cropper_yolo2.py.  Ult aug = Ultralytics default (mosaic, mixup, HSV, random erasing, etc.).`

**4 格資料**：

| | Cropper aug ON | Cropper aug OFF |
|---|---|---|
| **Ult aug ON** | **0.100** — `baseline (v1_5000)` 紅 `#d62728` | **0.760** — `noaug` 綠 `#2ca02c` |
| **Ult aug OFF** | **0.385** — `noultaug` 黃 `#fff176` | N/A（未跑）灰 `#eeeeee` |

每格內容（由上到下）：
1. 大字：mAP50 數值（36pt bold）
2. 中字：實驗 label 斜體（11.5pt italic）
3. 小字：`exp: <name>`（10pt 灰）

**箭頭註解**：
- 底部水平：`Remove Cropper aug:  0.10 → 0.76  (7.6×)` 綠色 lw=2.8 fontsize=15pt bold
- 左側垂直（rotation=90）：`Remove Ult aug:  0.10 → 0.385  (3.8×)` 藍色 lw=2.8 fontsize=15pt bold

> Heatmap colormap：RdYlGn，按 mAP50/0.8 normalized。

---

## H1 — Real Negative Anchor Decides Hybrid Outcome

- **類型**：grouped bar，5 group × 2 metric（Defect Hit / Clean FP）
- **Title**：`Real Negative Anchor Decides Hybrid Outcome`
- **Subtitle**：
  ```
  Five YOLO2 experiments evaluated on the same 40-image test set (14 defect + 26 clean).
  Hybrid v1 (no anchor) explodes Clean FP to 62%; adding 20 real clean ROIs as anchor
  restores 0% FP while maintaining 93% Defect Hit.
  ```
- **Footnote**：`Anchor (YOLO2) = 20 real clean cardboard ROIs (cropped, defect-free). Teaches YOLO2 that real cardboard texture is not a defect.`

**5 組 × 2 bar**（Defect Hit 實心｜Clean FP 斜線 hatch）：

| Group | Color | Defect Hit | Clean FP |
|-------|-------|-----------|----------|
| Real-Only (44 real) | `#888888` | 71% (10/14) | 23% (6/26) |
| Pure-Syn noaug | `#1f77b4` | 0% (0/14) | 0% (0/26) |
| Pure-Syn noultaug | `#5fa4d4` | 86% (12/14) | 8% (2/26) |
| Hybrid v1 (no anchor) | `#d62728` | 100% (14/14) | 62% (16/26) |
| **Hybrid v2 (+anchor)** | `#2ca02c` | **93% (13/14)** | **0% (0/26)** |

**強調 annotation**（紅色圓角框）：從 hybrid_v1 的 Clean FP bar 拉箭頭到 hybrid_v2 的 Clean FP bar，文字：
```
+20 real clean ROIs (anchor)
Clean FP: 62% → 0%
```

**Y 軸**：Rate (%) 0–118｜**X 軸**：5 組 group，傾斜 10° 對齊。

---

## H2 — YOLO1 P001 2×2 Ablation

- **類型**：2×2 grouped bar 或 heatmap（規模 × HN）
- **Title**：`P001 Lock-In: Best.pt Epoch Across Data-Scale × HN Ablation`
- **Subtitle**：規模從 500→6427 張（13×）解不了 best.pt 鎖死；22 張 HN（0.34%）卻能解。

**2×2 資料**（best.pt 訓練到第幾 epoch）：

| | 無 HN | + 22 HN |
|---|---|---|
| **500 張** | smoke_v1：**ep1** 🔒（鎖死）| smoke_v2_HN：**ep30** ✅ |
| **6427 張** | production_v1_5000：**ep2** 🔒 | production_v2_HN：**ep10** ✅ |

**配色**：鎖死格 `#fdd0d0`（淺紅）；解鎖格 `#d8f0d8`（淺綠）。
**結論橫幅**：`規模無關（500→6427 解不了）；HN 0.34% 即可解。`

---

## H3 — Synthetic Data Contribution: Real-Only vs Pure-Synthetic vs Hybrid

- **類型**：5 個小 panel（2 列 × 3 欄，最後一格放 Key finding 文字框）
- **Title**：`Synthetic Data Contribution: Real-Only vs Pure-Synthetic vs Hybrid (YOLO2)`
- **Subtitle**：
  ```
  Five metrics on the apple-to-apple 40-image test set (val mAP50 from validation set).
  Real=44 real images only; Syn=4000 synthetic (noultaug); Hybrid=4000 syn + 44 real + anchor.
  Pure-Syn lacks per-class breakdown in records (shown as N/A).
  ```
- **Footnote**：`Hybrid v2 = 4000 synthetic + 24 real positive + 20 real anchor.  Anchor (YOLO2) = 20 real clean cardboard ROIs (cropped, defect-free).`

**3 group × 5 metric**：

| Metric | Real | Syn | Hybrid | 方向 | Real→Hybrid Δ |
|--------|------|-----|--------|------|---------------|
| val mAP50 | 0.69 | 0.21 | 0.89 | higher better | +0.20 |
| Defect Hit % | 71% | 86% | 93% | higher better | +21pp |
| Clean FP % | 23% | 8% | 0% | lower better | −23pp |
| Stain Hit % | 40% | N/A | 80% | higher better | +40pp（doubled） |
| Puncture Hit % | 100% | N/A | 100% | higher better | 0pp |

**配色**：Real `#888888` / Syn `#1f77b4` / Hybrid `#2ca02c`。每 panel 內 Real→Hybrid 拉一條水平箭頭（綠色 = 進步、紅色 = 退步），上方寫 Δ 數值。

**第 6 格（Key finding box）**：白底灰邊圓角。
```
Key finding              ← 15pt bold

• Puncture Hit: 100% in both     ← 12pt bold
   Real-Only and Hybrid v2
   → already saturated by
   strong feature contrast

• Stain Hit: 40% → 80%
   → semi-transparent texture
   benefits most from SDG

Arrow = Hybrid vs Real-Only
```

---

## Y1 — YOLO1 Test Recall: best.pt vs last.pt（P001 視覺證據）

- **類型**：grouped paired bar，4 group × 2 bar
- **Title**：`YOLO1 Test Recall: best.pt vs last.pt Across P001 Ablation`
- **Subtitle**：
  ```
  Locked runs (red background): best.pt captures the COCO-pretrain peak, not training progress.
  smoke_v1 best.pt fires 0 detections; prod_v1_5000 best.pt fires 100% but with loose bounding
  boxes (9 FP on val, ep2). With +HN (green): best.pt genuinely reflects training — smoke_v2
  best.pt reaches 96%, prod_v2_HN best.pt reaches 94%.
  ```
- **Footnote**：`HN (YOLO1) = 22 real empty-background photos.  Test conf = 0.35.  Hit = at least one detection per image (recall-oriented count).`

**4 group × 2 bar 數據**：

| Group | Bg color | best.pt hit | best ep | last.pt hit | Test 總數 | 註記（best）|
|-------|----------|------------|---------|-------------|----------|-----------|
| v1 500 (no HN) | `#fdd0d0`（locked）| 0/114 = **0%** | ep1 🔒 | 109/114 = 96% | 114 | best.pt 完全 0 detection |
| v2 500 +HN | `#d8f0d8`（unlocked）| 109/114 = **96%** | ep30 ✅ | 97/114 = 85% | 114 | — |
| v1 5000 (no HN) | `#fdd0d0`（locked）| 84/84 = **100%** | ep2 🔒 | 83/84 = 99% | 84 | 100% but loose boxes (9 FP on val, ep2 COCO leak) — 紅色警示框 |
| v2 5000 +HN | `#d8f0d8`（unlocked）| 79/84 = **94%** | ep10 ✅ | 75/84 = 89% | 84 | — |

**Bar 配色**：best.pt = `#1f77b4`（藍）實心｜last.pt = `#ff7f0e`（橘）斜線 hatch。
**X 軸下方**：每 group 額外標 `LOCKED`（紅）/ `UNLOCKED`（綠）大字。

> 「v1 5000 best=100% 但鎖死」是這張圖的反直覺重點 — 顯示 best.pt 即使數字漂亮也可能是假的（bbox 鬆、val 9 FP）。

---

## Y2 — Cross-Task SDG Efficacy（特徵顯著性決定 Sim-to-Real Gap）

- **類型**：2 panel grouped bar
  - **Left**：Pure-Synthetic Ceiling — YOLO1（Box）vs YOLO2（Defect）
  - **Right**：YOLO2 Per-Class — Stain vs Puncture × (Real-Only / Hybrid v2)
- **Title**：`Cross-Task SDG Efficacy: Feature Saliency Drives Sim-to-Real Gap`
- **Subtitle**：
  ```
  Left: pure-synthetic training saturates YOLO1 Box localization (val mAP50 ≈1.0)
  but only partially lifts YOLO2 Defect classification (val mAP50 ≈0.21).
  Right: Puncture (sharp, high-contrast) is already saturated at 100% with real-only data;
  Stain (semi-transparent) requires SDG to double its hit rate.
  ```
- **Footnote**：`Pure-syn YOLO1 = production_v2_HN (6427 syn + 22 HN).  Pure-syn YOLO2 = production_v1_noultaug (4000 syn, no Ultralytics aug).  Per-class breakdown recorded only for Real-Only and Hybrid v2.`

### Left panel — Pure-Synthetic Ceiling

| Task | Color | Val mAP50 ×100 | Test recall % | Test label |
|------|-------|----------------|---------------|------------|
| YOLO1 (Box localization) | `#1f77b4` 藍 | 100 | 94.0% | Box recall (test 84) |
| YOLO2 (Defect classification) | `#7c2d92` 紫 | 21 | 85.7% | Defect hit (test 40) |

每組 2 bar：實心（Val mAP50×100）+ 斜線 hatch（Test recall %）。
每組下方放灰色斜體小字 note：
- YOLO1 → `Pure-syn 6427 + 22 HN, best.pt healthy`
- YOLO2 → `Pure-syn 4000 (no ult aug), still locked at ep2`

### Right panel — Per-Class

| Group | Stain Hit | Puncture Hit |
|-------|-----------|--------------|
| Real-Only (0 syn + 44 real) | 2/5 = **40%** | 5/5 = **100%** |
| Hybrid v2 (4000 syn + 44 real) | 4/5 = **80%** | 5/5 = **100%** |

每組 2 bar：Stain 紅 `#d62728`｜Puncture 綠 `#2ca02c`。

**強調 annotation**：
- Stain 40% → 80% 拉紅色箭頭，框文字 `Stain ×2\n(40% → 80%)`，紅底圓角。
- Puncture 兩組都是 100%，上方放綠底圓角框 `Puncture saturated\nat 100%`。

---

## 數據快速索引（給 AI 一次掃完）

### 5 組 YOLO2 Apple-to-Apple（H1 / G1 / H3 / CM1 共用）

| key | label | train | val mAP50 | Defect Hit | Clean FP | Stain Hit | Puncture Hit |
|-----|-------|-------|-----------|-----------|----------|-----------|--------------|
| realonly_fair | Real-Only (44 real) | 0 syn + 44 real | 0.69 | 10/14 (71%) | 6/26 (23%) | 2/5 (40%) | 5/5 (100%) |
| noaug | Pure-Syn noaug | 4000 syn (no cropper aug) | 0.38 | 0/14 (0%) | 0/26 (0%) | — | — |
| noultaug | Pure-Syn noultaug | 4000 syn (no ult aug) | 0.21 | 12/14 (86%) | 2/26 (8%) | — | — |
| hybrid_v1 | Hybrid v1 (no anchor) | 4000 syn + 12 real | 0.06 | 14/14 (100%) | 16/26 (62%) | — | — |
| hybrid_v2 | Hybrid v2 (+anchor) | 4000 syn + 24 real + 20 anchor | **0.89** | **13/14 (93%)** | **0/26 (0%)** | **4/5 (80%)** | **5/5 (100%)** |

### 4 組 YOLO1（G2 / Y1 / H2 共用）

| key | label | data | hn | best ep | locked | best.pt hit | last.pt hit | test 總數 | val mAP50 |
|-----|-------|------|-----|---------|--------|-------------|-------------|----------|-----------|
| smoke_test_v1_500SDG | v1 500 (no HN) | 500 syn | 0 | 1 | 🔒 | 0 | 109 | 114 | 0.937 |
| smoke_test_v2_HN | v2 500 +HN | 500 syn | 22 | 30 | ✅ | 109 | 97 | 114 | 0.968 |
| production_v1_5000 | v1 5000 (no HN) | 6427 syn | 0 | 2 | 🔒 | 84 | 83 | 84 | — |
| production_v2_HN | v2 5000 +HN | 6427 syn | 22 | 10 | ✅ | 79 | 75 | 84 | 0.998 |

### YOLO2 雙層 aug 2×2（G3）

| | Cropper aug ON | Cropper aug OFF |
|---|---|---|
| Ult aug ON | 0.100 (baseline / v1_5000) | 0.760 (noaug) |
| Ult aug OFF | 0.385 (noultaug) | N/A (not run) |

---

## 既有 PNG 路徑（給需要參考視覺的 AI）

| ID | PNG 檔 |
|----|--------|
| C1 | `08_records/charts/figures/C1_loss_curves.png` |
| CM1a | `08_records/charts/figures/CM1a_pure_baselines.png` |
| CM1b | `08_records/charts/figures/CM1b_hybrid_anchor_effect.png` |
| G1 | `08_records/charts/figures/G1_yolo2_apple_to_apple.png` |
| G2 | `08_records/charts/figures/G2_yolo1_three_stage_curves.png` |
| G3 | `08_records/charts/figures/G3_double_aug_2x2.png` |
| H1 | `08_records/charts/figures/H1_anchor_decides_hybrid.png` |
| H2 | `08_records/charts/figures/H2_p001_2x2.png` |
| H3 | `08_records/charts/figures/H3_sdg_value.png` |
| Y1 | `08_records/charts/figures/Y1_yolo1_test_results.png` |
| Y2 | `08_records/charts/figures/Y2_cross_task_sdg.png` |

源 confusion matrix（CM1 用）：`07_Models/<exp>/yolo2/confusion_matrix_normalized.png`，5 個 exp = `production_v1_realonly_fair`、`production_v1_noaug`、`production_v1_noultaug`、`production_v1_hybrid`、`production_v1_hybrid_v2`。

源 results.csv（C1 / G2 用）：`07_Models/<exp>/<yolo1|yolo2>/results.csv`，欄位包含 `epoch`、`train/box_loss`、`val/box_loss`、`metrics/mAP50(B)`、`metrics/mAP50-95(B)` 等。
