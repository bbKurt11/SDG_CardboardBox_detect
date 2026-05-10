# 08_records/charts — 實驗數據圖表

集中管理所有對外（README / Blog / Demo / 論文）使用的實驗結果圖表。
所有數字來源都集中在 `data.py`，每張圖表獨立一支腳本，圖檔輸出到 `figures/`。

## 目錄結構

```
charts/
  data.py                         # 所有實驗硬數據（從 CLAUDE.md 抽取）
  style.py                        # 共用配色與 matplotlib 樣式
  scripts/
    h1_anchor_decides_hybrid.py   # P0 — Real anchor 對 hybrid 的影響
    h2_p001_2x2.py                # P0 — P001 鎖死 2x2 ablation
    h3_sdg_value.py               # P0 — SDG 對部署級精度的貢獻
    g1_yolo2_apple_to_apple.py    # P0 — 5 組 YOLO2 四指標總表
    g2_yolo1_three_stage_curves.py# P1 — YOLO1 4 組訓練曲線
    g3_double_aug_2x2.py          # P2 — 雙層 aug 2x2 ablation
    c1_loss_curves.py             # P2 — YOLO2 loss / mAP 曲線
    cm1_confusion_matrices.py     # P2 — 5 組 confusion matrix grid
    q_overlay_references.md       # P1/P2 — 視覺對比圖的既有檔案位置（非腳本）
    make_all.py                   # 一鍵跑完所有腳本
  figures/                        # 輸出 PNG（180 dpi）
```

## 使用方式

```powershell
cd d:/CardboardBox_detect/08_records/charts/scripts
d:/CardboardBox_detect/venv/Scripts/python.exe make_all.py
```

或單獨重產某張圖：

```powershell
d:/CardboardBox_detect/venv/Scripts/python.exe scripts/h1_anchor_decides_hybrid.py
```

## 圖表索引

| ID  | Priority | 用途 | 主資料來源 |
|-----|----------|------|------------|
| H1  | P0 | README hero — real negative anchor 的關鍵性 | `YOLO2_APPLE2APPLE_40` |
| H2  | P0 | README hero — P001 與資料規模 / HN 的關係 | `YOLO1_P001_2X2` |
| H3  | P0 | README hero — 純真實 / 純合成 / hybrid 的差距 | `YOLO2_APPLE2APPLE_40 + YOLO2_VAL_METRICS` |
| G1  | P0 | 論文 / Medium 主表 — 5 組 4 指標 grid | `YOLO2_APPLE2APPLE_40 + YOLO2_VAL_METRICS` |
| G2  | P1 | P001 章節主圖 — 4 組 YOLO1 訓練曲線 | `results.csv` (4 個實驗) |
| G3  | P2 | 雙層 aug 失效的視覺證據 | `DOUBLE_AUG_2X2` |
| C1  | P2 | 訓練動態與 val 震盪 (L1 limitation 佐證) | `results.csv` (3 個 YOLO2 實驗) |
| CM1 | P2 | Confusion matrix 並排 | `confusion_matrix_normalized.png` (5 個實驗) |
| Q1  | P1 | 視覺證據 — 5 組同圖並排 | 既有 `_compare_intersection_40/` |
| Q2  | P2 | 失敗案例 — hybrid_v1 FP 爆炸 | 既有 `predict_yolo2/production_v1_hybrid/` |

## 維護原則

- 任何數字更新只在 `data.py` 修改一次，所有圖會自動同步
- 顏色語意統一在 `style.py`（純合成=藍 / 純真實=灰 / 失敗=紅 / 成功=綠 / HN=橘）
- 不寫入任何 emoji，標題與註解使用中性技術描述
- 加入新實驗時：在 `data.py` 增加條目，在 `EXP_ORDER` / `EXP_COLOR` 對應加一筆
