"""
集中所有實驗硬數據（從 CLAUDE.md 各章節抽取）。
任何圖表腳本都從這裡 import，數字只在這裡維護一份。

數據區塊：
  YOLO2_APPLE2APPLE_40   — 5 組實驗在共同 40 張 test 集上的對比（最公平基準）
  YOLO2_LEGACY_84        — 早期 84 張 test 集數字（保留供說明 L2 limitation）
  YOLO2_VAL_METRICS      — 各組 val 集 mAP / 指標
  YOLO1_P001_2X2         — P001 epoch-1 鎖死的 2×2 ablation
  YOLO1_TEST_RESULTS     — YOLO1 各實驗在 test 集的檢出
  DOUBLE_AUG_2X2         — YOLO2 雙層 aug ablation 2×2 (val Puncture mAP50)
  SDG_DELTA              — realonly_fair vs hybrid_v2 的 delta（H3 hero 用）
  CSV_PATHS              — results.csv 路徑（供曲線類圖讀取）
  CM_PATHS               — 各組 confusion_matrix_normalized.png 路徑
"""

# === H1 / G1 主資料源：5 組 YOLO2 apple-to-apple 40 張 test 對比 ===
# 40 張 = 14 defect (5 stain + 5 punct + 4 both) + 26 clean
YOLO2_APPLE2APPLE_40 = {
    "realonly_fair": {
        "label": "Real-Only (44 real)",
        "train": "0 syn + 44 real",
        "defect_hit": 10, "defect_total": 14,
        "clean_fp":   6,  "clean_total":  26,
        "category": "real_only",
    },
    "noaug": {
        "label": "Pure-Syn noaug",
        "train": "4000 syn (no cropper aug, ult aug ON)",
        "defect_hit": 0,  "defect_total": 14,
        "clean_fp":   0,  "clean_total":  26,
        "category": "pure_syn",
    },
    "noultaug": {
        "label": "Pure-Syn noultaug",
        "train": "4000 syn (cropper aug ON, no ult aug)",
        "defect_hit": 12, "defect_total": 14,
        "clean_fp":   2,  "clean_total":  26,
        "category": "pure_syn",
    },
    "hybrid_v1": {
        "label": "Hybrid v1 (no anchor)",
        "train": "4000 syn + 12 real positive",
        "defect_hit": 14, "defect_total": 14,
        "clean_fp":   16, "clean_total":  26,
        "category": "hybrid_fail",
    },
    "hybrid_v2": {
        "label": "Hybrid v2 (+anchor)",
        "train": "4000 syn + 24 real positive + 20 real anchor",
        "defect_hit": 13, "defect_total": 14,
        "clean_fp":   0,  "clean_total":  26,
        "category": "hybrid_win",
    },
}

# === YOLO2 各組 val 集 mAP（從 CLAUDE.md 訓練結果小結） ===
YOLO2_VAL_METRICS = {
    "v1_5000":        {"best_ep": 1,  "stain_mAP50": 0.008, "punct_mAP50": 0.10,  "punct_R": 0.25,  "total_mAP50": 0.10},
    "noaug":          {"best_ep": 1,  "stain_mAP50": 0.009, "punct_mAP50": 0.76,  "punct_R": 0.688, "total_mAP50": 0.38},
    "noultaug":       {"best_ep": 2,  "stain_mAP50": 0.043, "punct_mAP50": 0.385, "punct_R": 0.438, "total_mAP50": 0.21},
    "hybrid_v1":      {"best_ep": 4,  "stain_mAP50": 0.061, "punct_mAP50": 0.676, "punct_R": 0.665, "total_mAP50": 0.37},
    "hybrid_v2":      {"best_ep": 92, "stain_mAP50": None,  "punct_mAP50": None,  "punct_R": None,  "total_mAP50": 0.89},
    "realonly_fair":  {"best_ep": 113,"stain_mAP50": 0.546, "punct_mAP50": 0.835, "punct_R": None,  "total_mAP50": 0.69},
}

# === H2 主資料源：YOLO1 P001 2×2 ablation ===
YOLO1_P001_2X2 = {
    "500_no_HN":     {"exp": "smoke_test_v1_500SDG", "best_ep": 1,  "locked": True,  "data_size": 500,   "hn_count": 0},
    "500_HN":        {"exp": "smoke_test_v2_HN",     "best_ep": 30, "locked": False, "data_size": 522,   "hn_count": 22},
    "5000_no_HN":    {"exp": "production_v1_5000",   "best_ep": 2,  "locked": True,  "data_size": 6427,  "hn_count": 0},
    "5000_HN":       {"exp": "production_v2_HN",     "best_ep": 10, "locked": False, "data_size": 6449,  "hn_count": 22},
}

# === YOLO1 test 集表現（114 / 84 張視實驗而異） ===
YOLO1_TEST_RESULTS = {
    "smoke_test_v1_500SDG": {"best": 0,    "last": 109,  "test_total": 114, "label": "v1 500 (no HN)"},
    "smoke_test_v2_HN":     {"best": None, "last": None, "test_total": 114, "label": "v2 500 +HN"},  # CLAUDE.md 未記錄具體張數，僅 mAP50 0.968
    "production_v1_5000":   {"best": None, "last": None, "test_total": 84,  "label": "v1_5000 (no HN)"},   # last.pt 顯著優於 best
    "production_v2_HN":     {"best": 79,   "last": 75,   "test_total": 84,  "label": "v2_HN 5000+HN"},
}

# === G3 主資料源：YOLO2 雙層 augmentation 2×2 ablation（val Puncture mAP50） ===
DOUBLE_AUG_2X2 = {
    # row = ult_aug, col = cropper_aug
    ("ult_on",  "crop_on"):  {"val": 0.10,  "label": "baseline (v1_5000)",  "exp": "v1_5000"},
    ("ult_on",  "crop_off"): {"val": 0.76,  "label": "noaug",                 "exp": "noaug"},
    ("ult_off", "crop_on"):  {"val": 0.385, "label": "noultaug",              "exp": "noultaug"},
    ("ult_off", "crop_off"): {"val": None,  "label": "(not run)",             "exp": None},
}

# === H3 SDG value delta 主資料源 ===
SDG_DELTA = {
    "metrics": {
        "val mAP50":      {"realonly_fair": 0.69,  "hybrid_v2": 0.89,  "delta": "+0.20"},
        "Defect Hit %":   {"realonly_fair": 71.4, "hybrid_v2": 92.9, "delta": "+22pp"},
        "Clean FP %":     {"realonly_fair": 23.1, "hybrid_v2": 0.0,  "delta": "-23pp", "lower_is_better": True},
        "Stain Hit %":    {"realonly_fair": 40.0, "hybrid_v2": 80.0, "delta": "+40pp (doubled)"},
    }
}

# === results.csv 路徑（供 G2 / C1 讀取） ===
import os
PROJECT_ROOT = "d:/CardboardBox_detect"

def csv_path(exp, target):
    return os.path.join(PROJECT_ROOT, "07_Models", exp, target, "results.csv")

CSV_PATHS = {
    # YOLO1
    ("smoke_test_v1_500SDG", "yolo1"): csv_path("smoke_test_v1_500SDG", "yolo1"),
    ("smoke_test_v2_HN",     "yolo1"): csv_path("smoke_test_v2_HN",     "yolo1"),
    ("production_v1_5000",   "yolo1"): csv_path("production_v1_5000",   "yolo1"),
    ("production_v2_HN",     "yolo1"): csv_path("production_v2_HN",     "yolo1"),
    # YOLO2
    ("production_v1_5000",        "yolo2"): csv_path("production_v1_5000",        "yolo2"),
    ("production_v1_noaug",       "yolo2"): csv_path("production_v1_noaug",       "yolo2"),
    ("production_v1_noultaug",    "yolo2"): csv_path("production_v1_noultaug",    "yolo2"),
    ("production_v1_hybrid",      "yolo2"): csv_path("production_v1_hybrid",      "yolo2"),
    ("production_v1_hybrid_v2",   "yolo2"): csv_path("production_v1_hybrid_v2",   "yolo2"),
    ("production_v1_realonly_fair","yolo2"):csv_path("production_v1_realonly_fair","yolo2"),
}

# === Confusion matrix 圖檔位置 ===
def cm_path(exp, target="yolo2"):
    return os.path.join(PROJECT_ROOT, "07_Models", exp, target, "confusion_matrix_normalized.png")

CM_PATHS_YOLO2 = {
    "v1_5000":       cm_path("production_v1_5000"),
    "noaug":         cm_path("production_v1_noaug"),
    "noultaug":      cm_path("production_v1_noultaug"),
    "hybrid_v1":     cm_path("production_v1_hybrid"),
    "hybrid_v2":     cm_path("production_v1_hybrid_v2"),
    "realonly_fair": cm_path("production_v1_realonly_fair"),
}


def get_rate(d, hit_key, total_key):
    return 100.0 * d[hit_key] / d[total_key]


# === Y1 主資料源：YOLO1 4 組 P001 ablation 在實拍 test 集上的表現 ===
# best.pt / last.pt 兩種權重的 test 檢出（CLAUDE.md 與 CLAUDE_old.md 抽取）
# None 表示原始紀錄未記載具體張數
YOLO1_TEST_BEST_LAST = {
    "smoke_test_v1_500SDG": {
        "label": "v1 500 (no HN)",
        "best_hit": 0,    "last_hit": 109, "test_total": 114,
        "best_ep":  1,    "locked": True,
        "val_mAP50": 0.937,  # CLAUDE_old smoke_v2_HN comparison row
    },
    "smoke_test_v2_HN": {
        "label": "v2 500 +HN",
        "best_hit": 109, "last_hit": 97, "test_total": 114,
        "best_ep":  30,  "locked": False,
        "val_mAP50": 0.968,
        "val_recall": 0.92,
    },
    "production_v1_5000": {
        "label": "v1 5000 (no HN)",
        # best.pt locked at ep2 (COCO-pretrain leakage): fires aggressively,
        # 100% recall but 9 FP on val, bounding boxes are loose/oversized.
        "best_hit": 84,  "last_hit": 83,  "test_total": 84,
        "best_ep":  2,   "locked": True,
        "val_mAP50": None,
        "val_recall": 1.00,
        "best_note": "100% but loose boxes\n(9 FP on val, ep2 COCO leak)",
    },
    "production_v2_HN": {
        "label": "v2 5000 +HN",
        "best_hit": 79,   "last_hit": 75,  "test_total": 84,
        "best_ep":  10,   "locked": False,
        "val_mAP50": 0.998,
    },
}


# === Y2 主資料源：跨任務 SDG 效益對比（純合成情境） ===
# 比較 YOLO1（紙箱定位）與 YOLO2（瑕疵分類）在「純合成、無真實資料」訓練下的表現
YOLO_CROSS_TASK_PURESYN = {
    "YOLO1": {
        "label": "YOLO1\n(Box localization)",
        "exp": "production_v2_HN",
        "val_mAP50": 0.998,
        "test_recall_pct": 79 / 84 * 100,   # 94.0%
        "test_label": "Box recall (test 84)",
        "note": "Pure-syn 6427 + 22 HN, best.pt healthy",
    },
    "YOLO2": {
        "label": "YOLO2\n(Defect classification)",
        "exp": "production_v1_noultaug",
        "val_mAP50": 0.21,
        "test_recall_pct": 12 / 14 * 100,   # 85.7% defect hit
        "test_label": "Defect hit (test 40)",
        "note": "Pure-syn 4000 (no ult aug), still locked at ep2",
    },
}


# === Y2 第二 panel：YOLO2 per-defect-class hit（Stain vs Puncture） ===
# 來源：Summary.md §3 表，realonly_fair / hybrid_v2 兩組有完整紀錄
YOLO2_PER_CLASS_HIT = {
    "realonly_fair": {"stain_hit": 2, "stain_total": 5, "punct_hit": 5, "punct_total": 5},
    "hybrid_v2":     {"stain_hit": 4, "stain_total": 5, "punct_hit": 5, "punct_total": 5},
}
