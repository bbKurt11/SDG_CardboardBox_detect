"""
共用配色與 matplotlib 樣式設定。
所有圖表 import 此檔以確保視覺一致。
"""
import matplotlib.pyplot as plt
import matplotlib as mpl

# 顏色語意（按結論分類）
COLORS = {
    "real_only":   "#888888",  # 灰：純真實基線
    "pure_syn":    "#1f77b4",  # 藍：純合成
    "hybrid_fail": "#d62728",  # 紅：失敗組（hybrid v1）
    "hybrid_win":  "#2ca02c",  # 綠：成功組（hybrid v2）
    "with_hn":     "#ff7f0e",  # 橘：HN 解 P001
    "locked":      "#d62728",  # 紅：P001 鎖死
    "unlocked":    "#2ca02c",  # 綠：P001 排除
    "defect_hit":  "#2ca02c",
    "clean_fp":    "#d62728",
}

# 實驗 → 顯示色
EXP_COLOR = {
    "realonly_fair": COLORS["real_only"],
    "noaug":         COLORS["pure_syn"],
    "noultaug":      "#5fa4d4",
    "hybrid_v1":     COLORS["hybrid_fail"],
    "hybrid_v2":     COLORS["hybrid_win"],
    "v1_5000":       "#aaaaaa",
}

# 實驗顯示順序（左→右，故事線）
EXP_ORDER = ["realonly_fair", "noaug", "noultaug", "hybrid_v1", "hybrid_v2"]


def apply_style():
    """套用統一字體大小、grid、border 等。"""
    mpl.rcParams.update({
        "font.family":     "DejaVu Sans",
        "font.size":       12,
        "axes.titlesize":  14,
        "axes.labelsize":  12,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.alpha":        0.25,
        "grid.linestyle":    "--",
        "figure.dpi":        120,
        "savefig.dpi":       120,
        "savefig.bbox":      None,
    })


# 對外圖表統一 16:9（GitHub README / Blog / Slides 通用）
FIGSIZE_16_9 = (16, 9)


# 標題用副標小字
SUBTITLE_KW = dict(fontsize=11, color="#555", style="italic")


# 共用註解：HN (YOLO1) 與 Anchor (YOLO2) 為不同對象
FOOTNOTE_HN = ("HN (YOLO1) = 22 real empty-background photos (no cardboard in frame). "
               "Trains YOLO1 to suppress detections in cardboard-free scenes.")
FOOTNOTE_ANCHOR = ("Anchor (YOLO2) = 20 real clean cardboard ROIs (cropped, defect-free). "
                   "Teaches YOLO2 that real cardboard texture is not a defect.")
FOOTNOTE_HIT_MINUS_FP = ("Hit-FP = Defect Hit % minus Clean FP %. "
                         "Intuitive balance between catching real defects and not falsely flagging clean boxes; higher is better.")


def add_footnote(fig, text, y=0.015, fontsize=9, color="#555"):
    """在 figure 底部加灰字 footnote（不影響主圖排版）。"""
    fig.text(0.5, y, text, ha="center", va="bottom",
             fontsize=fontsize, color=color, style="italic", wrap=True)
