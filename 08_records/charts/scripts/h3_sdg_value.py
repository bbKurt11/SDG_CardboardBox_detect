"""
H3 — Synthetic Data Contribution: Real-Only vs Pure-Synthetic vs Hybrid
16:9, 2-row layout: row1 = val mAP50 / Defect Hit / Clean FP
                    row2 = Stain Hit / Puncture Hit  (+ empty slot used for delta summary)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
from data import YOLO2_APPLE2APPLE_40, YOLO2_VAL_METRICS, YOLO2_PER_CLASS_HIT, get_rate
from style import apply_style, COLORS, FIGSIZE_16_9, FOOTNOTE_ANCHOR, add_footnote

apply_style()

groups = ["realonly_fair", "noultaug", "hybrid_v2"]
group_short  = ["Real", "Syn", "Hybrid"]
group_colors = [COLORS["real_only"], COLORS["pure_syn"], COLORS["hybrid_win"]]

metrics = [
    ("val mAP50",      True,  "val mAP50\n(higher better)"),
    ("Defect Hit %",   True,  "Defect Hit %\n(higher better)"),
    ("Clean FP %",     False, "Clean FP %\n(lower better)"),
    ("Stain Hit %",    True,  "Stain Hit %\n(higher better)"),
    ("Puncture Hit %", True,  "Puncture Hit %\n(higher better)"),
]

vals = {
    "val mAP50": [YOLO2_VAL_METRICS[k]["total_mAP50"] for k in groups],
    "Defect Hit %": [get_rate(YOLO2_APPLE2APPLE_40[k], "defect_hit", "defect_total") for k in groups],
    "Clean FP %":   [get_rate(YOLO2_APPLE2APPLE_40[k], "clean_fp",   "clean_total")  for k in groups],
    "Stain Hit %":     [None if k not in YOLO2_PER_CLASS_HIT else
                        100.0 * YOLO2_PER_CLASS_HIT[k]["stain_hit"] / YOLO2_PER_CLASS_HIT[k]["stain_total"]
                        for k in groups],
    "Puncture Hit %":  [None if k not in YOLO2_PER_CLASS_HIT else
                        100.0 * YOLO2_PER_CLASS_HIT[k]["punct_hit"] / YOLO2_PER_CLASS_HIT[k]["punct_total"]
                        for k in groups],
}

fig, axes = plt.subplots(2, 3, figsize=FIGSIZE_16_9)
fig.subplots_adjust(left=0.06, right=0.97, top=0.76, bottom=0.11,
                    hspace=0.45, wspace=0.30)

def draw_panel(ax, m_key, hib, title):
    series = vals[m_key]
    for i, (c, v) in enumerate(zip(group_colors, series)):
        if v is None:
            ax.text(i, 50 if m_key != "val mAP50" else 0.5,
                    "N/A", ha="center", va="center",
                    fontsize=11, color="#aaa", style="italic")
        else:
            ax.bar(i, v, color=c, edgecolor="white", width=0.65, linewidth=1.3)
            ax.text(i, v + (0.025 if m_key == "val mAP50" else 3.2),
                    f"{v:.2f}" if m_key == "val mAP50" else f"{v:.0f}%",
                    ha="center", fontsize=12.5, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(group_short, fontsize=12)
    ax.set_title(title, fontweight="bold", fontsize=13, pad=8)
    if m_key == "val mAP50":
        ax.set_ylim(0, 1.1)
    elif m_key == "Clean FP %":
        ax.set_ylim(0, 32)
    else:
        ax.set_ylim(0, 120)
    # Real -> Hybrid delta arrow
    rv, hv = series[0], series[2]
    if rv is not None and hv is not None:
        better = (hib and hv > rv) or (not hib and hv < rv)
        dc = "#2ca02c" if better else ("#d62728" if hv != rv else "#888")
        ymax = ax.get_ylim()[1]
        ya = ymax * 0.93
        ax.annotate("", xy=(2, ya), xytext=(0, ya),
                    arrowprops=dict(arrowstyle="->", color=dc, lw=1.6))
        if m_key == "val mAP50":
            ds = f"{'+' if hv>rv else ''}{hv-rv:.2f}"
        else:
            ds = f"{'+' if hv>rv else ''}{hv-rv:.0f}pp"
        ax.text(1, ya + ymax * 0.025, ds, ha="center",
                fontsize=12, color=dc, fontweight="bold")

# 5 active panels in 2×3 grid
panel_slots = [(0,0),(0,1),(0,2),(1,0),(1,1)]
for (r, c), (m_key, hib, title) in zip(panel_slots, metrics):
    draw_panel(axes[r][c], m_key, hib, title)

# 6th slot: written summary box
ax_note = axes[1][2]
ax_note.axis("off")
ax_note.text(0.04, 0.97, "Key finding",
             transform=ax_note.transAxes,
             fontsize=15, fontweight="bold", va="top", ha="left",
             color="#1a1a1a")
summary_lines = [
    ("• Puncture Hit: 100% in both",   True),
    ("   Real-Only and Hybrid v2",      False),
    ("   → already saturated by",       False),
    ("   strong feature contrast",      False),
    ("",                                 False),
    ("• Stain Hit: 40% → 80%",          True),
    ("   → semi-transparent texture",   False),
    ("   benefits most from SDG",       False),
    ("",                                 False),
    ("Arrow = Hybrid vs Real-Only",     False),
]
y0 = 0.83
for i, (line, bold) in enumerate(summary_lines):
    ax_note.text(0.04, y0 - i * 0.085, line,
                 transform=ax_note.transAxes,
                 fontsize=12 if bold else 11.5,
                 fontweight="bold" if bold else "normal",
                 va="top", ha="left", color="#222")
ax_note.add_patch(plt.Rectangle((0.0, 0.0), 1.0, 1.0,
                                transform=ax_note.transAxes,
                                fill=True, fc="#f8f8f8",
                                ec="#bbb", lw=1.2, zorder=-1))

fig.suptitle("Synthetic Data Contribution: Real-Only vs Pure-Synthetic vs Hybrid (YOLO2)",
             fontsize=17, fontweight="bold", x=0.05, ha="left", y=0.95)
fig.text(0.05, 0.86,
         "Five metrics on the apple-to-apple 40-image test set (val mAP50 from validation set).\n"
         "Real=44 real images only; Syn=4000 synthetic (noultaug); Hybrid=4000 syn + 44 real + anchor. "
         "Pure-Syn lacks per-class breakdown in records (shown as N/A).",
         fontsize=12, color="#555", style="italic", ha="left", va="top", linespacing=1.4)

add_footnote(fig,
             "Hybrid v2 = 4000 synthetic + 24 real positive + 20 real anchor.  " + FOOTNOTE_ANCHOR,
             y=0.015, fontsize=11)

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figures", "H3_sdg_value.png")
plt.savefig(out)
print(f"saved: {out}")
plt.close()
