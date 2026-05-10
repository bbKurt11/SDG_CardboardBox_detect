"""
G1 — YOLO2 Master Table (Apple-to-Apple 40-image Test)
16:9 heatmap: 5 experiments × 4 metrics. Color = within-column rank (RdYlGn).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm
from matplotlib.colors import to_rgba
from data import YOLO2_APPLE2APPLE_40, YOLO2_VAL_METRICS, get_rate
from style import apply_style, EXP_ORDER, FIGSIZE_16_9, FOOTNOTE_HIT_MINUS_FP, FOOTNOTE_ANCHOR, add_footnote

apply_style()

row_keys   = EXP_ORDER
row_labels = [YOLO2_APPLE2APPLE_40[k]["label"] for k in row_keys]
row_train  = [YOLO2_APPLE2APPLE_40[k]["train"]  for k in row_keys]

defect = [get_rate(YOLO2_APPLE2APPLE_40[k], "defect_hit", "defect_total") for k in row_keys]
clean  = [get_rate(YOLO2_APPLE2APPLE_40[k], "clean_fp",   "clean_total") for k in row_keys]
valm   = [(YOLO2_VAL_METRICS[k]["total_mAP50"] or 0) * 100 for k in row_keys]
hitfp  = [d - f for d, f in zip(defect, clean)]

col_labels = ["Defect Hit %\n(higher better)",
              "Clean FP %\n(lower better)",
              "Val mAP50 x100\n(higher better)",
              "Hit-FP\n(higher better)"]
matrix           = np.array([defect, clean, valm, hitfp]).T   # (5, 4)
higher_is_better = [True, False, True, True]


def col_color(values, hib):
    vmin, vmax = min(values), max(values)
    rng = vmax - vmin if vmax != vmin else 1.0
    norm = [(v - vmin) / rng for v in values]
    if not hib:
        norm = [1.0 - n for n in norm]
    return [cm.RdYlGn(0.15 + 0.70 * n) for n in norm]


color_grid = np.zeros((len(row_keys), len(col_labels), 4))
for j, hib in enumerate(higher_is_better):
    for i, c in enumerate(col_color(matrix[:, j].tolist(), hib)):
        color_grid[i, j] = to_rgba(c)

# Layout: leave room on left for row labels, right side stays inside axes
fig, ax = plt.subplots(figsize=FIGSIZE_16_9)
fig.subplots_adjust(left=0.32, right=0.95, top=0.80, bottom=0.15)

ax.imshow(color_grid, aspect="auto")

# Cell numbers
for i in range(len(row_keys)):
    for j in range(len(col_labels)):
        ax.text(j, i, f"{matrix[i, j]:.0f}",
                ha="center", va="center",
                fontsize=22, fontweight="bold", color="#222")

# Y-axis: experiment label + train description
ax.set_yticks(range(len(row_keys)))
ax.set_yticklabels(
    [f"{lab}\n({tr})" for lab, tr in zip(row_labels, row_train)],
    fontsize=9.5, fontweight="bold")
ax.set_xticks(range(len(col_labels)))
ax.set_xticklabels(col_labels, fontsize=11, fontweight="bold")
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_xlim(-0.5, len(col_labels) - 0.5)
ax.set_ylim(len(row_keys) - 0.5, -0.5)
ax.grid(False)

# Winner highlight — stays inside ax coordinate range
v2_idx = row_keys.index("hybrid_v2")
ax.add_patch(plt.Rectangle((-0.5, v2_idx - 0.5), len(col_labels), 1,
                            fill=False, edgecolor="#1f6f1f", lw=3.5, zorder=10))
# Place "best" label inside the rightmost cell
ax.text(len(col_labels) - 1, v2_idx + 0.38, "best overall",
        ha="center", va="center", fontsize=10, color="#1f6f1f",
        fontweight="bold", style="italic")

fig.suptitle("YOLO2 Comparison: 5 Experiments × 4 Metrics on Common 40-image Test",
             fontsize=16, fontweight="bold", x=0.05, ha="left", y=0.96)
fig.text(0.05, 0.875,
         "Color encodes within-column rank (green = better, red = worse). "
         "Numbers are integer percentages (or mAP50 × 100). "
         "Hit-FP combines catch-rate and false-alarm rate in one intuitive score.",
         fontsize=11, color="#555", style="italic", ha="left")

add_footnote(fig, FOOTNOTE_HIT_MINUS_FP + "  |  " + FOOTNOTE_ANCHOR, y=0.02)

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figures", "G1_yolo2_apple_to_apple.png")
plt.savefig(out)
print(f"saved: {out}")
plt.close()
