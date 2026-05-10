"""
H2 — Data Scale vs Hard Negative for Resolving best.pt Lock-in (YOLO1)
16:9, 2×2 heatmap. Rows = data scale, cols = HN status.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from data import YOLO1_P001_2X2
from style import apply_style, COLORS, FIGSIZE_16_9, FOOTNOTE_HN, add_footnote

apply_style()

rows = ["500 imgs",  "5000+ imgs"]
cols = ["No HN",     "+22 HN"]
cell_keys = [["500_no_HN", "500_HN"],
             ["5000_no_HN", "5000_HN"]]

fig, ax = plt.subplots(figsize=FIGSIZE_16_9)
# Generous margins: left for row labels, bottom for footer
fig.subplots_adjust(left=0.18, right=0.92, top=0.82, bottom=0.17)

color_grid = np.zeros((2, 2, 3))
for r in range(2):
    for c in range(2):
        d = YOLO1_P001_2X2[cell_keys[r][c]]
        color_grid[r, c] = to_rgb("#fdd0d0" if d["locked"] else "#d8f0d8")

ax.imshow(color_grid, aspect="auto")

for r in range(2):
    for c in range(2):
        d = YOLO1_P001_2X2[cell_keys[r][c]]
        text_color = "#a02020" if d["locked"] else "#1f6f1f"
        status     = "LOCKED" if d["locked"] else "UNLOCKED"
        ax.text(c, r - 0.24, status, ha="center", va="center",
                fontsize=24, fontweight="bold", color=text_color)
        ax.text(c, r - 0.02, f"best.pt @ epoch {d['best_ep']}",
                ha="center", va="center", fontsize=16)
        ax.text(c, r + 0.16, d["exp"], ha="center", va="center",
                fontsize=11, color="#555", style="italic")
        ax.text(c, r + 0.31, f"train: {d['data_size']}  |  HN: {d['hn_count']}",
                ha="center", va="center", fontsize=11, color="#666")

ax.set_xticks([0, 1]); ax.set_xticklabels(cols, fontsize=14, fontweight="bold")
ax.set_yticks([0, 1]); ax.set_yticklabels(rows, fontsize=14, fontweight="bold")
ax.set_xlim(-0.5, 1.5); ax.set_ylim(1.5, -0.5)
ax.tick_params(length=0)
for spine in ax.spines.values(): spine.set_visible(False)
ax.grid(False)

# Vertical (data scale) arrow — 13× more data, no effect; keep inside figure
ax.annotate("", xy=(-0.52, 1), xytext=(-0.52, 0),
            arrowprops=dict(arrowstyle="->", color="#888", lw=2.0, ls="--"))
ax.text(-0.60, 0.5, "13× training data\n(no effect on lock-in)",
        ha="center", va="center", fontsize=11.5, color="#666", rotation=90)

# Horizontal (HN) arrows for both rows — centered x annotation inside plot
for r_idx in [0, 1]:
    ax.annotate("", xy=(0.93, r_idx), xytext=(0.07, r_idx),
                arrowprops=dict(arrowstyle="->", color=COLORS["with_hn"], lw=2.6))

ax.text(0.5, -0.52,
        "+22 HN images (0.3–4.4% of train) → best.pt unlocks at both data scales",
        ha="center", fontsize=13, color=COLORS["with_hn"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", fc="#fff7ed",
                  ec=COLORS["with_hn"], lw=1.5))

fig.suptitle("Data Scale vs Hard Negative: Resolving YOLO1 best.pt Lock-in",
             fontsize=17, fontweight="bold", x=0.05, ha="left", y=0.96)
fig.text(0.05, 0.875,
         "Four YOLO1 experiments in a 2×2 design. Lock-in persists at 13× data scale. "
         "22 empty-background photos (HN) fix it at both scales. "
         "The fix is distribution shape, not data volume.",
         fontsize=11, color="#555", style="italic", ha="left")

add_footnote(fig, FOOTNOTE_HN, y=0.03)

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figures", "H2_p001_2x2.png")
plt.savefig(out)
print(f"saved: {out}")
plt.close()
