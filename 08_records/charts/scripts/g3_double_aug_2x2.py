"""
G3 — YOLO2 Double-Augmentation 2×2 Ablation (val Puncture mAP50)
16:9. Rows = Ultralytics aug ON/OFF, cols = Cropper aug ON/OFF.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.cm as cm
from matplotlib.colors import to_rgba
from data import DOUBLE_AUG_2X2
from style import apply_style, FIGSIZE_16_9, add_footnote

apply_style()

rows = ["Ult aug ON",  "Ult aug OFF"]
cols = ["Cropper aug ON", "Cropper aug OFF"]
cell_keys = [
    [("ult_on",  "crop_on"),  ("ult_on",  "crop_off")],
    [("ult_off", "crop_on"),  ("ult_off", "crop_off")],
]

def val_color(v):
    if v is None: return "#eeeeee"
    return cm.RdYlGn(min(v / 0.8, 1.0))

color_grid = np.zeros((2, 2, 4))
for r in range(2):
    for c in range(2):
        color_grid[r, c] = to_rgba(val_color(DOUBLE_AUG_2X2[cell_keys[r][c]]["val"]))

fig, ax = plt.subplots(figsize=FIGSIZE_16_9)
# Wide left/bottom margins so the "Remove Ult aug" vertical caption (left)
# and "Remove Cropper aug" horizontal caption (bottom) sit well outside the
# data area without colliding with the title/subtitle or the heatmap labels.
fig.subplots_adjust(left=0.24, right=0.78, top=0.74, bottom=0.26)

ax.imshow(color_grid, aspect="auto")

for r in range(2):
    for c in range(2):
        cell = DOUBLE_AUG_2X2[cell_keys[r][c]]
        v = cell["val"]
        if v is None:
            ax.text(c, r, "N/A\n(not run)", ha="center", va="center",
                    fontsize=13, color="#999", style="italic")
        else:
            ax.text(c, r - 0.13, f"{v:.3f}", ha="center", va="center",
                    fontsize=36, fontweight="bold", color="#222")
            ax.text(c, r + 0.16, cell["label"], ha="center", va="center",
                    fontsize=11.5, color="#444", style="italic")
            ax.text(c, r + 0.30, f"exp: {cell['exp']}", ha="center", va="center",
                    fontsize=10, color="#666")

ax.set_xticks([0, 1]); ax.set_xticklabels(cols, fontsize=14, fontweight="bold")
ax.set_yticks([0, 1]); ax.set_yticklabels(rows, fontsize=14, fontweight="bold")
# Expand limits so the side-mounted arrows/captions sit cleanly outside the
# heatmap and have explicit headroom of their own.
ax.set_xlim(-1.1, 1.5); ax.set_ylim(1.95, -0.5)
ax.tick_params(length=0)
for spine in ax.spines.values(): spine.set_visible(False)
ax.grid(False)

# Bottom arrow: removing Cropper aug (placed BELOW the data area, axis y is
# inverted so larger y = further down on screen)
ax.annotate("", xy=(0.92, 1.62), xytext=(0.08, 1.62),
            arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=2.8))
ax.text(0.5, 1.78, "Remove Cropper aug:  0.10 → 0.76  (7.6×)",
        ha="center", fontsize=15, color="#2ca02c", fontweight="bold")

# Left arrow: removing Ult aug (vertical, well outside y-tick label band)
ax.annotate("", xy=(-0.85, 0.92), xytext=(-0.85, 0.08),
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=2.8))
ax.text(-0.95, 0.5, "Remove Ult aug:  0.10 → 0.385  (3.8×)",
        ha="center", va="center", fontsize=15, color="#1f77b4",
        fontweight="bold", rotation=90)

fig.suptitle("Double Augmentation Damages Fine Features in YOLO2 Training",
             fontsize=18, fontweight="bold", x=0.05, ha="left", y=0.95)
fig.text(0.05, 0.86,
         "Val Puncture mAP50 across the 2×2 augmentation ablation.\n"
         "Stacking both pipeline Sim-to-Real aug and Ultralytics default aug collapses "
         "Puncture mAP50 to 0.10. Removing either one gives 3.8× or 7.6× improvement.",
         fontsize=12, color="#555", style="italic", ha="left", va="top", linespacing=1.4)

add_footnote(fig,
             "Cropper aug = pipeline Sim-to-Real augmentation (cold tint, blur, JPEG, noise) "
             "in 05_cropper_yolo2.py.  "
             "Ult aug = Ultralytics default (mosaic, mixup, HSV, random erasing, etc.).",
             y=0.04, fontsize=11.5)

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figures", "G3_double_aug_2x2.png")
plt.savefig(out)
print(f"saved: {out}")
plt.close()
