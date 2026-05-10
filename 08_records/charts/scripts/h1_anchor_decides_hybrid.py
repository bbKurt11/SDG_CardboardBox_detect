"""
H1 — Real Negative Anchor Decides Hybrid Outcome (YOLO2)
16:9 grouped bars: 5 experiments × (Defect Hit %, Clean FP %)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
from data import YOLO2_APPLE2APPLE_40, get_rate
from style import apply_style, EXP_COLOR, EXP_ORDER, FIGSIZE_16_9, FOOTNOTE_ANCHOR, add_footnote

apply_style()

labels     = [YOLO2_APPLE2APPLE_40[k]["label"] for k in EXP_ORDER]
defect_pct = [get_rate(YOLO2_APPLE2APPLE_40[k], "defect_hit", "defect_total") for k in EXP_ORDER]
fp_pct     = [get_rate(YOLO2_APPLE2APPLE_40[k], "clean_fp",   "clean_total") for k in EXP_ORDER]

fig, ax = plt.subplots(figsize=FIGSIZE_16_9)
fig.subplots_adjust(left=0.07, right=0.96, top=0.74, bottom=0.22)

x = np.arange(len(EXP_ORDER))
w = 0.36

ax.bar(x - w/2, defect_pct, w, label="Defect Hit %  (higher better)",
       color=[EXP_COLOR[k] for k in EXP_ORDER], edgecolor="white", linewidth=1.3)
ax.bar(x + w/2, fp_pct, w, label="Clean FP %  (lower better)",
       color=[EXP_COLOR[k] for k in EXP_ORDER], edgecolor="white",
       hatch="///", alpha=0.55, linewidth=1.3)

ax.set_ylim(0, 118)
ax.set_ylabel("Rate (%)", fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=10, ha="right", fontsize=12.5)
ax.tick_params(axis="y", labelsize=11)

for b, v, k in zip(ax.patches[:len(EXP_ORDER)], defect_pct, EXP_ORDER):
    n, N = YOLO2_APPLE2APPLE_40[k]["defect_hit"], YOLO2_APPLE2APPLE_40[k]["defect_total"]
    ax.text(b.get_x()+b.get_width()/2, v+1.8, f"{v:.0f}%\n({n}/{N})",
            ha="center", fontsize=11.5, fontweight="bold")
for b, v, k in zip(ax.patches[len(EXP_ORDER):], fp_pct, EXP_ORDER):
    n, N = YOLO2_APPLE2APPLE_40[k]["clean_fp"], YOLO2_APPLE2APPLE_40[k]["clean_total"]
    ax.text(b.get_x()+b.get_width()/2, v+1.8, f"{v:.0f}%\n({n}/{N})",
            ha="center", fontsize=11.5, color="#444")

# Hybrid v1 → v2 FP drop annotation
v1i = EXP_ORDER.index("hybrid_v1")
v2i = EXP_ORDER.index("hybrid_v2")
ax.annotate("", xy=(v2i + w/2, fp_pct[v2i] + 3),
            xytext=(v1i + w/2, fp_pct[v1i] - 3),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=2.4))
ax.text((v1i + v2i)/2 + w/2, (fp_pct[v1i]+fp_pct[v2i])/2 + 10,
        "+20 real clean ROIs (anchor)\nClean FP: 62% → 0%",
        ha="center", fontsize=12.5, color="#d62728", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", fc="#fff5f5", ec="#d62728", alpha=0.95))

ax.legend(loc="upper left", framealpha=0.95, fontsize=12)
ax.grid(axis="y", alpha=0.25)

fig.suptitle("Real Negative Anchor Decides Hybrid Outcome",
             fontsize=18, fontweight="bold", x=0.05, ha="left", y=0.95)
fig.text(0.05, 0.86,
         "Five YOLO2 experiments evaluated on the same 40-image test set (14 defect + 26 clean).\n"
         "Hybrid v1 (no anchor) explodes Clean FP to 62%; adding 20 real clean ROIs as anchor "
         "restores 0% FP while maintaining 93% Defect Hit.",
         fontsize=12, color="#555", style="italic", ha="left", va="top", linespacing=1.4)

add_footnote(fig, FOOTNOTE_ANCHOR, y=0.04, fontsize=11.5)

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figures", "H1_anchor_decides_hybrid.png")
plt.savefig(out)
print(f"saved: {out}")
plt.close()
