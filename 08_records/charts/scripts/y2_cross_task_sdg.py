"""
Y2 — Cross-Task SDG Efficacy: Feature Saliency Drives Sim-to-Real Gap
16:9, two panels.
Left : pure-synthetic ceiling — YOLO1 (Box) vs YOLO2 (Defect)
Right: YOLO2 per-defect class — Stain vs Puncture across Real-Only and Hybrid v2
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
from data import YOLO_CROSS_TASK_PURESYN, YOLO2_PER_CLASS_HIT
from style import apply_style, FIGSIZE_16_9, add_footnote

apply_style()

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_16_9)
fig.subplots_adjust(left=0.07, right=0.97, top=0.70, bottom=0.22, wspace=0.30)

# ── Left panel: pure-synthetic ceiling ──
ax = axes[0]
tasks       = ["YOLO1", "YOLO2"]
task_labels = [YOLO_CROSS_TASK_PURESYN[k]["label"] for k in tasks]
task_colors = ["#1f77b4", "#7c2d92"]

val_maps  = [YOLO_CROSS_TASK_PURESYN[k]["val_mAP50"] * 100 for k in tasks]
test_recs = [YOLO_CROSS_TASK_PURESYN[k]["test_recall_pct"] for k in tasks]
x = np.arange(len(tasks))
w = 0.34

ax.bar(x - w/2, val_maps, w, color=task_colors, edgecolor="white",
       linewidth=1.3, label="Val mAP50 × 100")
ax.bar(x + w/2, test_recs, w, color=task_colors, edgecolor="white",
       hatch="///", alpha=0.55, linewidth=1.3, label="Test recall %")

for xi, v in zip(x - w/2, val_maps):
    ax.text(xi, v + 1.8, f"{v:.0f}", ha="center", fontsize=12.5, fontweight="bold")
for xi, v, k in zip(x + w/2, test_recs, tasks):
    d = YOLO_CROSS_TASK_PURESYN[k]
    ax.text(xi, v + 1.8, f"{v:.0f}%\n({d['test_label']})",
            ha="center", fontsize=11, color="#444")

ax.set_xticks(x)
ax.set_xticklabels(task_labels, fontsize=12.5)
ax.set_ylim(0, 115)
ax.set_ylabel("Score (%)", fontsize=13)
ax.set_title("Pure-Synthetic Ceiling:\nBox Localization vs Defect Classification",
             fontweight="bold", fontsize=14, pad=8)
ax.legend(loc="lower right", framealpha=0.95, fontsize=11.5)
for xi, k in zip(x, tasks):
    ax.text(xi, -9, YOLO_CROSS_TASK_PURESYN[k]["note"],
            ha="center", va="top", fontsize=10, color="#666", style="italic")
ax.set_ylim(-22, 115)
ax.grid(axis="y", alpha=0.25)

# ── Right panel: per-defect class (Stain vs Puncture) ──
ax = axes[1]
groups       = ["realonly_fair", "hybrid_v2"]
group_labels = ["Real-Only\n(0 syn + 44 real)", "Hybrid v2\n(4000 syn + 44 real)"]
x = np.arange(len(groups))
w = 0.34

stain_pct = [100.0 * YOLO2_PER_CLASS_HIT[k]["stain_hit"] /
             YOLO2_PER_CLASS_HIT[k]["stain_total"] for k in groups]
punct_pct = [100.0 * YOLO2_PER_CLASS_HIT[k]["punct_hit"] /
             YOLO2_PER_CLASS_HIT[k]["punct_total"] for k in groups]

ax.bar(x - w/2, stain_pct, w, color="#d62728", edgecolor="white",
       linewidth=1.3, label="Stain Hit %  (semi-transparent, lower saliency)")
ax.bar(x + w/2, punct_pct, w, color="#2ca02c", edgecolor="white",
       linewidth=1.3, label="Puncture Hit %  (sharp edge, higher saliency)")

for xi, v, k in zip(x - w/2, stain_pct, groups):
    d = YOLO2_PER_CLASS_HIT[k]
    ax.text(xi, v + 2.0, f"{v:.0f}%  ({d['stain_hit']}/{d['stain_total']})",
            ha="center", fontsize=12, fontweight="bold")
for xi, v, k in zip(x + w/2, punct_pct, groups):
    d = YOLO2_PER_CLASS_HIT[k]
    ax.text(xi, v + 2.0, f"{v:.0f}%  ({d['punct_hit']}/{d['punct_total']})",
            ha="center", fontsize=12, fontweight="bold")

# Stain delta arrow
ax.annotate("", xy=(1 - w/2, stain_pct[1] - 5), xytext=(0 - w/2, stain_pct[0] + 5),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=2.4))
ax.text(0.5 - w/2, (stain_pct[0]+stain_pct[1])/2 + 18,
        "Stain ×2\n(40% → 80%)",
        ha="center", fontsize=12.5, color="#d62728", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fff5f5", ec="#d62728", alpha=0.95))

# Puncture saturation note — placed at top, between the two bars
ax.text(0.5 + w/2, 107,
        "Puncture saturated\nat 100%",
        ha="center", fontsize=12, color="#2ca02c", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#f5fff5", ec="#2ca02c", alpha=0.95))

ax.set_xticks(x)
ax.set_xticklabels(group_labels, fontsize=12.5)
ax.set_ylim(0, 125)
ax.set_ylabel("Per-class Hit Rate (%)", fontsize=13)
ax.set_title("YOLO2 Per-Class: Stain vs Puncture\nAcross Data Strategies",
             fontweight="bold", fontsize=14, pad=8)
ax.legend(loc="lower left", framealpha=0.95, fontsize=11)
ax.grid(axis="y", alpha=0.25)

fig.suptitle("Cross-Task SDG Efficacy: Feature Saliency Drives Sim-to-Real Gap",
             fontsize=18, fontweight="bold", x=0.05, ha="left", y=0.95)
fig.text(0.05, 0.86,
         "Left: pure-synthetic training saturates YOLO1 Box localization (val mAP50 ≈1.0) "
         "but only partially lifts YOLO2 Defect classification (val mAP50 ≈0.21).\n"
         "Right: Puncture (sharp, high-contrast) is already saturated at 100% with real-only data;\n"
         "Stain (semi-transparent) requires SDG to double its hit rate.",
         fontsize=12, color="#555", style="italic", ha="left", va="top", linespacing=1.4)

add_footnote(fig,
             "Pure-syn YOLO1 = production_v2_HN (6427 syn + 22 HN).  "
             "Pure-syn YOLO2 = production_v1_noultaug (4000 syn, no Ultralytics aug).  "
             "Per-class breakdown recorded only for Real-Only and Hybrid v2.",
             y=0.03, fontsize=11.5)

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figures", "Y2_cross_task_sdg.png")
plt.savefig(out)
print(f"saved: {out}")
plt.close()
