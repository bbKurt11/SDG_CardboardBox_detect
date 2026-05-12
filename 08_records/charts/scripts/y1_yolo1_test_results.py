"""
Y1 — YOLO1 Test Recall: best.pt vs last.pt Across Four P001 Ablation Experiments
16:9 layout. Paired bars per experiment; background shading = locked / unlocked.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import numpy as np
from data import YOLO1_TEST_BEST_LAST
from style import apply_style, COLORS, FIGSIZE_16_9, FOOTNOTE_HN, add_footnote

apply_style()

ORDER = ["smoke_test_v1_500SDG",
         "smoke_test_v2_HN",
         "production_v1_5000",
         "production_v2_HN"]

fig, ax = plt.subplots(figsize=FIGSIZE_16_9)
fig.subplots_adjust(left=0.07, right=0.93, top=0.69, bottom=0.25)

x = np.arange(len(ORDER))
w = 0.35

best_pct, last_pct, labels, locked_flags = [], [], [], []
for k in ORDER:
    d = YOLO1_TEST_BEST_LAST[k]
    N = d["test_total"]
    best_pct.append(100.0 * d["best_hit"] / N)
    last_pct.append(100.0 * d["last_hit"] / N if d["last_hit"] is not None else None)
    labels.append(d["label"])
    locked_flags.append(d["locked"])

# Background shading per experiment
for i, lk in enumerate(locked_flags):
    ax.axvspan(i - 0.5, i + 0.5, color="#fdd0d0" if lk else "#d8f0d8", alpha=0.35, zorder=0)

# Bars
b1 = ax.bar(x - w/2, best_pct, w, color="#1f77b4", edgecolor="white",
            linewidth=1.4, label="best.pt  (saved at peak fitness epoch)")
b2_vals = [v if v is not None else 0 for v in last_pct]
b2 = ax.bar(x + w/2, b2_vals, w, color="#ff7f0e", edgecolor="white",
            hatch="///", alpha=0.85, linewidth=1.4, label="last.pt  (final training epoch)")

# Value labels — best.pt
for xi, v, k in zip(x - w/2, best_pct, ORDER):
    d = YOLO1_TEST_BEST_LAST[k]
    ep_txt = f"ep{d['best_ep']}"
    note = d.get("best_note", "")
    label_txt = f"{v:.0f}%  ({d['best_hit']}/{d['test_total']})\n{ep_txt}"
    ax.text(xi, v + 2.0, label_txt, ha="center", fontsize=11,
            fontweight="bold", color="#1f4e8c")
    # Special warning for locked-but-high case
    if note:
        ax.text(xi, v + 15, note, ha="center", fontsize=10,
                color="#a02020", style="italic",
                bbox=dict(boxstyle="round,pad=0.35", fc="#fff0f0", ec="#d62728",
                          alpha=0.9, lw=1.0))

# Value labels — last.pt
for xi, v, k in zip(x + w/2, last_pct, ORDER):
    if v is None: continue
    d = YOLO1_TEST_BEST_LAST[k]
    ax.text(xi, v + 2.0, f"{v:.0f}%  ({d['last_hit']}/{d['test_total']})",
            ha="center", fontsize=11, color="#7f3f00")

# X-axis locked/unlocked status labels below tick
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=13)
for xi, ep, lk in zip(x, [YOLO1_TEST_BEST_LAST[k]["best_ep"] for k in ORDER], locked_flags):
    tag = "LOCKED" if lk else "UNLOCKED"
    color = "#a02020" if lk else "#1f6f1f"
    ax.text(xi, -14, tag, ha="center", va="top", fontsize=13,
            color=color, fontweight="bold")

ax.set_ylim(-20, 125)
ax.set_xlim(-0.55, len(ORDER) - 0.45)
ax.set_ylabel("Test Recall (%)", fontsize=13)
ax.legend(loc="upper left", framealpha=0.95, fontsize=12)
ax.grid(axis="y", alpha=0.25)

fig.suptitle("YOLO1 Test Recall: best.pt vs last.pt Across P001 Ablation",
             fontsize=18, fontweight="bold", x=0.05, ha="left", y=0.95)
fig.text(0.05, 0.86,
         "Locked runs (red background): best.pt captures the COCO-pretrain peak, not training progress.\n"
         "smoke_v1 best.pt fires 0 detections; prod_v1_5000 best.pt fires 100% but with loose bounding boxes (9 FP on val, ep2).\n"
         "With +HN (green): best.pt genuinely reflects training — smoke_v2 best.pt reaches 96%, prod_v2_HN best.pt reaches 94%.",
         fontsize=12, color="#555", style="italic", ha="left", va="top", linespacing=1.4)

add_footnote(fig, FOOTNOTE_HN +
             "  |  Test conf threshold = 0.35. Hit = at least one detection per image (recall-oriented count).",
             y=0.03, fontsize=11.5)

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figures", "Y1_yolo1_test_results.png")
plt.savefig(out)
print(f"saved: {out}")
plt.close()
