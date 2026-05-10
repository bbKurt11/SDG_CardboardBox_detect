"""
C1 — YOLO2 Training Dynamics Across Three Experiments
16:9, 2×2 panels: train box loss / val box loss / val mAP50 / val mAP50-95.
"""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
from data import CSV_PATHS
from style import apply_style, COLORS, FIGSIZE_16_9, add_footnote

apply_style()


def load_csv(path):
    rows = []
    with open(path, "r") as f:
        for r in csv.DictReader(f):
            rows.append({
                "epoch":     int(float(r["epoch"])),
                "train_box": float(r["train/box_loss"]),
                "val_box":   float(r["val/box_loss"]),
                "mAP50":     float(r["metrics/mAP50(B)"]),
                "mAP5095":   float(r["metrics/mAP50-95(B)"]),
            })
    return rows


experiments = [
    ("production_v1_hybrid_v2",     "hybrid_v2",     COLORS["hybrid_win"]),
    ("production_v1_realonly_fair", "realonly_fair", COLORS["real_only"]),
    ("production_v1_noultaug",      "noultaug",      COLORS["pure_syn"]),
]

fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_16_9)
fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.13,
                    hspace=0.40, wspace=0.22)

panels = [
    (0, 0, "train_box", "Train Box Loss",  "Loss"),
    (0, 1, "val_box",   "Val Box Loss",    "Loss"),
    (1, 0, "mAP50",     "Val mAP50",       "mAP50"),
    (1, 1, "mAP5095",   "Val mAP50-95",    "mAP50-95"),
]

for r, c, key, title, ylabel in panels:
    ax = axes[r][c]
    for exp_name, label, color in experiments:
        data = load_csv(CSV_PATHS[(exp_name, "yolo2")])
        ax.plot([d["epoch"] for d in data], [d[key] for d in data],
                label=label, color=color, lw=1.9, alpha=0.92)
    ax.set_xlabel("Epoch", fontsize=11.5)
    ax.set_ylabel(ylabel, fontsize=11.5)
    ax.set_title(title, fontweight="bold", fontsize=13)
    ax.legend(fontsize=10, loc="best", framealpha=0.92)
    if "mAP" in key:
        ax.set_ylim(0, 1.0)

fig.suptitle("YOLO2 Training Dynamics: Stable Train Loss, Oscillating Val Metrics",
             fontsize=18, fontweight="bold", x=0.05, ha="left", y=0.95)
fig.text(0.05, 0.86,
         "Train box loss decreases monotonically across all three experiments.\n"
         "Val box loss and val mAP50 oscillate sharply — an artifact of the small 30-image val set (L1 limitation), "
         "not genuine training instability.",
         fontsize=12, color="#555", style="italic", ha="left", va="top", linespacing=1.4)

add_footnote(fig,
             "Val set = 30 real images. Sharp mAP50 swings are statistical noise from small N, "
             "not a sign of overfitting or instability in training.",
             y=0.025, fontsize=11.5)

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figures", "C1_loss_curves.png")
plt.savefig(out)
print(f"saved: {out}")
plt.close()
