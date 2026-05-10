"""
G2 — YOLO1 Training Curves: Lock-in vs Unlock
16:9, two panels: fitness and mAP50 vs epoch.
"""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
from data import CSV_PATHS
from style import apply_style, COLORS, FIGSIZE_16_9, FOOTNOTE_HN, add_footnote

apply_style()


def load_csv(path):
    epochs, fitness, map50 = [], [], []
    with open(path, "r") as f:
        for r in csv.DictReader(f):
            ep     = int(float(r["epoch"]))
            mp50   = float(r["metrics/mAP50(B)"])
            mp5095 = float(r["metrics/mAP50-95(B)"])
            epochs.append(ep)
            fitness.append(0.1*mp50 + 0.9*mp5095)
            map50.append(mp50)
    return epochs, fitness, map50


experiments = [
    ("smoke_test_v1_500SDG", "v1 500 (no HN)",   COLORS["locked"],   "--"),
    ("smoke_test_v2_HN",     "v2 500 + HN",      COLORS["with_hn"],  "-"),
    ("production_v1_5000",   "v1 5000 (no HN)",  "#a02020",          "--"),
    ("production_v2_HN",     "v2 5000 + HN",     COLORS["unlocked"], "-"),
]

# Stagger annotation offsets so labels don't overlap each other or the panel title.
# All four "best" points sit in the top-left of the panel, so push every label
# DOWN and spread them horizontally:
# idx 0 = ep1  (500 no HN)   — close-right, mid-down
# idx 1 = ep30 (500 +HN)     — far-right, far-down
# idx 2 = ep2  (5000 no HN)  — far-right, mid-down
# idx 3 = ep10 (5000 +HN)    — close-right, far-down
ann_offsets = [(15, -30), (90, -75), (90, -30), (15, -75)]

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_16_9)
fig.subplots_adjust(left=0.06, right=0.97, top=0.72, bottom=0.16, wspace=0.18)

for axi, (use_fitness, ytitle, ylabel) in enumerate([
        (True,  "Fitness  (0.1 × mAP50 + 0.9 × mAP50-95)", "Fitness"),
        (False, "Val mAP50", "Val mAP50")]):
    ax = axes[axi]
    for idx, (exp_name, label, color, ls) in enumerate(experiments):
        ep, fit, mp50 = load_csv(CSV_PATHS[(exp_name, "yolo1")])
        series = fit if use_fitness else mp50
        ax.plot(ep, series, label=label, color=color, lw=2.0, linestyle=ls, alpha=0.88)
        best_ep = max(range(len(fit)), key=lambda i: fit[i]) + 1
        by = series[best_ep - 1]
        ax.scatter([best_ep], [by], s=110, color=color, edgecolor="white", zorder=5, lw=1.4)
        dx, dy = ann_offsets[idx]
        ax.annotate(f"best@ep{best_ep}", (best_ep, by),
                    textcoords="offset points", xytext=(dx, dy),
                    fontsize=10.5, color=color, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(ytitle, fontweight="bold", fontsize=14, pad=10)
    ax.legend(loc="lower right", fontsize=11, framealpha=0.95)
    ax.set_ylim(bottom=0)

fig.suptitle("YOLO1 Training Curves: Dashed = No HN (Locked), Solid = +HN (Unlocked)",
             fontsize=18, fontweight="bold", x=0.05, ha="left", y=0.95)
fig.text(0.05, 0.86,
         "Locked runs (dashed): best.pt jumps to epoch 1–2 from COCO pretrain leakage, "
         "training progress is invisible to the checkpoint.\n"
         "HN runs (solid): best.pt correctly reflects genuine training gains at epoch 10–30.",
         fontsize=12, color="#555", style="italic", ha="left", va="top", linespacing=1.4)

add_footnote(fig, FOOTNOTE_HN, y=0.03, fontsize=11.5)

out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figures", "G2_yolo1_three_stage_curves.png")
plt.savefig(out)
print(f"saved: {out}")
plt.close()
