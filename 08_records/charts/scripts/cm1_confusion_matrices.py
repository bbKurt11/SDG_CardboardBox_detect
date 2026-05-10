"""
CM1 — YOLO2 Confusion Matrices, two 16:9 pages:
  CM1a_pure_baselines.png       : real_only + noaug + noultaug
  CM1b_hybrid_anchor_effect.png : hybrid_v1 + hybrid_v2
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from data import CM_PATHS_YOLO2
from style import apply_style, EXP_COLOR, FIGSIZE_16_9, FOOTNOTE_ANCHOR, add_footnote

apply_style()

titles = {
    "realonly_fair": "Real-Only\n(0 syn + 44 real, aug ON)",
    "noaug":         "Pure-Syn noaug\n(4000 syn, no cropper aug)",
    "noultaug":      "Pure-Syn noultaug\n(4000 syn, no ult aug)",
    "hybrid_v1":     "Hybrid v1 — No Anchor\n(4000 syn + 12 real, no anchor)",
    "hybrid_v2":     "Hybrid v2 — With Anchor\n(4000 syn + 24 real + 20 anchor)",
}


def render_panel(ax, key):
    path = CM_PATHS_YOLO2[key]
    if os.path.exists(path):
        img = mpimg.imread(path)
        h, w = img.shape[0], img.shape[1]
        # Crop the source: drop the auto-generated title (top 6%) and
        # the rightmost colorbar (right 8%) so the matrix fills the panel.
        ax.imshow(img[int(h * 0.06):, :int(w * 0.92), :], aspect="auto")
    else:
        ax.text(0.5, 0.5, "(missing)", ha="center", va="center",
                transform=ax.transAxes, fontsize=12)
    ax.set_title(titles[key], fontsize=15, fontweight="bold",
                 color=EXP_COLOR.get(key, "#222"), pad=10)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def out_path(name):
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "figures", name)


# ── CM1a: pure baselines (3 panels) ──
fig, axes = plt.subplots(1, 3, figsize=FIGSIZE_16_9)
# Top low enough that panel titles clear the two-line subtitle
fig.subplots_adjust(left=0.01, right=0.99, top=0.73, bottom=0.07, wspace=0.02)
for ax, key in zip(axes, ["realonly_fair", "noaug", "noultaug"]):
    render_panel(ax, key)

fig.suptitle("YOLO2 Confusion Matrices — Pure Baselines",
             fontsize=18, fontweight="bold", x=0.05, ha="left", y=0.95)
fig.text(0.05, 0.86,
         "Diagonal = per-class recall.  Off-diagonal background row = false negative rate.\n"
         "Background column = false positive rate (at conf=0.001; deployment conf is 0.30–0.50).",
         fontsize=12, color="#555", style="italic", ha="left", va="top", linespacing=1.4)
add_footnote(fig,
             "Ultralytics computes confusion matrices at conf=0.001 to generate full PR/F1 curves. "
             "Refer to apple-to-apple 40-image test (G1) for FP at deployment threshold (0.40).",
             y=0.02, fontsize=11.5)

plt.savefig(out_path("CM1a_pure_baselines.png"))
print(f"saved: {out_path('CM1a_pure_baselines.png')}")
plt.close()


# ── CM1b: hybrid effect (2 panels — side by side with arrow) ──
fig = plt.figure(figsize=FIGSIZE_16_9)

# Two axes that each take ~44% of the figure width, leaving a gap in the middle.
# Top capped low so panel titles + matrices don't collide with the subtitle.
ax1 = fig.add_axes([0.02, 0.07, 0.44, 0.66])
ax2 = fig.add_axes([0.54, 0.07, 0.44, 0.66])

render_panel(ax1, "hybrid_v1")
render_panel(ax2, "hybrid_v2")

# Arrow + label in the figure gap
fig.text(0.50, 0.40, "+20 real\nclean ROIs\n(anchor)\n━━▶",
         ha="center", va="center", fontsize=16, fontweight="bold",
         color="#d62728",
         bbox=dict(boxstyle="round,pad=0.6", fc="#fff5f5",
                   ec="#d62728", lw=2.2, alpha=0.97))

fig.suptitle("YOLO2 Confusion Matrices — Hybrid: No Anchor vs +20 Anchor",
             fontsize=18, fontweight="bold", x=0.05, ha="left", y=0.95)
fig.text(0.05, 0.86,
         "Same base training (4000 synthetic + 12 real positives).\n"
         "Adding 20 real clean ROIs as anchor suppresses background→defect FP "
         "and sharpens diagonal recall across both classes.",
         fontsize=12, color="#555", style="italic", ha="left", va="top", linespacing=1.4)
add_footnote(fig, FOOTNOTE_ANCHOR, y=0.02, fontsize=11.5)

plt.savefig(out_path("CM1b_hybrid_anchor_effect.png"))
print(f"saved: {out_path('CM1b_hybrid_anchor_effect.png')}")
plt.close()
