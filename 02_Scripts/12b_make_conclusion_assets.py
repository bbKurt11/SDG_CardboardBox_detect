#!/usr/bin/env python3
"""
12b_make_conclusion_assets.py — Conclusion Visual Assets Generator

Generates three publication-ready visuals for the demo video conclusion segment.
Output: 08_records/charts/conclusion_assets/

  Asset 1 — Experiment summary table   (YOLO1 × 4 + YOLO2 × 5 runs)
  Asset 2 — Compare grid               (5-experiment side-by-side, intersection-40 test set)
  Asset 3 — Results overlay            (all training results.png thumbnails)
"""

import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont
import csv

PROJECT_ROOT = r"D:\CardboardBox_detect"
CMP_DIR      = os.path.join(PROJECT_ROOT, "06_Raw_Output", "predict_yolo2", "_compare_intersection_40")
MODELS_DIR   = os.path.join(PROJECT_ROOT, "07_Models")
OUT_DIR      = os.path.join(PROJECT_ROOT, "08_records", "charts", "conclusion_assets")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Global style ────────────────────────────────────────────────────
BG       = "#0d0d0d"
FG_WHITE = "#f0f0f0"
FG_DIM   = "#888888"

# Experiment display names & colors (從差到好，同 CHARTS_DATA.md)
EXP_META = {
    # key: (short_label, full_label, hex_color, important)
    "realonly_fair": ("Real-Only",    "Real-Only\n(0 syn + 44 real)",        "#888888", False),
    "noaug":         ("noaug",        "Pure-Syn noaug\n(4000 syn)",           "#1f77b4", False),
    "noultaug":      ("noultaug",     "Pure-Syn noultaug\n(4000 syn)",        "#5fa4d4", True),
    "hybrid_v1":     ("Hybrid v1",    "Hybrid v1\n(no anchor)",               "#d62728", False),
    "hybrid_v2":     ("Hybrid v2 ★",  "Hybrid v2\n(+anchor) ★",              "#2ca02c", True),
}

# ── YOLO2 apple-to-apple data ────────────────────────────────────────
YOLO2_ROWS = [
    # (key,              dataset_desc,                 val_mAP50, d_hit,         clean_fp,       stain,   punct)
    ("realonly_fair", "0 syn + 44 real",              0.69,      "10/14 (71%)", "6/26  (23%)",  "40%",   "80%"),
    ("noaug",         "4000 syn  (no cropper aug)",   0.38,      "0/14  (0%)",  "0/26  (0%)",   "—",     "—"),
    ("noultaug",      "4000 syn  (no Ultralytics aug)",0.21,     "12/14 (86%)", "2/26   (8%)",  "60%",   "100%"),
    ("hybrid_v1",     "4000 syn + 12 real",            0.37,     "14/14 (100%)","16/26 (62%)",  "—",     "—"),
    ("hybrid_v2",     "4000 syn + 24 real + 20 anchor",0.88,     "13/14 (93%)", "0/26   (0%)",  "80%",   "100%"),
]

# YOLO1 data
YOLO1_ROWS = [
    # (exp_name, dataset_desc, hn, best_ep, locked, val_mAP50, test_hit)
    ("smoke_test_v1_500SDG", "500 syn",  "✗",    "ep 1  🔒", True,  "0.937", "0/114  (0%)"),
    ("smoke_test_v2_HN",     "500 syn",  "+22",  "ep 30 ✅", False, "0.968", "109/114 (96%)"),
    ("production_v1_5000",   "6427 syn", "✗",    "ep 2  🔒", True,  "—",    "84/84 (100%)†"),
    ("production_v2_HN",     "6427 syn", "+22",  "ep 13 ✅", False, "0.993", "79/84  (94%)"),
]

# ═══════════════════════════════════════════════════════════════════
# Asset 1 — Summary Table
# ═══════════════════════════════════════════════════════════════════
def make_asset1():
    fig, axes = plt.subplots(2, 1, figsize=(19.2, 10.8),
                             gridspec_kw={"height_ratios": [1, 1.35]})
    fig.patch.set_facecolor(BG)
    for ax in axes:
        ax.set_facecolor(BG)
        ax.axis("off")

    # ── Title ──
    fig.text(0.5, 0.97, "Experiment Summary", ha="center", va="top",
             fontsize=30, fontweight="bold", color=FG_WHITE)

    # ── helper ──
    def draw_table(ax, col_labels, rows, meta_keys, title, col_widths, y0=0.82):
        HEADER_H = 0.14
        ROW_H    = 0.16
        x_starts = [0.01]
        for w in col_widths[:-1]:
            x_starts.append(x_starts[-1] + w)

        # Section title
        ax.text(0.01, y0 + 0.04, title, fontsize=16, fontweight="bold",
                color=FG_WHITE, transform=ax.transAxes)

        # Header row
        for i, (lbl, xs, cw) in enumerate(zip(col_labels, x_starts, col_widths)):
            ax.text(xs + cw / 2, y0, lbl, ha="center", va="bottom",
                    fontsize=12, fontweight="bold", color="#cccccc",
                    transform=ax.transAxes)

        # Divider line
        ax.axhline(y=y0 - 0.01, xmin=0.01, xmax=0.99,
                   color="#444444", linewidth=1.2, transform=ax.transAxes)

        # Data rows
        for ri, (row, key) in enumerate(zip(rows, meta_keys)):
            y = y0 - HEADER_H - ri * ROW_H
            locked = getattr(row, "__iter__", None) and (
                len(row) > 4 and row[4] is True
            )
            row_bg = "#1a1a2e" if ri % 2 == 0 else "#0d0d1a"
            rect = FancyBboxPatch((0.01, y - ROW_H + 0.02), 0.98, ROW_H - 0.02,
                                  boxstyle="round,pad=0.005",
                                  facecolor=row_bg, edgecolor="none",
                                  transform=ax.transAxes, zorder=0)
            ax.add_patch(rect)

            exp_color = EXP_META.get(key, (None, None, FG_DIM, False))[2] if key in EXP_META else (
                "#2ca02c" if "v2_HN" in key else (
                "#ff7f0e" if "v2_HN" in key else "#aaaaaa")
            )
            important = EXP_META.get(key, (None, None, None, False))[3] if key in EXP_META else (
                "v2_HN" in key or "v2" in key
            )

            for ci, (val, xs, cw) in enumerate(zip(row, x_starts, col_widths)):
                color = FG_WHITE if important else FG_DIM
                fs = 12
                fw = "bold" if important else "normal"
                if ci == 0:
                    color = exp_color if exp_color else FG_WHITE
                    fw = "bold"
                # special highlight cells
                if isinstance(val, str):
                    if "0%" in val and "FP" not in val and "0/14" in val:
                        color = "#d62728"
                    elif "★" in val or "0.88" in val or "0.993" in val:
                        color = "#2ca02c"
                    elif "🔒" in val:
                        color = "#d62728"
                    elif "✅" in val:
                        color = "#2ca02c"
                ax.text(xs + cw / 2, y - ROW_H / 2 + 0.01, str(val),
                        ha="center", va="center", fontsize=fs, fontweight=fw,
                        color=color, transform=ax.transAxes)

    # ── YOLO1 table ──
    yolo1_col_labels = ["Experiment", "Dataset", "HN", "Best Epoch", "Val mAP50", "Test Recall"]
    yolo1_col_widths = [0.30, 0.18, 0.06, 0.16, 0.14, 0.16]
    yolo1_display_keys = [r[0] for r in YOLO1_ROWS]
    yolo1_display_rows = [(
        r[0].replace("_", "_\n") if len(r[0]) > 22 else r[0],
        r[1], r[2], r[3], r[5], r[6]
    ) for r in YOLO1_ROWS]
    # simplify long names for display
    yolo1_display_rows = [
        ("smoke_v1_500SDG",   "500 syn",   "x",   "ep 1  [LOCKED]",   "0.937", "0/114  (0%)"),
        ("smoke_v2_HN",       "500 syn",   "+22", "ep 30 [OK]",        "0.968", "109/114 (96%)"),
        ("prod_v1_5000",      "6427 syn",  "x",   "ep 2  [LOCKED]",   "—",     "84/84 (100%)†"),
        ("prod_v2_HN [BEST]", "6427 syn",  "+22", "ep 13 [OK]",        "0.993", "79/84  (94%)"),
    ]
    yolo1_keys = ["smoke_test_v1_500SDG", "smoke_test_v2_HN",
                  "production_v1_5000",   "production_v2_HN"]
    # Override EXP_META for YOLO1 keys
    YOLO1_COLORS = {
        "smoke_test_v1_500SDG": "#999999",
        "smoke_test_v2_HN":     "#ff7f0e",
        "production_v1_5000":   "#aaaaaa",
        "production_v2_HN":     "#2ca02c",
    }
    YOLO1_IMPORTANCE = {
        "smoke_test_v1_500SDG": False,
        "smoke_test_v2_HN":     False,
        "production_v1_5000":   False,
        "production_v2_HN":     True,
    }

    ax1 = axes[0]
    ax1.text(0.01, 0.96, "YOLO1 — Cardboard Box Detection (The Box)",
             fontsize=16, fontweight="bold", color="#aaddff", transform=ax1.transAxes)
    y0 = 0.82
    HEADER_H = 0.14
    ROW_H    = 0.18
    col_labels = ["Experiment", "Dataset Scale", "Hard Neg.", "Best Epoch", "Val mAP50", "Test Recall"]
    col_widths = [0.22, 0.18, 0.09, 0.16, 0.14, 0.21]
    x_starts = [0.01]
    for w in col_widths[:-1]:
        x_starts.append(x_starts[-1] + w)
    for i, (lbl, xs, cw) in enumerate(zip(col_labels, x_starts, col_widths)):
        ax1.text(xs + cw / 2, y0, lbl, ha="center", va="bottom",
                 fontsize=11.5, fontweight="bold", color="#cccccc", transform=ax1.transAxes)
    ax1.plot([0.01, 0.99], [y0 - 0.02, y0 - 0.02], color="#444444",
             linewidth=1.2, transform=ax1.transAxes)
    for ri, (row, key) in enumerate(zip(yolo1_display_rows, yolo1_keys)):
        y = y0 - HEADER_H - ri * ROW_H
        row_bg = "#111122" if ri % 2 == 0 else "#0a0a18"
        rect = FancyBboxPatch((0.01, y - ROW_H + 0.03), 0.98, ROW_H - 0.03,
                              boxstyle="round,pad=0.005", facecolor=row_bg, edgecolor="none",
                              transform=ax1.transAxes, zorder=0)
        ax1.add_patch(rect)
        exp_color  = YOLO1_COLORS.get(key, FG_DIM)
        important  = YOLO1_IMPORTANCE.get(key, False)
        for ci, (val, xs, cw) in enumerate(zip(row, x_starts, col_widths)):
            color = FG_WHITE if important else FG_DIM
            fw = "bold" if important else "normal"
            fs = 12
            if ci == 0:
                color = exp_color
                fw = "bold"
                fs = 13
            if isinstance(val, str):
                if "[LOCKED]" in val: color = "#cc4444"
                elif "[OK]" in val:   color = "#44cc44"
                if ci == 5 and "0%" in val: color = "#cc4444"
                if (ci == 5 and "94%" in val) or (ci == 5 and "96%" in val):
                    color = "#44cc44" if important else FG_DIM
                if "[BEST]" in val: color = "#2ca02c"
            ax1.text(xs + cw / 2, y - ROW_H / 2 + 0.02, str(val),
                     ha="center", va="center", fontsize=fs, fontweight=fw,
                     color=color, transform=ax1.transAxes)

    ax1.text(0.01, 0.02, "† prod_v1_5000 best.pt is locked at epoch 2 (P001), yet this early checkpoint still found the box in all 84 test images",
             fontsize=9, color="#666666", transform=ax1.transAxes)

    # ── YOLO2 table ──
    ax2 = axes[1]
    ax2.text(0.01, 0.97, "YOLO2 — Defect Detection (Stain / Puncture)  |  Apple-to-Apple 40-image test set",
             fontsize=16, fontweight="bold", color="#aaddff", transform=ax2.transAxes)
    y0 = 0.84
    HEADER_H = 0.11
    ROW_H    = 0.155
    col_labels = ["Experiment", "Training Data", "Val mAP50", "Defect Hit (14)", "Clean FP (26)", "Stain Hit", "Punct Hit"]
    col_widths = [0.18, 0.26, 0.10, 0.16, 0.14, 0.08, 0.08]
    x_starts = [0.01]
    for w in col_widths[:-1]:
        x_starts.append(x_starts[-1] + w)
    for i, (lbl, xs, cw) in enumerate(zip(col_labels, x_starts, col_widths)):
        ax2.text(xs + cw / 2, y0, lbl, ha="center", va="bottom",
                 fontsize=11.5, fontweight="bold", color="#cccccc", transform=ax2.transAxes)
    ax2.plot([0.01, 0.99], [y0 - 0.02, y0 - 0.02], color="#444444",
             linewidth=1.2, transform=ax2.transAxes)

    for ri, (key, dataset_desc, val_mAP, d_hit, clean_fp, stain, punct) in enumerate(YOLO2_ROWS):
        y = y0 - HEADER_H - ri * ROW_H
        row_bg = "#111122" if ri % 2 == 0 else "#0a0a18"
        rect = FancyBboxPatch((0.01, y - ROW_H + 0.025), 0.98, ROW_H - 0.025,
                              boxstyle="round,pad=0.005", facecolor=row_bg, edgecolor="none",
                              transform=ax2.transAxes, zorder=0)
        ax2.add_patch(rect)
        short, full, exp_color, important = EXP_META[key]
        row_vals = [short, dataset_desc, f"{val_mAP:.2f}", d_hit, clean_fp, stain, punct]
        for ci, (val, xs, cw) in enumerate(zip(row_vals, x_starts, col_widths)):
            color = FG_WHITE if important else FG_DIM
            fw = "bold" if important else "normal"
            fs = 12
            if ci == 0:
                color = exp_color; fw = "bold"; fs = 13
            if isinstance(val, str):
                if "0%" in val and ci in (3,):   color = "#cc4444"
                if "100%" in val and ci in (3,): color = "#44cc44" if important else FG_DIM
                if "93%" in val and ci in (3,):  color = "#44cc44"
                if "0%" in val and ci == 4:      color = "#44cc44"  # clean FP 0% is good
                if "62%" in val and ci == 4:     color = "#cc4444"
                if "23%" in val and ci == 4:     color = "#cc8800"
                if "0.88" in val or "0.69" in val:
                    color = "#44cc44" if important else FG_DIM
                if "0.38" in val:
                    color = "#cc4444"
            ax2.text(xs + cw / 2, y - ROW_H / 2 + 0.01, str(val),
                     ha="center", va="center", fontsize=fs, fontweight=fw,
                     color=color, transform=ax2.transAxes)

    ax2.text(0.01, 0.02,
             "Conf threshold: YOLO2 = 0.40  |  ★ = best overall  |  HN = Hard Negative (22 real empty-bg photos)  |  Anchor = 20 real clean ROIs (empty label)",
             fontsize=9, color="#666666", transform=ax2.transAxes)

    plt.tight_layout(rect=[0, 0, 1, 0.97], h_pad=0.5)
    out = os.path.join(OUT_DIR, "asset1_summary_table.png")
    fig.savefig(out, dpi=100, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"[OK] Asset 1 → {out}")


# ═══════════════════════════════════════════════════════════════════
# Asset 2 — Compare Grid with experiment labels
# ═══════════════════════════════════════════════════════════════════
def make_asset2():
    # Panel order in each cmp image (640px × 5 = 3200px)
    PANEL_NAMES = [
        ("Real-Only",    "#888888"),
        ("noaug",        "#1f77b4"),
        ("noultaug",     "#5fa4d4"),
        ("Hybrid v1\n(no anchor)", "#d62728"),
        ("Hybrid v2 ★\n(+anchor)", "#2ca02c"),
    ]
    PANEL_IMPORTANT = [False, False, True, False, True]

    # Pick 8 representative images (2 each category)
    PICKS = [
        ("both",      "cmp_Real_sample_both_004.jpg",      "both: Stain + Puncture"),
        ("both",      "cmp_Real_sample_both_007.jpg",      "both: Stain + Puncture"),
        ("stain",     "cmp_Real_sample_stain_017.jpg",     "stain"),
        ("stain",     "cmp_Real_sample_stain_020.jpg",     "stain"),
        ("puncture",  "cmp_Real_sample_puncture_014.jpg",  "puncture"),
        ("puncture",  "cmp_Real_sample_puncture_018.jpg",  "puncture"),
        ("clean_box", "cmp_Real_sample_clean_box_028.jpg", "clean box (FP test)"),
        ("clean_box", "cmp_Real_sample_clean_box_041.jpg", "clean box (FP test)"),
    ]

    # Layout: 1920×1080, 2-column × 4-row grid (like the screenshot)
    CANVAS_W  = 1920
    CANVAS_H  = 1080
    TITLE_H   = 52    # top title bar
    EXP_H     = 58    # experiment name header (spans full width)
    N_GRID_COLS  = 2  # left / right column
    N_GRID_ROWS  = 4
    CELL_W    = CANVAS_W // N_GRID_COLS          # 960px
    CELL_H    = (CANVAS_H - TITLE_H - EXP_H) // N_GRID_ROWS  # ~242px
    N_PANELS  = 5                                # panels per compare strip
    PANEL_SRC_W = 640                            # original panel width in cmp image

    # Scale compare strip to CELL_W wide
    STRIP_W   = CELL_W
    STRIP_H   = int(668 * STRIP_W / (N_PANELS * PANEL_SRC_W))  # ≈200px
    STRIP_PADY = (CELL_H - STRIP_H) // 2

    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (13, 13, 13))
    draw   = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 30)
        font_exp   = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 18)
        font_exp_s = ImageFont.truetype("C:/Windows/Fonts/arial.ttf",   13)
        font_cat   = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 14)
        font_sm    = ImageFont.truetype("C:/Windows/Fonts/arial.ttf",   12)
    except Exception:
        font_title = font_exp = font_exp_s = font_cat = font_sm = ImageFont.load_default()

    def hex2rgb(h):
        return tuple(int(h[i:i+2], 16) for i in (1, 3, 5))

    # ── Title bar ──
    title_text = "Models — Predicted Output Compare"
    bbox = draw.textbbox((0, 0), title_text, font=font_title)
    tw = bbox[2] - bbox[0]
    draw.text(((CANVAS_W - tw) // 2, (TITLE_H - (bbox[3] - bbox[1])) // 2),
              title_text, fill=(240, 240, 240), font=font_title)

    # ── Experiment name header (full width, 5 equal panels) ──
    exp_panel_w = CANVAS_W // N_PANELS
    y_exp_top = TITLE_H
    for pi, (name, hex_col) in enumerate(PANEL_NAMES):
        x0 = pi * exp_panel_w
        bg_col = hex2rgb(hex_col) if PANEL_IMPORTANT[pi] else (35, 35, 35)
        txt_col = (255, 255, 255) if PANEL_IMPORTANT[pi] else (130, 130, 130)
        draw.rectangle([x0 + 1, y_exp_top + 1, x0 + exp_panel_w - 2, y_exp_top + EXP_H - 2],
                       fill=bg_col)
        lines = name.split("\n")
        y_t = y_exp_top + (EXP_H - len(lines) * 20) // 2
        for line in lines:
            b = draw.textbbox((0, 0), line, font=font_exp)
            lw = b[2] - b[0]
            draw.text((x0 + (exp_panel_w - lw) // 2, y_t), line,
                      fill=txt_col, font=font_exp)
            y_t += 20

    # ── Content rows (2 cols × 4 rows) ──
    CAT_COLORS = {
        "both":      (80,  150, 220),
        "stain":     (220,  80,  80),
        "puncture":  (80,  220, 220),
        "clean_box": (150, 220, 150),
    }
    # Arrange picks: left col = first 4, right col = last 4
    LEFT_PICKS  = PICKS[:4]
    RIGHT_PICKS = PICKS[4:]

    for col_idx, col_picks in enumerate([LEFT_PICKS, RIGHT_PICKS]):
        x_col = col_idx * CELL_W
        for row_idx, (cat, fname, cat_label) in enumerate(col_picks):
            y_top = TITLE_H + EXP_H + row_idx * CELL_H
            img_path = os.path.join(CMP_DIR, fname)
            if not os.path.exists(img_path):
                print(f"  [WARN] missing: {fname}")
                continue

            cmp_img = Image.open(img_path).convert("RGB")
            cmp_img = cmp_img.resize((STRIP_W, STRIP_H), Image.LANCZOS)

            # center strip vertically within cell
            paste_y = y_top + STRIP_PADY
            canvas.paste(cmp_img, (x_col, paste_y))

            # category label (top-left of cell)
            cat_col = CAT_COLORS.get(cat, (180, 180, 180))
            tag = cat.replace("_", " ").upper()
            num = fname.split("_")[-1].replace(".jpg", "")
            label_txt = f" {tag}  #{num} "
            b = draw.textbbox((0, 0), label_txt, font=font_cat)
            lh = b[3] - b[1]
            draw.rectangle([x_col, y_top, x_col + (b[2]-b[0]) + 6, y_top + lh + 6],
                           fill=(20, 20, 20))
            draw.rectangle([x_col, y_top, x_col + 4, y_top + lh + 6], fill=cat_col)
            draw.text((x_col + 6, y_top + 3), label_txt.strip(),
                      fill=cat_col, font=font_cat)

            # cell borders
            draw.rectangle([x_col, y_top, x_col + CELL_W - 1, y_top + CELL_H - 1],
                           outline=(50, 50, 50), width=1)

    # vertical center divider
    draw.line([CELL_W, TITLE_H + EXP_H, CELL_W, CANVAS_H], fill=(80, 80, 80), width=2)

    out = os.path.join(OUT_DIR, "asset2_compare_grid.png")
    canvas.save(out)
    print(f"[OK] Asset 2 → {out}")


# ═══════════════════════════════════════════════════════════════════
# Asset 3 — Results.png overlay grid
# ═══════════════════════════════════════════════════════════════════
def make_asset3():
    # All results.png paths (key, label, path, color, important)
    RESULTS_SPECS = [
        # YOLO1
        ("y1", "smoke_v1 500\n(no HN) 🔒",        "smoke_test_v1_500SDG/yolo1",  "#999999", False),
        ("y1", "smoke_v2 500\n+HN ✅",              "smoke_test_v2_HN/yolo1",      "#ff7f0e", False),
        ("y1", "prod_v1 6427\n(no HN) 🔒",         "production_v1_5000/yolo1",    "#bbbbbb", False),
        ("y1", "prod_v2 6427\n+HN ★ ✅",            "production_v2_HN/yolo1",      "#2ca02c", True),
        # YOLO2
        ("y2", "v1_5000\n(baseline)",               "production_v1_5000/yolo2",    "#888888", False),
        ("y2", "noaug",                             "production_v1_noaug/yolo2",   "#1f77b4", False),
        ("y2", "noultaug ★",                        "production_v1_noultaug/yolo2","#5fa4d4", True),
        ("y2", "Hybrid v1\n(no anchor)",            "production_v1_hybrid/yolo2",  "#d62728", False),
        ("y2", "Hybrid v2\n(+anchor) ★",            "production_v1_hybrid_v2/yolo2","#2ca02c", True),
        ("y2", "Real-Only\n(fair)",                 "production_v1_realonly_fair/yolo2","#aaaaaa", False),
        ("y2", "Real-Only",                         "production_v1_realonly/yolo2","#777777", False),
        ("y2", "Finetune",                          "production_v1_finetune/yolo2","#999966", False),
    ]

    y1_specs = [(lbl, p, c, imp) for grp, lbl, p, c, imp in RESULTS_SPECS if grp == "y1"]
    y2_specs = [(lbl, p, c, imp) for grp, lbl, p, c, imp in RESULTS_SPECS if grp == "y2"]

    THUMB_W, THUMB_H = 460, 230
    PAD = 8
    LABEL_H = 40
    SECTION_HEADER_H = 48

    N_Y1 = len(y1_specs)
    N_Y2 = len(y2_specs)
    COLS = 4
    ROWS_Y1 = math.ceil(N_Y1 / COLS)
    ROWS_Y2 = math.ceil(N_Y2 / COLS)

    TOTAL_W = COLS * (THUMB_W + PAD) + PAD
    TOTAL_H = (
        SECTION_HEADER_H + ROWS_Y1 * (THUMB_H + LABEL_H + PAD) + PAD +
        SECTION_HEADER_H + ROWS_Y2 * (THUMB_H + LABEL_H + PAD) + PAD + 10
    )

    canvas = Image.new("RGB", (TOTAL_W, TOTAL_H), (13, 13, 13))
    draw   = ImageDraw.Draw(canvas)

    try:
        font_hd  = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 26)
        font_lbl = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 16)
        font_dim = ImageFont.truetype("C:/Windows/Fonts/arial.ttf",   14)
    except Exception:
        font_hd = font_lbl = font_dim = ImageFont.load_default()

    def hex2rgb(h):
        return tuple(int(h[i:i+2], 16) for i in (1, 3, 5))

    def draw_section(specs, start_y, section_title):
        draw.text((PAD, start_y + 8), section_title, fill=(180, 210, 255), font=font_hd)
        y_offset = start_y + SECTION_HEADER_H
        for idx, (lbl, rel_path, color, important) in enumerate(specs):
            col = idx % COLS
            row = idx // COLS
            x0 = PAD + col * (THUMB_W + PAD)
            y0 = y_offset + row * (THUMB_H + LABEL_H + PAD)

            # Load or placeholder
            full_path = os.path.join(MODELS_DIR, rel_path, "results.png")
            border_col = hex2rgb(color) if important else (60, 60, 60)
            bw = 3 if important else 1
            draw.rectangle([x0 - bw, y0 - bw, x0 + THUMB_W + bw, y0 + THUMB_H + bw],
                           outline=border_col, width=bw)

            if os.path.exists(full_path):
                thumb = Image.open(full_path).convert("RGB")
                thumb = thumb.resize((THUMB_W, THUMB_H), Image.LANCZOS)
                # gray out non-important
                if not important:
                    gray = thumb.convert("L").convert("RGB")
                    thumb = Image.blend(thumb, gray, alpha=0.6)
                canvas.paste(thumb, (x0, y0))
            else:
                draw.rectangle([x0, y0, x0 + THUMB_W, y0 + THUMB_H], fill=(30, 30, 30))
                draw.text((x0 + THUMB_W // 2 - 30, y0 + THUMB_H // 2 - 8),
                          "no PNG", fill=(80, 80, 80), font=font_dim)

            # Label bar below thumbnail
            lbl_y = y0 + THUMB_H
            lbl_bg = hex2rgb(color) if important else (30, 30, 30)
            draw.rectangle([x0, lbl_y, x0 + THUMB_W, lbl_y + LABEL_H - 2], fill=lbl_bg)
            txt_col = (255, 255, 255) if important else (140, 140, 140)
            lines = lbl.split("\n")
            txt_y = lbl_y + (LABEL_H - len(lines) * 17) // 2
            for line in lines:
                bbox = draw.textbbox((0, 0), line, font=font_lbl)
                tw = bbox[2] - bbox[0]
                draw.text((x0 + (THUMB_W - tw) // 2, txt_y), line, fill=txt_col, font=font_lbl)
                txt_y += 17

        rows_used = math.ceil(len(specs) / COLS)
        return y_offset + rows_used * (THUMB_H + LABEL_H + PAD)

    y_cur = PAD
    y_cur = draw_section(y1_specs, y_cur, "YOLO1 — Box Detection  (The Box)")
    y_cur += PAD
    draw_section(y2_specs, y_cur, "YOLO2 — Defect Classification  (Stain / Puncture)")

    # Crop to actual content height
    final_h = min(TOTAL_H, canvas.size[1])
    canvas = canvas.crop((0, 0, TOTAL_W, final_h))

    out = os.path.join(OUT_DIR, "asset3_results_overlay.png")
    canvas.save(out)
    print(f"[OK] Asset 3 → {out}")


# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=== Generating conclusion assets ===")
    print("--- Asset 1: Summary Table ---")
    make_asset1()
    print("--- Asset 2: Compare Grid ---")
    make_asset2()
    print("--- Asset 3: Results Overlay ---")
    make_asset3()
    print(f"\nAll assets saved to:\n  {OUT_DIR}")
