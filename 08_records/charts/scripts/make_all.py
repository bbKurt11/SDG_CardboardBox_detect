"""
一鍵跑完所有圖表腳本，輸出至 ../figures/。
"""
import subprocess, sys, os

scripts = [
    "h1_anchor_decides_hybrid.py",
    "h2_p001_2x2.py",
    "h3_sdg_value.py",
    "g1_yolo2_apple_to_apple.py",
    "g2_yolo1_three_stage_curves.py",
    "g3_double_aug_2x2.py",
    "c1_loss_curves.py",
    "cm1_confusion_matrices.py",
    "y1_yolo1_test_results.py",
    "y2_cross_task_sdg.py",
]

here = os.path.dirname(os.path.abspath(__file__))
for s in scripts:
    print(f"\n=== running {s} ===")
    r = subprocess.run([sys.executable, os.path.join(here, s)])
    if r.returncode != 0:
        print(f"FAILED: {s}")
        sys.exit(r.returncode)

print("\nAll charts generated.")
