"""
08_train.py — Unified YOLO Training Script
==========================================
Trains either YOLO1 (box detection) or YOLO2 (defect detection).

Usage:
    python 08_train.py --target yolo1          # train YOLO1 with default settings
    python 08_train.py --target yolo2          # train YOLO2 with default settings
    python 08_train.py --target yolo1 --model yolov8s.pt   # upgrade to yolov8s
    python 08_train.py --target yolo1 --epochs 100 --batch 16  # override params
    python 08_train.py --target yolo1 --resume  # resume interrupted run

Hardware target: NVIDIA RTX 4050 (6 GB VRAM)
    YOLOv8n + batch=32 + amp=True  → ~3.5 GB VRAM  ✅ headroom OK
    YOLOv8s + batch=32 + amp=True  → ~3.8 GB VRAM  ✅ upgrade candidate (see CLAUDE.md)
"""

import argparse
import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# ── 每次新實驗只改這三行 ─────────────────────────────────
EXPERIMENT_NAME  = "production_v1_realonly_fair"  # 模型輸出資料夾
YOLO1_DATA_EXP   = "production_v1_5000"           # YOLO1 使用的 dataset 版本
YOLO2_DATA_EXP   = "production_v1_realonly"       # YOLO2 使用的 dataset 版本（沿用）
# ──────────────────────────────────────────────────────────

CONFIGS = {
    "yolo1": {
        "data"    : os.path.join(PROJECT_ROOT, "04_Dataset_YOLO1", YOLO1_DATA_EXP, "data.yaml"),
        "project" : os.path.join(PROJECT_ROOT, "07_Models", EXPERIMENT_NAME),
        "name"    : "yolo1",
        "desc"    : "YOLO1 — Cardboard Box Detection (full frame, class 0: The_Box)",
    },
    "yolo2": {
        "data"    : os.path.join(PROJECT_ROOT, "05_Dataset_YOLO2", YOLO2_DATA_EXP, "data.yaml"),
        "project" : os.path.join(PROJECT_ROOT, "07_Models", EXPERIMENT_NAME),
        "name"    : "yolo2",
        "desc"    : "YOLO2 — Defect Detection (ROI crop, class 0: Stain, class 1: Puncture)",
    },
}

def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO1 or YOLO2 model")
    parser.add_argument("--target", required=True, choices=["yolo1", "yolo2"],
                        help="Which model to train")
    parser.add_argument("--model",  default="yolov8n.pt",
                        help="Pretrained weights to start from (default: yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch",  type=int, default=32,
                        help="Batch size (RTX 4050: 32 for yolov8n, 16 for yolov8s safe)")
    parser.add_argument("--imgsz",  type=int, default=640)
    parser.add_argument("--amp",    action="store_true", default=True,
                        help="Mixed precision (saves ~30%% VRAM, on by default)")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--workers",type=int, default=4)
    parser.add_argument("--patience",type=int, default=50,
                        help="Early stopping patience (0 = disabled)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint in 07_Models/<target>/weights/last.pt")
    parser.add_argument("--device", default="0",
                        help="CUDA device id, or 'cpu' (default: 0)")
    parser.add_argument("--no-yolo-aug", dest="no_yolo_aug", action="store_true",
                        help="Disable Ultralytics built-in augmentation for YOLO2 "
                             "(use with production_v1_noaug dataset; turns off mosaic/erasing/hsv)")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg  = CONFIGS[args.target]

    # Validate data.yaml exists
    if not os.path.isfile(cfg["data"]):
        print(f"[ERROR] data.yaml not found: {cfg['data']}")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics not installed.")
        print("        Run: pip install ultralytics")
        sys.exit(1)

    print("=" * 60)
    print(cfg["desc"])
    print("=" * 60)
    print(f"  weights  : {args.model}")
    print(f"  data     : {cfg['data']}")
    print(f"  output   : {cfg['project']}/{cfg['name']}/")
    print(f"  epochs   : {args.epochs}")
    print(f"  batch    : {args.batch}")
    print(f"  imgsz    : {args.imgsz}")
    print(f"  amp      : {args.amp}")
    print(f"  patience : {args.patience}")
    print(f"  device   : {args.device}")
    print("=" * 60)

    print(f"  experiment: {EXPERIMENT_NAME}")
    print("=" * 60)

    # Resume logic: point to last.pt in existing run
    if args.resume:
        last_pt = os.path.join(cfg["project"], cfg["name"], "weights", "last.pt")
        if not os.path.isfile(last_pt):
            print(f"[ERROR] --resume specified but no checkpoint found at:\n  {last_pt}")
            sys.exit(1)
        print(f"[INFO] Resuming from {last_pt}")
        model = YOLO(last_pt)
        model.train(resume=True)
        return

    # --no-yolo-aug：關掉 Ultralytics 內建增強，避免與 05_cropper_yolo2 的 Sim-to-Real 增強雙重疊加
    # 僅對 YOLO2 有意義；YOLO1 不套用（本來也沒有 cropper 增強）
    extra_kwargs = {}
    if args.no_yolo_aug and args.target == "yolo2":
        extra_kwargs = dict(
            mosaic        = 0.0,   # 關掉 4 圖拼貼（ROI 小圖不適合）
            erasing       = 0.0,   # 關掉隨機遮蔽
            hsv_s         = 0.3,   # 降低彩度擾動（cropper 已做冷色偏移）
            hsv_v         = 0.2,   # 降低明度擾動
            auto_augment  = "",    # 關掉 randaugment
        )
        print("[INFO] --no-yolo-aug: Ultralytics augmentation reduced for YOLO2 no-aug control experiment")

    model = YOLO(args.model)
    model.train(
        data      = cfg["data"],
        project   = cfg["project"],
        name      = cfg["name"],
        epochs    = args.epochs,
        batch     = args.batch,
        imgsz     = args.imgsz,
        amp       = args.amp,
        workers   = args.workers,
        patience  = args.patience,
        device    = args.device,
        exist_ok  = True,          # overwrite same-name run without error
        plots     = True,          # save confusion matrix, PR curve, etc.
        save      = True,
        val       = True,
        **extra_kwargs,
    )

    best_pt = os.path.join(cfg["project"], cfg["name"], "weights", "best.pt")
    print("\n[DONE]")
    print(f"  Best weights → {best_pt}")
    print()
    print("  Next: run 09_predict.py for two-stage inference")
    print(f"  Or validate: yolo val model={best_pt} data={cfg['data']}")


if __name__ == "__main__":
    main()
