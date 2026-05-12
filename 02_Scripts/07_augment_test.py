"""
07_augment_test.py — Sim-to-Real Augmentation Visual Test

Samples images from 06_Raw_Output/images/ and renders a side-by-side comparison
(original | YOLO1 no-aug | YOLO2 Sim-to-Real aug) for visual inspection.
Output: 06_Raw_Output/images_enhancement_test/
"""

import cv2
import numpy as np
import os
import glob
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

INPUT_DIR  = os.path.join(PROJECT_ROOT, "06_Raw_Output", "images")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "06_Raw_Output", "images_enhancement_test")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SAMPLE_COUNT = 6


# ==========================================
# 效果函式
# ==========================================

def add_motion_blur(img, size=3, angle=15):
    """手持晃動 / 快門速度不足"""
    kernel = np.zeros((size, size))
    kernel[size // 2, :] = 1.0 / size
    M = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1)
    kernel = cv2.warpAffine(kernel, M, (size, size))
    return cv2.filter2D(img, -1, kernel)


def add_gaussian_blur(img, ksize=5):
    """鏡頭失焦 / ROI 放大模糊"""
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def add_vignette(img, strength=0.45):
    """四角光量衰減（鏡頭暈影）"""
    h, w = img.shape[:2]
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - w / 2) ** 2 + (Y - h / 2) ** 2)
    mask = 1 - strength * (dist / np.sqrt((w / 2) ** 2 + (h / 2) ** 2)) ** 2
    mask = np.clip(mask, 0, 1)
    return np.clip(img * mask[:, :, np.newaxis], 0, 255).astype(np.uint8)


def add_gaussian_noise(img, strength=5):
    """感光元件熱噪點"""
    noise = np.random.normal(0, strength, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


# ==========================================
# 兩套增強組合
# ==========================================

def yolo1_augment(img):
    """
    YOLO1 全圖增強：極微量 motion blur
    模擬：手持鏡頭對著紙箱的輕微抖動
    """
    return add_motion_blur(img, size=3, angle=15)


def yolo2_augment(img):
    """
    對齊 Acer Nitro AN515 720p webcam：
      冷色偏移 + 對比壓縮 + ksize=3 blur + JPEG q72 + noise=4
    """
    b, g, r = cv2.split(img.astype(np.int32))
    r = np.clip(r - 6,  0, 255)
    b = np.clip(b + 10, 0, 255)
    img = cv2.merge([b.astype(np.uint8), g.astype(np.uint8), r.astype(np.uint8)])
    img = np.clip(img.astype(np.float32) * 0.90 + 13, 0, 255).astype(np.uint8)
    img = add_gaussian_blur(img, ksize=3)
    _, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 72])
    img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    noise = np.random.normal(0, 4, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


# ==========================================
# 主程式：生成比較圖（原圖 | YOLO1 | YOLO2）
# ==========================================

def make_labeled_panel(img, label, H, W, label_h=28):
    panel = np.zeros((H + label_h, W, 3), dtype=np.uint8)
    panel[label_h:, :] = img
    cv2.putText(panel, label, (4, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 230, 255), 1, cv2.LINE_AA)
    return panel


img_paths = sorted(glob.glob(os.path.join(INPUT_DIR, "*.png")))[:SAMPLE_COUNT]
if not img_paths:
    print(f"找不到圖片：{INPUT_DIR}")
    sys.exit(1)

print(f"處理 {len(img_paths)} 張測試圖...")

for img_path in img_paths:
    base = os.path.splitext(os.path.basename(img_path))[0]
    img = cv2.imread(img_path)
    if img is None:
        continue
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    H, W = img.shape[:2]

    panels = [
        make_labeled_panel(img,                "原圖 (Blender)",              H, W),
        make_labeled_panel(yolo1_augment(img), "YOLO1: Motion Blur",          H, W),
        make_labeled_panel(yolo2_augment(img), "YOLO2: Vignette+Blur+Noise",  H, W),
    ]

    grid = np.hstack(panels)
    out_path = os.path.join(OUTPUT_DIR, f"{base}_compare.jpg")
    cv2.imwrite(out_path, grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"  -> {out_path}")

print(f"\n完成！比較圖存於: {OUTPUT_DIR}")
print("增強策略：")
print("  YOLO1: motion blur size=3, angle=15  (極微量，模擬手持抖動)")
print("  YOLO2: vignette=0.45 + blur ksize=5 + noise=5  (模擬 ROI 放大後畫質降級)")
