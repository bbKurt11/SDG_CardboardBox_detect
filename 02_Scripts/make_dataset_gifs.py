"""
Generate three showcase GIFs for the README:
  1. render_images.gif  — Blender raw renders  (06_Raw_Output/images/)
  2. mask_passes.gif    — Object mask passes   (06_Raw_Output/masks/  *_The_Box.png)
  3. annotated.gif      — YOLO QA overlays     (06_Raw_Output/qa_visualization/yolo1/)

Output: 08_records/charts/conclusion_assets/gif/
"""

import os
import sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "08_records" / "charts" / "conclusion_assets" / "gif"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GIF_WIDTH   = 480   # px — keep GitHub-friendly
N_FRAMES    = 60    # frames per GIF
FRAME_MS    = 80    # ms per frame (≈12 fps)
LOOP        = 0     # 0 = infinite loop


def sample_files(folder: Path, pattern: str, n: int) -> list[Path]:
    files = sorted(folder.glob(pattern))
    if not files:
        sys.exit(f"[ERROR] No files matched {folder / pattern}")
    step = max(1, len(files) // n)
    return files[::step][:n]


def resize(img: Image.Image, width: int) -> Image.Image:
    ratio = width / img.width
    return img.resize((width, int(img.height * ratio)), Image.LANCZOS)


def save_gif(frames: list[Image.Image], path: Path, ms: int):
    palettised = []
    for f in frames:
        p = f.convert("P", palette=Image.ADAPTIVE, colors=128)
        palettised.append(p)
    palettised[0].save(
        path,
        save_all=True,
        append_images=palettised[1:],
        duration=ms,
        loop=LOOP,
        optimize=True,
    )
    mb = path.stat().st_size / 1_048_576
    print(f"  -> {path.name}  ({len(frames)} frames, {mb:.1f} MB)")


def make_gif(name: str, folder: Path, pattern: str):
    print(f"\n[{name}]  scanning {folder} ...")
    paths = sample_files(folder, pattern, N_FRAMES)
    print(f"  sampled {len(paths)} / {len(list(folder.glob(pattern)))} files")
    frames = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        frames.append(resize(img, GIF_WIDTH))
    out = OUT_DIR / f"{name}.gif"
    save_gif(frames, out, FRAME_MS)


if __name__ == "__main__":
    make_gif(
        "render_images",
        ROOT / "06_Raw_Output" / "images",
        "*.png",
    )
    make_gif(
        "mask_passes",
        ROOT / "06_Raw_Output" / "masks",
        "*_The_Box.png",
    )
    make_gif(
        "annotated",
        ROOT / "06_Raw_Output" / "qa_visualization" / "yolo1",
        "*.png",
    )
    print("\nDone. GIFs saved to:", OUT_DIR)
