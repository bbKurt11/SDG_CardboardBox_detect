"""
Convert annotated demo MP4s to README-friendly GIFs.
Takes first 10 s, samples every 5th frame, resizes to 360 px wide.

Output: 08_records/charts/conclusion_assets/gif/
"""

import cv2
from pathlib import Path
from PIL import Image

ROOT    = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "08_records" / "charts" / "conclusion_assets" / "gif"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GIF_WIDTH   = 360
FRAME_STEP  = 5     # sample every 5th frame  (30fps → ~6fps)
MAX_SECONDS = 10
FRAME_MS    = 160   # ms per frame
LOOP        = 0


def video_to_gif(mp4_path: Path):
    cap = cv2.VideoCapture(str(mp4_path))
    fps       = cap.get(cv2.CAP_PROP_FPS) or 30
    max_frame = int(fps * MAX_SECONDS)

    frames, idx = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok or idx >= max_frame:
            break
        if idx % FRAME_STEP == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            ratio = GIF_WIDTH / img.width
            img = img.resize((GIF_WIDTH, int(img.height * ratio)), Image.LANCZOS)
            frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))
        idx += 1
    cap.release()

    out = OUT_DIR / (mp4_path.stem + ".gif")
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_MS,
        loop=LOOP,
        optimize=True,
    )
    mb = out.stat().st_size / 1_048_576
    print(f"  {out.name}  ({len(frames)} frames, {mb:.1f} MB)")


if __name__ == "__main__":
    src = ROOT / "06_Raw_Output" / "predict_videos_output"
    for mp4 in sorted(src.glob("*_annotated.mp4")):
        print(f"\n[{mp4.name}]")
        video_to_gif(mp4)
    print("\nDone. GIFs saved to:", OUT_DIR)
