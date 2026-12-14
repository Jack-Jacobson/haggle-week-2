from pathlib import Path
import cv2
import numpy as np

video_id = input("Enter video ID: ").strip()
source = Path("frames") / f"{video_id}.npz"
output = Path("preview")
output.mkdir(exist_ok=True)

frames = np.load(source)["frames"]
for i, frame in enumerate(frames):
    cv2.imwrite(str(output / f"{source.stem}_{i:03}.png"), frame)

print(f"Saved {len(frames)} images to {output}")