"""CLIP numbers for the left and right of the screen, every 2 seconds. Safe to restart."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import open_clip
import torch

STORE = Path("C:/haggle_frames")
OUT = STORE / "sides.joblib"
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def tiles(video_id):
    out = []
    for jpeg in joblib.load(STORE / (video_id + ".joblib"))[::2]:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        side = min(image.shape[:2])
        for part in (image[:side, :side], image[-side:, -side:]):
            out.append(cv2.resize(part, (224, 224), interpolation=cv2.INTER_AREA)[..., ::-1])
    return np.stack(out)


def save(done):
    part = OUT.with_suffix(".tmp")
    joblib.dump(done, part)
    part.replace(OUT)


@torch.no_grad()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch can't see your GPU")
    model = open_clip.create_model("ViT-B-32", pretrained="laion2b_s34b_b79k").cuda().eval()
    mean, std = MEAN.cuda(), STD.cuda()
    done = joblib.load(OUT) if OUT.exists() else {}
    ids = [v["id"] for v in json.loads(Path("train.json").read_text())]
    todo = [i for i in ids if i not in done and (STORE / (i + ".joblib")).exists()]
    print(len(done), "already done,", len(todo), "to do")
    start = time.time()
    with ThreadPoolExecutor(12) as pool:
        for at in range(0, len(todo), 24):
            group = todo[at:at + 24]
            pictures = list(pool.map(tiles, group))
            flat, results = np.concatenate(pictures), []
            for b in range(0, len(flat), 256):
                x = torch.from_numpy(flat[b:b + 256].copy()).cuda().permute(0, 3, 1, 2).float() / 255
                with torch.autocast("cuda", dtype=torch.float16):
                    results.append(model.encode_image((x - mean) / std).float().cpu().numpy())
            results = np.concatenate(results).astype(np.float16)
            for i, E in zip(group, np.split(results, np.cumsum([len(p) for p in pictures])[:-1])):
                done[i] = E.reshape(-1, 2, 512)
            count = at + len(group)
            if (at // 24) % 20 == 19:
                save(done)
                left = (time.time() - start) / count * (len(todo) - count) / 60
                print(f"{count}/{len(todo)}, about {left:.0f} min left", flush=True)
    save(done)
    print("Saved", len(done), "videos")


if __name__ == "__main__":
    main()