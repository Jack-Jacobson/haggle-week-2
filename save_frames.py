"""Save one 448 px wide JPEG per second for every training video. Safe to stop and restart."""
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import joblib

from prepare import download, remove

STORE = Path("C:/haggle_frames")      # outside OneDrive, so it doesn't try to upload it all
WORKERS = 4


def read_jpegs(path, duration):
    """Same frame timing as prepare.py, but bigger pictures."""
    seconds = math.ceil(duration)
    video, out = cv2.VideoCapture(str(path)), []
    try:
        while len(out) < seconds and video.grab():
            now = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if now < min(len(out) + 0.5, duration - 0.2):
                continue
            ok, image = video.retrieve()
            if not ok:
                continue
            h, w = image.shape[:2]
            image = cv2.resize(image, (448, round(h * 448 / w)), interpolation=cv2.INTER_AREA)
            jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            while len(out) < seconds and now >= min(len(out) + 0.5, duration - 0.2):
                out.append(jpeg)
    finally:
        video.release()
    if not out:
        raise ValueError("no readable frames")
    return out + [out[-1]] * (seconds - len(out))


def process(v):
    path = STORE / (v["id"] + Path(v["video_url"]).suffix)
    for attempt in range(6):
        if path.exists():
            break
        try:
            download(v["video_url"], path)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt + random.random())
    jpegs = read_jpegs(path, v["duration"])
    part = STORE / (v["id"] + ".tmp")
    joblib.dump(jpegs, part)
    part.replace(STORE / (v["id"] + ".joblib"))
    remove(path)


def main():
    STORE.mkdir(exist_ok=True)
    videos = json.loads(Path("train.json").read_text())
    todo = [v for v in videos if not (STORE / (v["id"] + ".joblib")).exists()]
    if len(sys.argv) > 1:
        todo = todo[:int(sys.argv[1])]
    print(len(todo), "videos to do")
    start, failed = time.time(), 0
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(process, v): v["id"] for v in todo}
        for done, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                failed += 1
                print(jobs[job], "FAILED:", job.exception(), flush=True)
            if done % 5 == 0 or done == len(jobs):
                left = (time.time() - start) / done * (len(jobs) - done) / 60
                print(f"{done}/{len(jobs)} done, {failed} failed, about {left:.0f} min left", flush=True)
    saved = list(STORE.glob("*.joblib"))
    size = sum(p.stat().st_size for p in saved) / 1e9
    print(f"{len(saved)} videos saved, {size:.2f} GB")


if __name__ == "__main__":
    main()