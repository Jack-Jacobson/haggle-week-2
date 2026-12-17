# Generates folder with a screenshot every second of a video, shrunk down
import json
import sys
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import time

import cv2
import numpy

SIZE = (160, 90) # side of each screenshot
WORKERS = 10 # How many videos to work simutaniously 

VIDEOS = Path("videos")
FRAMES = Path("frames")

def download(url, path):
    """download vido from URL"""
    request = urllib.request.Request(url, headers={"USER-AGENT": "Mozilla/5.0"})
    part = path.with_suffix(".part")
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as file:
        while chunk := response.read(1_000_000):
            file.write(chunk)
    part.replace(path)

def read_frames(path, duration):
    """Take one small picture every second"""
    seconds = math.ceil(duration)
    video = cv2.VideoCapture(str(path))
    pictures = []
    try:
        while len(pictures) < seconds and video.grab():
            now = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if now < min(len(pictures) + 0.5, duration - 0.2):
                continue
            ok, image = video.retrieve()
            if not ok:
                continue
            while len(pictures) < seconds and now >= min(len(pictures) + 0.5, duration - 0.2):
                pictures.append(cv2.resize(image, SIZE, interpolation=cv2.INNER_AREA))
    finally:
        video.release()
    if last is None:
        raise ValueError("couldnt read shi")
    missing = seconds - len(pictures)
    pictures += [pictures[-1]] * missing
    return numpy.stack(pictures), missing

def remove(path):
    """Delete a file, retrys in event of an issue"""
    for _ in range(10):
        try:
            path.unlink()
            return
        except PermissionError:
            time.sleep(1)
    print("Could not delete", path, "- leaving it for later")


def process(video):
    """Compresses a small frame view, optimized"""
    output = FRAMES / (video["id"] + ".npz")
    if output.exists():
        return 0
    path = VIDEOS / (video["id"] + Path(video["video_url"]).suffix)

    if not path.exists():
        download(video["video_url"], path)
    frames, missing = read_frames(path, video["duration"])
    part = FRAMES / (video["id"] + ".part")
    with open(part, "wb") as file:
        numpy.savez_compressed(file, frames=frames)
    part.replace(output)
    remove(path)
    return missing

def main():
    start = time.perf_counter()
    # AI ASSISTED:
    videos = json.loads(Path("train.json").read_text())
    if len(sys.argv) > 1:
        count = int(sys.argv[1])
    else:
        count = len(videos)
    
    selected = videos[:count]
    already_complete = [
        video for video in selected
        if (FRAMES / (video["id"] + ".npz")).exists()
    ]
    pending = [
        video for video in selected
        if not (FRAMES / (video["id"] + ".npz")).exists()
    ]

    failed = short = 0
    processing_start = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
         jobs = {pool.submit(process, v): v for v in pending}
         for done, job in enumerate(as_completed(jobs), 1):
            try:
                if job.result() > 2:
                    short += 1
            except Exception as error:
                failed += 1
                print(jobs[job]["id"], "FAILED:", error)
            if done % 10 == 0 or done == len(jobs):
                elapsed = time.perf_counter() - processing_start
                remaining_jobs = len(jobs) - done
                estimate = round(elapsed / done * remaining_jobs) if done else "calculating"
                print(done, "of", len(jobs), "pending videos done,", len(already_complete), "already complete,", failed, "failed,", short, "shorter than expected; estimated time remaining:", estimate, "seconds")

    size = sum(p.stat().st_size for p in FRAMES.glob("*.npz"))
    print("Pictures take up", round(size / 1e9, 2), "GB")
    print("Total time:", round(time.perf_counter() - start, 2), "seconds")

if __name__ == "__main__":
    main()