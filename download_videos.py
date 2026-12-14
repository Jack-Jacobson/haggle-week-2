import sys
import random
import json
import urllib.request
from pathlib import Path


if len(sys.argv) > 1:
    count = int(sys.argv[1])
else:
    count = 30

videos = json.loads(Path("train.json").read_text())
random.seed(0)

random.shuffle(videos)

folder = Path("videos")

sizes = []
for i, video in enumerate(videos[:count], 1):
    url = video["video_url"]
    path = folder / (video["id"] + Path(url).suffix)
    if not path.exists():
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
        except Exception as error:
            print(i, video["id"], "FAILED:", error)
            continue
        part = folder / (video["id"] + ".part")
        part.write_bytes(data)
        part.rename(path)
    sizes.append(path.stat().st_size)
    print(i, "of", count, path.name)

if sizes:
    average = sum(sizes) / len(sizes)
    print("Got", len(sizes), "videos")
    print("All", len(videos), "would be about", round(average * len(videos) / 1e9, 1), "GB")