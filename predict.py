"""AI ASSISTED, MOSTLY COPY AND PASTED FROM OTHER FILES"""

import csv
import sys
from pathlib import Path

import cv2
import joblib
import numpy
from joblib import Parallel, delayed

from features import make_features

HERE = Path(__file__).resolve().parent
SIZE = (160, 90)
RADIUS = 3
CUTOFF = 0.18

def smooth(g, radius):
    """Average each second's probability with the `radius` seconds on each side."""
    if radius == 0:
        return g
    total = numpy.concatenate([[0], numpy.cumsum(g)])
    i = numpy.arange(len(g))
    start = numpy.maximum(i - radius, 0)
    end = numpy.minimum(i + radius + 1, len(g))
    return (total[end] - total[start]) / (end - start)
 
def to_segments(flags, duration):
    segments = []
    for i, flag in enumerate(flags):
        if not flag or i >= duration:
            continue
        end = min(i + 1, duration)
        if segments and segments[-1][1] == i:
            segments[-1][1] = end
        else:
            segments.append([i, end])
    return segments
 
 
def load_frames(folder, count):
    pictures = []
    for i in range(count):
        image = cv2.imread(str(folder / f"{i:06d}.jpg"))
        if image is None:
            if not pictures:
                raise ValueError(f"no readable frames in {folder}")
            pictures.append(pictures[-1])       # missing second: repeat the last one
        else:
            pictures.append(cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA))
    return numpy.stack(pictures)
 
 
def features_for(video, test_dir):
    count = int(video["frames"])
    frames = load_frames(test_dir / "frames" / video["id"], count)
    return make_features(frames, float(video["duration"]))
 
 
def main():
    test_dir = HERE / "test"
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "predictions.csv"
    with open(test_dir / "videos.csv", newline="") as file:
        videos = list(csv.DictReader(file))
 
    model = joblib.load(HERE / "model.joblib")["model"]
    if not isinstance(models, list):
        models = [models]
 
    def run(video):
        try:
            X = features_for(video, test_dir)
            guess = numpy.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
            flags = smooth(guess, RADIUS) >= CUTOFF
            return to_segments(flags, float(video["duration"]))
        except Exception as error:          # never let one bad video sink the whole run
            print("skipping", video["id"], error, file=sys.stderr)
            return []
 
    results = Parallel(n_jobs=-1)(delayed(run)(v) for v in videos)
 
    with open(out_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "start", "end"])
        for video, segments in zip(videos, results):
            for start, end in segments:
                writer.writerow([video["id"], start, end])
    print(f"Wrote {out_path} for {len(videos)} videos")
 
 
if __name__ == "__main__":
    main()
