"""AI ASSISTED. Averages five models, smooths, then applies a cutoff."""
import csv
import sys
from pathlib import Path

import cv2
import joblib
import numpy
from joblib import Parallel, delayed

from extra import extra_features
from features import make_features

HERE = Path(__file__).resolve().parent
SIZE = (160, 90)
RADIUS = 3
CUTOFF = 0.18


def smooth(g, radius):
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
    try:
        frames = load_frames(test_dir / "frames" / video["id"], int(video["frames"]))
        return (make_features(frames, float(video["duration"])), *extra_features(frames))
    except Exception as error:
        print("skipping", video["id"], repr(error), file=sys.stderr)
        return None


def blend(models, X, where, layout):
    return numpy.mean([
        models["A"].predict_proba(X)[:, 1],
        numpy.clip(models["W"].predict(X), 0, 1),
        numpy.mean([m.predict_proba(X)[:, 1] for m in models["PB"]], axis=0),
        models["where"].predict_proba(numpy.hstack([X, where]))[:, 1],
        models["layout"].predict_proba(numpy.hstack([X, layout]))[:, 1],
    ], axis=0)


def main():
    test_dir = HERE / "test"
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "predictions.csv"
    saved = joblib.load(HERE / "model.joblib")
    if "blend" not in saved:
        raise SystemExit("model.joblib is the old kind: run train_final.py")
    with open(test_dir / "videos.csv", newline="") as file:
        videos = list(csv.DictReader(file))

    made = Parallel(n_jobs=-1)(delayed(features_for)(v, test_dir) for v in videos)
    good = [(v, m) for v, m in zip(videos, made) if m is not None]
    failed = len(videos) - len(good)
    if not good or failed > 0.05 * len(videos):
        raise SystemExit(f"{failed} of {len(videos)} videos failed, see the errors above")

    X, where, layout = (numpy.vstack([m[k] for _, m in good]) for k in range(3))
    guess = blend(saved["blend"], X, where, layout)
    guesses = numpy.split(guess, numpy.cumsum([len(m[0]) for _, m in good])[:-1])

    rows = 0
    with open(out_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "start", "end"])
        for (video, _), g in zip(good, guesses):
            for start, end in to_segments(smooth(g, RADIUS) >= CUTOFF, float(video["duration"])):
                writer.writerow([video["id"], start, end])
                rows += 1
    print(f"Wrote {rows} stretches for {len(good)} videos ({failed} failed)")


if __name__ == "__main__":
    main()