"""AI ASSISTED. Tree models on pixel and CLIP features, averaged, smoothed, then cut off."""
import csv
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy
from joblib import Parallel, delayed

from clip_parts import encode_sides, load_clip, team_extra
from extra import extra_features
from features import make_features

HERE = Path(__file__).resolve().parent
SIZE = (160, 90)
RADIUS = 3
CUTOFF = 0.21
TEAM_SHARE = 1.0       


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

def fill_freezes(chance, X):
    flags = chance >= CUTOFF
    quiet = numpy.concatenate([[False], X[:, 111] < 0.001, [False]]).astype(int)
    step =numpy.diff(quiet)
    for start, end in zip(numpy.where(step == 1)[0], numpy.where(step == -1)[0]):
        if end-start >= 10 and chance[start:end].mean()>= 0.15:
            flags[start:end] = True
    return flags

def load_frames(folder, count):
    pictures = []
    for i in range(count):
        image = cv2.imread(str(folder / f"{i:06d}.jpg"))
        if image is None:
            if not pictures:
                raise ValueError(f"no readable frames in {folder}")
            pictures.append(pictures[-1])     
        else:
            pictures.append(cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA))
    return numpy.stack(pictures)


def features_for(video, test_dir):
    try:
        frames = load_frames(test_dir / "frames" / video["id"], int(video["frames"]))
        return (make_features(frames, float(video["duration"])), *extra_features(frames), frames[::2])
    except Exception as error:
        print("skipping", video["id"], repr(error), file=sys.stderr)
        return None


def chance(model, X):
    return model.predict_proba(X)[:, 1]


def old_blend(models, X, where, layout):
    return numpy.mean([
        chance(models["A"], X),
        numpy.clip(models["W"].predict(X), 0, 1),
        numpy.mean([chance(m, X) for m in models["PB"]], axis=0),
        chance(models["where"], numpy.hstack([X, where])),
        chance(models["layout"], numpy.hstack([X, layout])),
    ], axis=0)


def mix(preds):
    p = numpy.clip(preds, 1e-6, 1 - 1e-6)
    return 1 / (1 + numpy.exp(-numpy.log(p / (1 - p)).mean(axis=0)))


def team_blend(team, X):
    preds = numpy.array([chance(team["sides"], X), chance(team["seed"], X), numpy.mean([chance(m, X) for m in team["PB"]], axis=0), chance(team["hgb"], X), chance(team["cat"], X)])
    p = numpy.clip(preds, 1e-6, 1- 1e-6)
    weights = numpy.array([0.2, 0.3, 0.0, 0.3, 0.2])
    return 1/(1+numpy.exp(-(weights @ numpy.log(p/(1-p)))))

def main():
    test_dir = HERE / "test"
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "predictions.csv"
    saved = joblib.load(HERE / "model.joblib")
    if "team" not in saved:
        raise SystemExit("model.joblib is the old kind: run train_sides.py")
    with open(test_dir / "videos.csv", newline="") as file:
        videos = list(csv.DictReader(file))
    emb = numpy.load(test_dir / "embeddings.npz")
    known = set(emb.files)
    missing = sum(v["id"] not in known for v in videos)
    if missing > 0.05 * len(videos):
        raise SystemExit(f"{missing} of {len(videos)} videos have no embedding")
    net = load_clip()

    good, tiles, seconds = [], 0, 0.0
    with Parallel(n_jobs=-1) as pool:
        for at in range(0, len(videos), 64):         
            group = videos[at:at + 64]
            for v, made in zip(group, pool(delayed(features_for)(v, test_dir) for v in group)):
                if made is None:
                    continue
                X, where, layout, frames = made
                began = time.time()
                sides = encode_sides(net, frames)
                seconds += time.time() - began
                tiles += 2 * len(frames)
                extra = team_extra(emb[v["id"]] if v["id"] in known else None, sides, len(X),
                                   float(v["duration"]), saved["pca_centre"], saved["pca_sides"])
                good.append((v, X, where, layout, extra))
            print(f"{at + len(group)}/{len(videos)} videos read", flush=True)
    failed = len(videos) - len(good)
    if not good or failed > 0.05 * len(videos):
        raise SystemExit(f"{failed} of {len(videos)} videos failed, see the errors above")
    print(f"CLIP: {tiles / seconds:.0f} tiles a second. The full hidden set would take about "
          f"{96_500 * seconds / tiles / 60:.0f} min")

    X, where, layout, extra = (numpy.vstack([g[k] for g in good]) for k in range(1, 5))
    guess = team_blend(saved["team"], numpy.hstack([X, extra]))
    if TEAM_SHARE < 1:
        guess = TEAM_SHARE * guess + (1 - TEAM_SHARE) * old_blend(saved["blend"], X, where, layout)
    guesses = numpy.split(guess, numpy.cumsum([len(g[1]) for g in good])[:-1])

    rows = 0
    with open(out_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "start", "end"])
        for (video, pixels, *_), g in zip(good, guesses):
            flags = fill_freezes(smooth(g, RADIUS), pixels)
            flags[:3] = numpy.logical_or.accumulate(flags[:3][::-1])[::-1]
            flags[-3:] = numpy.logical_or.accumulate(flags[-3:])
            for start, end in to_segments(flags, float(video["duration"])):
                writer.writerow([video["id"], start, end])
                rows += 1
    print(f"Wrote {rows} stretches for {len(good)} videos ({failed} failed)")


if __name__ == "__main__":
    main()