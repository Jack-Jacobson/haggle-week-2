"""Tries smoothing the model's guesses before applying the cutoff. Needs cache/oof.joblib from train.py."""
import json
from pathlib import Path

import joblib
import numpy as np

from train import f1, to_segments


def smooth(g, radius):
    """Average each second's probability with the `radius` seconds on each side."""
    if radius == 0:
        return g
    total = np.concatenate([[0], np.cumsum(g)])
    i = np.arange(len(g))
    start = np.maximum(i - radius, 0)
    end = np.minimum(i + radius + 1, len(g))
    return (total[end] - total[start]) / (end - start)


def main():
    data = joblib.load("cache/oof.joblib")
    by_id = {v["id"]: v for v in json.loads(Path("train.json").read_text())}
    videos = [by_id[i] for i in data["ids"]]
    actual = [v["segments"] for v in videos]

    best = (0, None, None)
    for radius in [0, 1, 2, 3, 5, 8, 12]:
        smoothed = [smooth(g, radius) for g in data["guesses"]]
        scores = []
        for cutoff in np.arange(0.10, 0.52, 0.04):
            predicted = [to_segments(g >= cutoff, v["duration"]) for g, v in zip(smoothed, videos)]
            scores.append((f1(actual, predicted), cutoff))
        score, cutoff = max(scores)
        print(f"smoothing radius {radius:>2}: best F1 {score:.3f} at cutoff {cutoff:.2f}")
        if score > best[0]:
            best = (score, radius, cutoff)

    print(f"\nBest: F1 {best[0]:.3f} with radius {best[1]} and cutoff {best[2]:.2f}")


if __name__ == "__main__":
    main()