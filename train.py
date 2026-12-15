import json
from pathlib import Path

import joblib
import numpy
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from features import make_features

# Scoring code from site
def overlap(a, b):
    return sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)

def f1(actual, predicted):
    found = sum(overlap(a, p) for a, p in zip(actual, predicted))
    total = sum(e-s for v in actual + predicted for s, e in v)
    return 2 * found / total if total else 1.0

def to_segments(flags, duration):
    segments = []
    for i, flag in enumerate(flags):
        if not flag or i >= duration:
            continue
        end = min(i+1, duration)
        if segments and segments[-1][1] == i:
            segments[-1][1] = end
        else:
            segments.append([i, end])

    return segments

def main():
    videos = json.loads(Path("train.json").read_text())
    videos = [v for v in videos if Path("frames", v["id"] + ".npz").exists()]
    print("Using", len(videos), "videos. featurifying")

    X, y, people = [], [], []
    for v in videos:
        frames = numpy.load(Path("frames", v["id"] + ".npz"))["frames"]
        X.append(make_features(frames, v["duration"]))
        y.append(numpy.array([overlap([[i, i+1]], v["segments"]) >= 0.5 for i in range(len(frames))]))
        people += [v["person"]] * len(frames)

    lengths = [len(rows) for rows in X]
    X, y = numpy.vstack(X), numpy.concatenate(y)

    def new_model():
        return HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=300, max_leaf_nodes=31,
            min_samples_leaf=200, l2_regularization=1.0,
            early_stopping=False, random_state=0)

    guess = numpy.zeros(len(y))
    for number, (learn, test) in enumerate(GroupKFold(5).split(X, y, people), 1):
        print("Round", number, "of 5")
        model = new_model().fit(X[learn], y[learn])
        guess[test] = model.predict_proba(X[test])[:, 1]

    guesses = numpy.split(guess, numpy.cumsum(lengths)[:-1])
    actual = [v["segments"] for v in videos ]

    # Test how sure model should be before it flags
    results = []
    for cutoff in numpy.arange(0.02, 0.62, 0.02):
        predicted = [to_segments(g >= cutoff, v["duration"]) for g, v in zip(guesses, videos)]
        results.append((f1(actual, predicted), cutoff))
    score, cutoff = max(results)

    everything = [[[0, v["duration"]]] for v in videos]
    print("Flag everything:", round(f1(actual, everything), 3))
    print("Your model:     ", round(score, 3), "at cutoff", round(float(cutoff), 2))

    print("Training the final model on all videos...")
    joblib.dump({"model": new_model().fit(X, y), "cutoff": float(cutoff)}, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()