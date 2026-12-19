import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from features import make_features

CACHE = Path("cache")


def overlap(a, b):
    return sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)


def f1(actual, predicted):
    found = sum(overlap(a, p) for a, p in zip(actual, predicted))
    total = sum(e - s for v in actual + predicted for s, e in v)
    return 2 * found / total if total else 1.0


def to_segments(flags, duration):
    """[False, True, True, False] becomes [[1, 3]]."""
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


def one_video(v):
    frames = np.load(Path("frames", v["id"] + ".npz"))["frames"]
    X = make_features(frames, v["duration"])
    y = np.array([overlap([[i, i + 1]], v["segments"]) >= 0.5 for i in range(len(frames))])
    return X, y


def load_data(videos):
    """Feature numbers are saved in cache/ and only rebuilt if features.py or the video list changes."""
    CACHE.mkdir(exist_ok=True)
    stamp = hashlib.md5(Path("features.py").read_bytes() + "".join(v["id"] for v in videos).encode()).hexdigest()
    cache_file = CACHE / "features.joblib"
    if cache_file.exists():
        saved = joblib.load(cache_file)
        if saved["stamp"] == stamp:
            print("Loaded saved features (features.py hasn't changed)")
            return saved["X"], saved["y"]

    print("Making features on all your cores. This takes a while...")
    results = Parallel(n_jobs=-2, verbose=5)(delayed(one_video)(v) for v in videos)
    X = [r[0] for r in results]
    y = [r[1] for r in results]
    joblib.dump({"stamp": stamp, "X": X, "y": y}, cache_file)
    return X, y


def main():
    videos = json.loads(Path("train.json").read_text())
    videos = [v for v in videos if Path("frames", v["id"] + ".npz").exists()]
    print("Using", len(videos), "videos")

    X_list, y_list = load_data(videos)
    lengths = [len(rows) for rows in X_list]
    people = np.concatenate([[v["person"]] * n for v, n in zip(videos, lengths)])
    X, y = np.vstack(X_list), np.concatenate(y_list)

    def new_model():
        """Three models, ecah look at a random half of the features"""
        return [HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=300, max_leaf_nodes=31,
            min_samples_leaf=200, l2_regularization=1.0, max_features=0.5,
            early_stopping=False, random_state=seed) for seed in (0, 1, 2)]
        
    def fit(models, X, y):
        return [m.fit(X, y) for m in models]
    
    def predict(models, X):
        return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)

    guess = np.zeros(len(y))
    for number, (learn, test) in enumerate(GroupKFold(5).split(X, y, people), 1):
        print("Round", number, "of 5")
        guess[test] = predict(fit(new_model(), X[learn], y[learn]), X[test])

    guesses = np.split(guess, np.cumsum(lengths)[:-1])
    actual = [v["segments"] for v in videos]

    results = []
    for cutoff in np.arange(0.02, 0.62, 0.02):
        predicted = [to_segments(g >= cutoff, v["duration"]) for g, v in zip(guesses, videos)]
        results.append((f1(actual, predicted), cutoff))
    score, cutoff = max(results)

    everything = [[[0, v["duration"]]] for v in videos]
    print("Flag everything:", round(f1(actual, everything), 3))
    print("Your model:     ", round(score, 3), "at cutoff", round(float(cutoff), 2))

    joblib.dump({"ids": [v["id"] for v in videos], "guesses": guesses, "cutoff": float(cutoff)},
                CACHE / "oof.joblib")

    print("Training the final model on all videos...")
    joblib.dump({"model": fit(new_model(), X, y), "cutoff": float(cutoff)}, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()