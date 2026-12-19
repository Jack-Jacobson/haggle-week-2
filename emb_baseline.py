"""Train based on the embeddings, compare to existing model"""

import json
import sys
from pathlib import Path

import joblib
import numpy
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold 
from sklearn.decomposition import PCA

from features import rolling_mean
from train import f1, overlap, to_segments
from tune import smooth

PATH = "embeddings.npz"
COMPONENTS = 64

def unit(x):
    return x / (numpy.linalg.norm(x, axis=1, keepdims=True) + 1e-6)

def distance_features(E):
    """How far each second is from the usual in the video, from its neighbors, and from each second before and after it"""
    n = len(E)
    usual = unit(numpy.median(E, axis=0, keepdims = True))
    cols = [1 - (E @usual.T)[:, 0]]
    for r in (10, 30):
        cols.append(1 - (E * unit(rolling_mean(E, r))).sum(axis=1))
    i = numpy.arange(n)
    for k in (3, 10, 30):
        cols.append(1 - (E * E[numpy.maximum(i - k, 0)]).sum(axis=1))
        cols.append(1 - (E * E[numpy.minimum(i + k, n-1)]).sum(axis=1))
    return numpy.column_stack(cols)

# AI ASSISTED (just this func):
def make_embedding_features(E, pca, duration):
    """
    CREATES EMBEDDING FOR EACH SECOND WITH:
    - Seconds since start
    - Second left
    - Percent Completed,
    - Total Duration
    """
    E = unit(E.astype(numpy.float32))
    n = len(E)
    P = pca.transform(E).astype(numpy.float32)
    dist = distance_features(E)
    position = numpy.column_stack([numpy.arange(n), numpy.arange(n)[::-1], numpy.arange(n) / n, numpy.full(n, duration)])

    return numpy.hstack([
        P,
        rolling_mean(P, 5),
        rolling_mean(P, 15),
        numpy.tile(P[:, :16].mean(axis=0), (n, 1)),
        dist,
        rolling_mean(dist, 5),
        rolling_mean(dist, 15),
        numpy.tile(dist.mean(axis=0), (n, 1)),
        position,
    ]).astype(numpy.float32)

def best_score(guesses, videos, actual, radii=(0, 2, 3, 5)):
    best = (0, None, None)
    for radius in radii:
        sm = [smooth(g, radius) for g in guesses]
        for cutoff in numpy.arange(0.10, 0.52, 0.02):
            predicted = [to_segments(g >= cutoff, v["duration"]) for g, v, in zip(sm,videos)]
            score = f1(actual, predicted)
            if score > best[0]:
                best = (score, radius, cutoff)
    return best

def main():
    emb = numpy.load(PATH)
    by_id = {v["id"]: v for v in json.loads(Path("train.json").read_text())}
    videos = [by_id[k] for k in emb.files if k in by_id and len(emb[k]) > 0]
    E_list = [emb[v["id"]] for v in videos]

    sample = numpy.vstack([unit(E.astype(numpy.float32))[::5] for E in E_list])
    pca = PCA(COMPONENTS, random_state=0).fit(sample[:150_000])
    print(f"PCA has {pca.explained_variance_ratio_.sum():.0%} of the variation in {COMPONENTS}")
    X_list = [make_embedding_features(E, pca, v["duration"]) for E, v in zip(E_list, videos)]
    y_list = [numpy.array([overlap([[i, i + 1]], v["segments"]) >= 0.5 for i in range(len(E))]) for E, v in zip(E_list, videos)]
    lengths = [len(x) for x in X_list] 
    people = numpy.concatenate([[v["person"]] * n for v, n in zip(videos, lengths)])
    X, y = numpy.vstack(X_list), numpy.concatenate(y_list)
    print("Feature table:", X.shape)

    # AI ASSISTED:
    def new_model():
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
            min_samples_leaf=100, l2_regularization=1.0,
            early_stopping=False, random_state=0)
        
    guess = numpy.zeros(len(y))
    for number, (learn, test) in enumerate(GroupKFold(5).split(X, y, people), 1):
        print("Round", number, "of 5")
        guess[test] = new_model().fit(X[learn], y[learn]).predict_proba(X[test])[:, 1]
    guesses = numpy.split(guess, numpy.cumsum(lengths)[:-1])
    actual = [v["segments"] for v in videos]

    print("\n Embedding Model")
    score, radius, cutoff = best_score(guesses, videos, actual)
    print(f"F1 {score:.3f} with smoothing radius {radius}, cutoff {cutoff:.2f}")

    old = Path("cache/oof.joblib")
    if old.exists():
        data = joblib.load(old)
        pos = {i: k for k, i in enumerate(data["ids"])}
        keep = [k for k, v in enumerate(videos) if v["id"] in pos]
        if keep:
            vids = [videos[k] for k in keep]
            old_guess = [numpy.asarray(data["guesses"][pos[v["id"]]]) for v in vids]
            s, r, c = best_score(old_guess, vids, [v["segments"] for v in vids])
            print(f"\nPixel models on the same videos:")
            print(f"F1 {s:.3f} with smoothing radius {r}, cutoff {c:.2f}")

            def fit_length(g, n):
                g = numpy.asarray(g)
                if len(g) >= n:
                    return g[:n]
                return numpy.concatenate([g, numpy.full(n - len(g), g[-1])])

            both = [(fit_length(guesses[k], len(old_guess[j])) + old_guess[j]) / 2 for j, k in enumerate(keep)]

            s, r, c = best_score(both, vids, [v["segments"] for v in vids])
            print(f"\n Average: \nF1 {s:.3f} with smoothing {r}, cutoff {c:.2f}")

    Path("cache").mkdir(exist_ok=True)
    joblib.dump({"ids": [v["id"] for v in videos], "guesses": guesses, "cutoff": float(cutoff)}, "cache/oof_emb.joblib")
    print("\nSaved cache")

if __name__ == "__main__":
    main()
