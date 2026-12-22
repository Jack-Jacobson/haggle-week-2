import json
from pathlib import Path

import joblib
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier

from clip_parts import team_extra, unit
from train import load_data


def light(seed):
    return LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=200,
                          reg_lambda=1.0, colsample_bytree=0.3, subsample=0.7, subsample_freq=1,
                          random_state=seed, verbose=-1)


def main():
    saved = joblib.load("model.joblib")
    assert "blend" in saved, "model.joblib is the old kind: run train_final.py first"
    videos = json.loads(Path("train.json").read_text())
    videos = [v for v in videos if Path("frames", v["id"] + ".npz").exists()]
    X_list, y_list = load_data(videos)
    y = np.concatenate(y_list).astype(int)
    people = np.repeat([v["person"] for v in videos], [len(x) for x in X_list])

    sides = joblib.load("C:/haggle_frames/sides_small.joblib")
    emb = np.load("embeddings.npz")
    known = set(emb.files)
    centre = {v["id"]: emb[v["id"]].astype(np.float32) for v in videos if v["id"] in known}
    centre = {k: e for k, e in centre.items() if len(e)}
    pca_centre = PCA(64, random_state=0).fit(np.vstack([unit(e)[::5] for e in centre.values()])[:150_000])
    pca_sides = PCA(32, random_state=0).fit(np.vstack([
        unit(sides[v["id"]][::4].reshape(-1, 512).astype(np.float32)) for v in videos])[:150_000])

    print("Making CLIP features...", flush=True)
    X = np.vstack([np.hstack([x, team_extra(centre.get(v["id"]), sides[v["id"]], len(x), v["duration"],
                                            pca_centre, pca_sides)]) for v, x in zip(videos, X_list)])
    print("Feature table:", X.shape, flush=True)

    team = {}
    print("1/5 LightGBM", flush=True)
    team["sides"] = light(0).fit(X, y)
    print("2/5 second seed", flush=True)
    team["seed"] = light(1).fit(X, y)
    print("3/5 person-bagging", flush=True)
    rng, names, team["PB"] = np.random.default_rng(0), np.unique(people), []
    for seed in range(4):
        rows = np.isin(people, rng.choice(names, int(0.6 * len(names)), replace=False))
        team["PB"].append(light(seed).fit(X[rows], y[rows]))
    print("4/5 scikit-learn", flush=True)
    team["hgb"] = HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=300, max_leaf_nodes=31, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=False, random_state=0).fit(X, y)
    print("5/5 CatBoost", flush=True)
    team["cat"] = CatBoostClassifier(iterations=800, learning_rate=0.05, depth=6, l2_leaf_reg=5, rsm=0.3,
                                     border_count=64, random_seed=0, verbose=0, allow_writing_files=False).fit(X, y)

    joblib.dump({"blend": saved["blend"], "team": team, "pca_centre": pca_centre, "pca_sides": pca_sides},
                "model.joblib", compress=3)
    print(f"Saved model.joblib ({Path('model.joblib').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()