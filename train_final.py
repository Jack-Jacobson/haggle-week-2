import json
from pathlib import Path

import joblib
import numpy
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from extra import extra_features
from train import load_data
from tune import smooth

PARAMS = dict(learning_rate=0.03, max_iter=300, max_leaf_nodes=32, min_samples_leaf=200, l2_regularization=1.0, early_stopping=False)

def extras_for(video_id):
    return extra_features(numpy.load(Path("frames", video_id + ".npz"))["frames"])

def classifier(X, y, seed=0):
    return HistGradientBoostingClassifier(**PARAMS, random_state=seed).fit(X, y)

def main():
    videos = json.loads(Path("train.json").read_text())
    videos = [v for v in videos if Path("frames", v["id"] + ".npz").exists()]
    X_list, y_list = load_data(videos)
    X, y = numpy.vstack(X_list), numpy.concatenate(y_list)
    people = numpy.repeat([v["person"] for v in videos], [len(x) for x in X_list])
    made = Parallel(n_jobs=-2)(delayed(extras_for)(v["id"]) for v in videos)
    where, layout = numpy.vstack([m[0] for m in made]), numpy.vstack([m[1] for m in made])

    models = {}
    print("1/5 normal model")
    models["A"] = classifier(X, y)

    print("2/5 windowed target")
    target = numpy.concatenate([smooth(part.astype(float), 2) for part in y_list])
    models["w"] = HistGradientBoostingRegressor(**PARAMS, random_state=0).fit(X, target)

    print("3/5 person-bagging")
    rng, names = numpy.random.default_rng(0), numpy.unique(people)
    models["PB"] = []
    bag_size = max(1, int(0.6 * len(names)))
    for seed in range(4):
        rows = numpy.isin(people, rng.choice(names, bag_size, replace=False))
        models["PB"].append(classifier(X[rows], y[rows], seed))
    
    print("4/5 where it moves")
    models["where"] = classifier(numpy.hstack([X, where]), y)

    print("5/5 finer layout")
    models["layout"] = classifier(numpy.hstack([X, layout]), y)

    joblib.dump({"model": models["A"], "blend": models}, "model.joblib", compress=3)
    print("Saved model.joblib")

if __name__ == "__main__":
    main()