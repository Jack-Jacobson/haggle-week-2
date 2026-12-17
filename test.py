# Test script to detect how long processing would take (AI ASSISTED):
import time, numpy as np, json
from features import make_features
v = json.load(open("train.json"))[0]
f = np.load(f"frames/{v['id']}.npz")["frames"]
t = time.perf_counter(); make_features(f, v["duration"]); dt = time.perf_counter() - t
print(f"{dt:.3f}s for {len(f)} frames -> {dt / len(f) * 96000 / 60:.1f} min for ~96k frames on one core")