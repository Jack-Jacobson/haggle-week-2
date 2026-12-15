"""Shows where the model does well and badly. Run train.py first."""
# THIS SCRIPT IS AI


import json
from collections import defaultdict
from pathlib import Path

import joblib

from train import f1, overlap, to_segments


def counts(actual, predicted):
    """Returns (seconds found, seconds the reviewers marked, seconds we flagged)."""
    found = sum(overlap(a, p) for a, p in zip(actual, predicted))
    real = sum(e - s for v in actual for s, e in v)
    flagged = sum(e - s for v in predicted for s, e in v)
    return found, real, flagged


def show(name, actual, predicted):
    found, real, flagged = counts(actual, predicted)
    recall = found / real if real else float("nan")
    precision = found / flagged if flagged else float("nan")
    print(f"{name:<26} F1 {f1(actual, predicted):.3f}  found {recall:.0%} of real  "
          f"({precision:.0%} of flags were right)")


def main():
    data = joblib.load("cache/oof.joblib")
    by_id = {v["id"]: v for v in json.loads(Path("train.json").read_text())}
    videos = [by_id[i] for i in data["ids"]]
    predicted = [to_segments(g >= data["cutoff"], v["duration"]) for g, v in zip(data["guesses"], videos)]
    actual = [v["segments"] for v in videos]

    print("\n== Overall ==")
    show("everything", actual, predicted)

    print("\n== Videos with no unfocused time at all ==")
    empty = [i for i, v in enumerate(videos) if not v["segments"]]
    flagged = sum(e - s for i in empty for s, e in predicted[i])
    total = sum(videos[i]["duration"] for i in empty)
    print(f"We flagged {flagged:.0f}s out of {total:.0f}s ({flagged / total:.1%}); every one of those is wrong")
    flagged_videos = sum(1 for i in empty if predicted[i])
    print(f"{flagged_videos} of {len(empty)} clean videos got at least one false flag")

    print("\n== By how long the reviewer's stretch is ==")
    buckets = [("under 3s", 0, 3), ("3 to 10s", 3, 10), ("10 to 30s", 10, 30), ("30s or more", 30, 1e9)]
    for name, low, high in buckets:
        total = caught = 0
        for v, p in zip(videos, predicted):
            for s, e in v["segments"]:
                if low <= e - s < high:
                    total += e - s
                    caught += overlap([[s, e]], p)
        if total:
            print(f"{name:<14} {total:>6.0f}s marked, we found {caught / total:.0%}")

    print("\n== By video length ==")
    for name, low, high in [("under 30s", 0, 30), ("30 to 120s", 30, 120), ("2 to 5 min", 120, 300), ("over 5 min", 300, 1e9)]:
        picks = [i for i, v in enumerate(videos) if low <= v["duration"] < high]
        if picks:
            show(f"{name} ({len(picks)} videos)", [actual[i] for i in picks], [predicted[i] for i in picks])

    print("\n== Worst people (by unfocused seconds we got wrong) ==")
    mistakes = defaultdict(float)
    for v, a, p in zip(videos, actual, predicted):
        found = overlap(a, p)
        wrong = sum(e - s for s, e in a) + sum(e - s for s, e in p) - 2 * found
        mistakes[v["person"]] += wrong
    for person, wrong in sorted(mistakes.items(), key=lambda x: -x[1])[:8]:
        picks = [i for i, v in enumerate(videos) if v["person"] == person]
        show(f"{person} ({len(picks)} videos)", [actual[i] for i in picks], [predicted[i] for i in picks])

    print("\n== Worst 10 videos (id, url) ==")
    scored = []

    for v, a, p in zip(videos, actual, predicted):
        found = overlap(a, p)
        wrong = sum(e - s for s, e in a) + sum(e - s for s, e in p) - 2 * found
        scored.append((wrong, v, a, p))
    for wrong, v, a, p in sorted(scored, key=lambda x: -x[0])[:10]:
        print(f"{v['id']}  {wrong:.0f}s wrong  duration {v['duration']:.0f}s")
        print("   reviewers:", [[round(s), round(e)] for s, e in a][:6])
        print("   model:    ", [[round(s), round(e)] for s, e in p][:6])
        print("  ", v["video_url"])


if __name__ == "__main__":
    main()