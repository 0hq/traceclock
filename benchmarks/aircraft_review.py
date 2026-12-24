"""Measure audio review coverage. No weights or audio downloaded by this script."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from traceclock.media import audio
from traceclock.sounds import AIRCRAFT, _load

CATEGORIES = ("airplane", "helicopter", "train", "engine", "rain", "wind", "siren", "thunderstorm")


def metrics(rows, threshold):
    tp = fp = fn = tn = 0
    for y, score, _ in rows:
        flag = score >= threshold
        tp += int(y and flag)
        fp += int(not y and flag)
        fn += int(y and not flag)
        tn += int(not y and not flag)
    return dict(
        cutoff=threshold, true_positive=tp, false_positive=fp, false_negative=fn, true_negative=tn
    )


def experiment(root, model, device):
    with (root / "meta/esc50.csv").open(encoding="utf-8") as f:
        cases = [r for r in csv.DictReader(f) if r["category"] in CATEGORIES]
    if any(
        sum(r["category"] == label and int(r["fold"]) == i for r in cases) != 8
        for label in CATEGORIES
        for i in range(1, 6)
    ):
        raise ValueError("Expected the original five ESC-50 folds")
    ids, predict, backend = _load(model, device)
    dev = []
    test = []
    sources = {}
    for i in range(0, len(cases), 8):
        batch = cases[i : i + 8]
        samples = [audio(root / "audio" / row["filename"], rate=16000) for row in batch]
        scores = predict(samples)[:, [ids[label] for label in AIRCRAFT]].max(axis=1)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite result")
        for row, score in zip(batch, scores):
            train = int(row["fold"]) <= 3
            if sources.setdefault(row["src_file"], train) != train:
                raise ValueError("A recording appears in both splits")
            label = row["category"]
            (dev if train else test).append((label in CATEGORIES[:2], float(score), label))
    # Prefer the best recall subject to <= 5% false-positive rate on folds 1-3.
    options = [metrics(dev, i / 100) for i in range(1, 101)]
    permitted = [
        r
        for r in options
        if r["false_positive"] <= 0.05 * (r["false_positive"] + r["true_negative"])
    ]
    choice = max(permitted, key=lambda r: (r["true_positive"], r["cutoff"]))
    return dict(
        backend=backend,
        labels=AIRCRAFT,
        development=choice,
        held_out=metrics(test, choice["cutoff"]),
        default_held_out=metrics(test, 0.30),
        held_out_by_category={
            label: sum(a == label and s >= choice["cutoff"] for _, s, a in test)
            for label in CATEGORIES
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--device", default="cpu")
    print(json.dumps(experiment(**vars(p.parse_args())), indent=2, allow_nan=False))
