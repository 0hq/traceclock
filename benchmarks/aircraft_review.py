"""Evaluate the frozen aircraft triage policy. No audio or weights are downloaded."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from traceclock.media import audio
from traceclock.sounds import (
    AIRCRAFT,
    AIRCRAFT_PRIORITY,
    AIRCRAFT_SCREEN,
    WIND,
    _load,
    aircraft_decision,
    aircraft_scores,
    validate_scores,
)

POSITIVE = ("airplane", "helicopter")
CATEGORIES = POSITIVE + ("train", "engine", "rain", "wind", "siren", "thunderstorm")
CONTROLS = ("sea_waves", "chainsaw", "washing_machine", "vacuum_cleaner")
ESC_REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"


def split_cases(cases, challenge):
    expected = CATEGORIES + (CONTROLS if challenge else ())
    sets = {"development": [], "reused_holdout": []}
    if challenge:
        sets["new_negatives"] = []
    sources = {}
    names = set()
    counts = Counter()
    for row in cases:
        label = row["category"]
        if label not in expected:
            continue
        fold = int(row["fold"])
        group = "development" if fold <= 3 else "reused_holdout"
        if label in CONTROLS:
            group = "new_negatives"
        name = row["filename"]
        if name in names or Path(name).name != name or not name.endswith(".wav"):
            raise ValueError("Expected distinct ESC-50 filenames")
        names.add(name)
        key = (fold, label)
        source = row["src_file"]
        if not source or sources.setdefault(source, key) != key:
            raise ValueError("A recording crosses folds or categories")
        counts[key] += 1
        sets[group].append(row)
    if counts != Counter({(i, label): 8 for label in expected for i in range(1, 6)}):
        raise ValueError("Expected eight clips in every ESC-50 category and fold")
    return sets


def score_set(root, cases, ids, predict):
    rows = []
    digest = hashlib.sha256()
    for i in range(0, len(cases), 8):
        batch = cases[i : i + 8]
        samples = []
        for row in batch:
            path = root / "audio" / row["filename"]
            digest.update(hashlib.sha256(path.read_bytes()).digest())
            x = audio(path, rate=16000)
            if len(x) != 80000 or not np.isfinite(x).all() or np.max(np.abs(x)) <= 1e-5:
                raise ValueError(f"Expected one active five-second window in {path.name}")
            samples.append(x)
        scores = predict(samples)
        validate_scores(scores, len(batch), len(ids))
        for case, values in zip(batch, scores):
            label, score, wind_label, wind_score = aircraft_scores(values, ids)
            rows.append(
                dict(
                    filename=case["filename"],
                    source=case["src_file"],
                    category=case["category"],
                    label=label,
                    score=score,
                    wind_label=wind_label,
                    wind_score=wind_score,
                    decision=aircraft_decision(score, wind_score),
                )
            )
    return rows, digest.hexdigest()


def select_cutoff(development, *, priority):
    """Maximize recall under a fixed false-positive budget. Break ties upward."""
    budget = 0.02 if priority else 0.05
    negatives = sum(r["category"] not in POSITIVE for r in development)
    options = []
    for i in range(1, 101):
        cutoff = i / 100
        flags = [
            r
            for r in development
            if r["score"] >= cutoff and (not priority or r["score"] > r["wind_score"])
        ]
        tp = sum(r["category"] in POSITIVE for r in flags)
        if len(flags) - tp <= budget * negatives:
            options.append((tp, cutoff))
    if not options:
        raise ValueError("No cutoff satisfies the development false-positive budget")
    return max(options)[1]


def metrics(rows, decisions, by_source=False):
    outcomes = {}
    for row in rows:
        key = row["source" if by_source else "filename"]
        positive = row["category"] in POSITIVE
        flagged = row["decision"] in decisions or outcomes.get(key, (False, False))[1]
        outcomes[key] = positive, flagged
    counts = Counter(outcomes.values())
    return dict(
        true_positive=counts[True, True],
        false_positive=counts[False, True],
        false_negative=counts[True, False],
        true_negative=counts[False, False],
    )


def summarize(rows, digest):
    screen = {"priority", "wind_ambiguous", "weak"}
    priority = {"priority"}
    categories = sorted({r["category"] for r in rows})
    return dict(
        audio_digest_sha256=digest,
        screen=metrics(rows, screen),
        priority=metrics(rows, priority),
        source_any_screen=metrics(rows, screen, True),
        source_any_priority=metrics(rows, priority, True),
        decisions_by_category={
            label: dict(Counter(r["decision"] for r in rows if r["category"] == label))
            for label in categories
        },
        # Expose every false screen, priority miss and ambiguous hit for inspection.
        review=[
            r
            for r in rows
            if r["decision"] in {"weak", "wind_ambiguous"}
            or (r["category"] in POSITIVE) != (r["decision"] == "priority")
        ],
    )


def experiment(root, model, device, challenge=False):
    metadata = root / "meta/esc50.csv"
    with metadata.open(encoding="utf-8") as f:
        groups = split_cases(csv.DictReader(f), challenge)
    ids, predict, backend = _load(model, device)
    results = dict(
        backend=backend,
        dataset=f"ESC-50@{ESC_REVISION}",
        metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
        labels=AIRCRAFT,
        wind_labels=WIND,
        screen_cutoff=AIRCRAFT_SCREEN,
        priority_cutoff=AIRCRAFT_PRIORITY,
        priority_requires="score > wind_score",
    )
    for group, cases in groups.items():
        rows, digest = score_set(root, cases, ids, predict)
        if group == "development":
            # Never substitute a cutoff selected on this particular host for the frozen policy.
            results["development_fit"] = {
                "screen": select_cutoff(rows, priority=False),
                "priority": select_cutoff(rows, priority=True),
            }
        results[group] = summarize(rows, digest)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--challenge", action="store_true", help="Include four extra negative categories"
    )
    print(json.dumps(experiment(**vars(p.parse_args())), indent=2, allow_nan=False))
