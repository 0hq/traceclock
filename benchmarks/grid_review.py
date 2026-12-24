"""Frozen ENF checks with a new draw, independent calendar negatives and colored noise."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from traceclock.calibration import _disjoint, excerpts, read
from traceclock.core import parse_time
from traceclock.enf import assess
from traceclock.enf_io import reference
from traceclock.noisy import review
from traceclock.runner import digest
from traceclock.search import _smooth, check_device, search_many


def perturb(clean, rng, sigma, rho):
    noise = rng.normal(0, sigma, size=clean.shape)
    if rho:
        for i in range(1, noise.shape[1]):
            noise[:, i] = rho * noise[:, i - 1] + np.sqrt(1 - rho**2) * noise[:, i]
    values = clean + noise
    values[1::2, 9:17] = np.nan
    return values


def trial(grid, held_out, calibration, device, count):
    profile = read(calibration, grid, 50)
    target, control = reference(grid, 50), reference(held_out, 50)
    _disjoint(target, control)
    width = profile["width"]
    if any(
        s[0, 0] <= t + width - 1 and t <= s[-1, 0]
        for s in control
        for t in profile["control_starts"]
    ):
        raise ValueError("Evaluation contains calibration controls")
    # Exclude the two previously used draws from this positive trial.
    used = {
        s[0, 0] for seed, n in ((13, 128), (1091, 64)) for s in excerpts(target, width, n, seed)
    }
    results = {}
    for seed, source, known in [(1667, target, True), (1789, control, False)]:
        rng = np.random.default_rng(seed + 1)
        pool = excerpts(source, width, count + len(used) if known else count, seed)
        clips = [s for s in pool if s[0, 0] not in used][:count]
        clean = np.stack([_smooth(row[:, 1]) for row in clips])
        for sigma, rho in ((0.0015, 0), (0.004, 0), (0.008, 0), (0.004, 0.8)):
            queries = perturb(clean, rng, sigma, rho)
            ranks, n = search_many(target, range(width), queries, device)
            cases = []
            for q, peaks in zip(queries, ranks, strict=True):
                rec = {"status": "inconclusive", "details": {}, "warnings": [], "candidates": []}
                assess(rec, target, np.arange(width), q, peaks, n, profile)
                cases.append((rec, np.arange(width), q, peaks))
            review(target, cases, device, profile)
            totals, errors = Counter(), []
            for segment, (record, *_rest) in zip(clips, cases, strict=True):
                if record["status"] == "match":
                    category = "match"
                    time = record["candidates"][0]["time"]
                else:
                    category = "review"
                    time = record["details"]["noisy_review"].get("lead_time")
                if not time:
                    totals["withheld"] += 1
                    continue
                delta = parse_time(time) - segment[0, 0]
                correct = known and delta == 0
                totals[category + ("_exact" if correct else "_wrong")] += 1
                if not correct:
                    errors.append(
                        dict(category=category, source_start=segment[0, 0], error_s=delta)
                    )
            results[("in" if known else "out") + f"_{sigma}_rho{rho}"] = dict(
                counts=totals, errors=errors
            )
    return dict(
        backend=check_device(device),
        traces_per_condition=count,
        width=width,
        profile_sha256=digest(calibration),
        held_out_sha256=digest(held_out),
        target_sha256=digest(grid),
        control_sha256=profile["control_sha256"],
        results=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("grid", "held_out", "calibration"):
        p.add_argument(arg, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--count", type=int, default=128)
    print(json.dumps(trial(**vars(p.parse_args())), indent=2))
