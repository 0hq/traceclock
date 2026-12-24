"""Test full and held-out reference searches using measured frequency data."""

import argparse
import json
from pathlib import Path

import numpy as np

from traceclock import __version__
from traceclock.core import parse_time
from traceclock.enf import assess
from traceclock.enf_io import reference
from traceclock.runner import digest
from traceclock.search import check_device, search_many


def experiment(path, device):
    info = check_device(device)
    segments = reference(path, 50)
    if len(segments) != 1 or len(segments[0]) < 172800:
        raise ValueError("Use a continuous 50 Hz archive spanning at least 48 hours")
    ref = segments[0]
    # Use disjoint two-minute excerpts within the first 24 hours.
    rng = np.random.default_rng(712)
    starts = np.sort(rng.choice(720, size=32, replace=False)) * 120
    centers = np.arange(3, 118)
    q = ref[starts[:, None] + centers, 1]
    q += rng.normal(0, 0.0005, q.shape)
    q[1::2, 9::17] = np.nan
    observations = []
    for held_out in (False, True):
        source = [ref[86400:]] if held_out else segments
        ranks, count = search_many(source, centers, q, device)
        for start, freq, peaks in zip(starts, q, ranks):
            result = {"status": "inconclusive", "details": {}, "warnings": [], "candidates": []}
            assess(result, source, centers, freq, peaks, count)
            estimate = result["candidates"][0]["time"] if result["candidates"] else None
            observations.append(
                {
                    "first_day_omitted": held_out,
                    "start_row": int(start),
                    "accepted": estimate,
                    "correct": bool(
                        estimate is None
                        if held_out
                        else estimate is not None and parse_time(estimate) == ref[start, 0]
                    ),
                    "score": result["details"]["best_score"],
                    "runner_up": result["details"]["runner_up_score"],
                }
            )
    return {
        "version": __version__,
        "backend": info,
        "grid_sha256": digest(path),
        "queries": len(q),
        "exact_with_reference": sum(int(r["correct"]) for r in observations[: len(q)]),
        "false_matches_without_reference_day": sum(
            int(not r["correct"]) for r in observations[len(q) :]
        ),
        "observations": observations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(experiment(args.grid, args.device), indent=2, allow_nan=False))
