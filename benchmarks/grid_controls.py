"""Independent calendar blocks for developing and evaluating the ENF veto."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from traceclock.calibration import _disjoint, excerpts, read
from traceclock.enf import assess
from traceclock.enf_io import reference
from traceclock.runner import digest
from traceclock.search import _smooth, check_device, search_many


def trial(grid, held_out, calibration, device, count):
    profile = read(calibration, grid, 50)
    target = reference(grid, 50)
    control = reference(held_out, 50)
    _disjoint(target, control)
    if digest(held_out) == profile["control_sha256"]:
        raise ValueError("Use a third archive for evaluation")
    width = profile["width"]
    results = {}
    for seed, source, known in [(13, target, True), (17, control, False)]:
        rng = np.random.default_rng(seed + 1)
        clips = excerpts(source, width, count, seed)
        clean = np.stack([_smooth(row[:, 1]) for row in clips])
        for sigma in (0.0015, 0.008):
            queries = clean + rng.normal(0, sigma, clean.shape)
            queries[1::2, 9:17] = np.nan
            ranks, n = search_many(target, range(width), queries, device)
            before, after = Counter(), Counter()
            for segment, q, peaks in zip(clips, queries, ranks):
                for policy, totals in [(None, before), (profile, after)]:
                    rec = {"status": "inconclusive", "details": {}, "warnings": []}
                    assess(rec, target, np.arange(width), q, peaks, n, policy)
                    if rec["status"] == "match":
                        totals[
                            "correct" if known and peaks[0][1] == segment[0, 0] else "wrong"
                        ] += 1
                    else:
                        totals["abstained"] += 1
            results[("in" if known else "out") + f"_{sigma}"] = {"baseline": before, "gated": after}
    return {
        "backend": check_device(device),
        "traces_per_condition": count,
        "profile_sha256": digest(calibration),
        "held_out_sha256": digest(held_out),
        "target_sha256": digest(grid),
        "control_sha256": profile["control_sha256"],
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("grid", "held_out", "calibration"):
        p.add_argument(arg, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--count", type=int, default=128)
    print(json.dumps(trial(**vars(p.parse_args())), indent=2))
