"""Compile grid archives and recheck multiple dated or undated field traces."""

from collections import defaultdict

import numpy as np

from .core import rows
from .enf_io import reference
from .search import check_device, search_many


def compile_grid(paths, nominal, destination):
    if destination.suffix.lower() != ".npy":
        raise ValueError("Use an .npy output file")
    if destination.exists():
        raise ValueError(f"Refusing to replace {destination}")
    intervals = []
    for file in paths:
        intervals.extend(reference(file, nominal))
    intervals.sort(key=lambda a: a[0, 0])
    for a, b in zip(intervals, intervals[1:]):
        if b[0, 0] - a[-1, 0] < 0.9999:
            raise ValueError("Grid sources overlap. Remove duplicate time ranges.")
    with destination.open("xb") as stream:
        data = intervals[0] if len(intervals) == 1 else np.concatenate(intervals)
        np.save(stream, data, allow_pickle=False)
    return len(data)


def match(paths, grid, nominal, device, destination, calibration=None, review_noisy=False):
    """Batch per-second ENF exports by duration. Each trace must have a seconds column."""
    from .enf import MIN_PAIRS, assess

    if destination.exists():
        raise ValueError(f"Refusing to replace {destination}")
    if review_noisy and not calibration:
        raise ValueError("--review-noisy requires --calibration")
    check_device(device)
    segments = reference(grid, nominal)
    if calibration:
        from .calibration import read

        calibration = read(calibration, grid, nominal)
    groups = defaultdict(list)
    records = []
    for i, p in enumerate(paths):
        r = rows(p)
        if not r or not {"seconds", "frequency"}.issubset(r[0]):
            raise ValueError(f"Expected seconds,frequency in {p}")
        t = np.array([float(x["seconds"]) for x in r])
        y = np.array([float(x["frequency"] or "nan") for x in r])
        if not np.isfinite(t).all() or np.any(abs(np.diff(t) - 1) > 1e-5):
            raise ValueError(f"Expected 1-second spacing in {p}. Use blanks for missing readings.")
        if np.any(abs(y - nominal) > 2):
            raise ValueError(f"Check the nominal frequency of {p}")
        result = {
            "status": "inconclusive",
            "summary": "Insufficient varying ENF samples",
            "candidates": [],
            "warnings": [],
            "details": {},
        }
        records.append(result)
        if np.isfinite(y).sum() >= max(0.8 * len(y), MIN_PAIRS) and np.nanstd(y) >= 0.001:
            groups[len(t)].append((i, t, y))
    for size, group in groups.items():
        ranked, n = search_many(segments, np.arange(size), [x[2] for x in group], device)
        pending = []
        for (i, t, y), peaks in zip(group, ranked, strict=True):
            corrected = [(score, stamp - t[0]) for score, stamp in peaks]
            assess(records[i], segments, t, y, corrected, n, calibration)
            if review_noisy:
                pending.append((records[i], t, y, corrected))
        if pending:
            from .noisy import review

            review(segments, pending, device, calibration)
    fields = ["file", "status", "time", "score", "runner_up_score", "windows", "summary"]

    if calibration:
        fields.extend(["control_tail_fraction", "control_count"])

    if review_noisy:
        fields.extend(["review_only_time", "review_decision", "review_tail_fraction"])

    def record(p, res):
        detail = res["details"]
        stamp = res["candidates"][0]["time"] if res["candidates"] else ""
        row = [
            p,
            res["status"],
            stamp,
            detail.get("best_score"),
            detail.get("runner_up_score"),
            detail.get("searched_windows", 0),
            res["summary"],
        ] + (
            [detail.get("control_gate", {}).get(k) for k in ("tail_fraction", "control_count")]
            if calibration
            else []
        )

        if review_noisy:
            diag = detail.get("noisy_review", {})
            gate = diag.get("filtered", {}).get("control_gate", {})
            row.extend([diag.get("lead_time"), diag.get("decision"), gate.get("tail_fraction")])
        return row

    with destination.open("x", encoding="utf-8", newline="") as f:
        import csv

        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(record(p, r) for p, r in zip(paths, records))
    return sum(r["status"] == "match" for r in records)
