"""Build a provisional reference from independently dated, overlapping grid traces."""

from itertools import combinations

import numpy as np

from .core import iso, result, write_csv
from .enf import _reference


def _corr(a, b):
    if min(np.std(a), np.std(b)) < 0.001:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run(path, options, out):
    files = [path, *options["references"]]
    if len(set(files)) != len(files) or not 2 <= len(files) <= 12:
        raise ValueError("Supply 2 to 12 distinct, independently dated recordings")
    nominal = float(options.get("nominal", 50))
    block = int(options.get("block_s", 120))
    if nominal not in (50, 60) or block < 60:
        raise ValueError("Expected 50 or 60 Hz and at least 60 seconds per block")
    series = []
    for file in files:
        a = np.vstack(_reference(file, nominal))
        if np.max(abs(a[:, 0] - np.rint(a[:, 0]))) > 0.0001:
            raise ValueError("This comparison needs whole-second UTC observations")
        series.append(a)
    shared = series[0][:, 0]
    for a in series[1:]:
        shared = np.intersect1d(shared, a[:, 0], assume_unique=True)
    notes = [
        "Independent provenance must be checked manually. Related copies or shared transfer equipment can create false agreement."
    ]
    if not len(shared):
        return result("inconclusive", "No shared UTC seconds", warnings=notes)
    traces = np.column_stack([a[np.searchsorted(a[:, 0], shared), 1] for a in series])
    blocks = []
    keep = np.zeros(len(shared), dtype=bool)
    for span in np.split(np.arange(len(shared)), np.flatnonzero(np.diff(shared) != 1) + 1):
        for start in range(0, len(span), block):
            idx = span[start : start + block]
            if len(idx) < 60:
                continue
            data = traces[idx]
            levels = []
            changes = []
            differences = data[4:] - data[:-4]
            duplicate = False
            for i, j in combinations(range(len(files)), 2):
                levels.append(_corr(data[:, i], data[:, j]))
                changes.append(_corr(differences[:, i], differences[:, j]))
                duplicate |= np.array_equal(data[:, i], data[:, j])
            valid = not duplicate and min(levels) >= 0.8 and min(changes) >= 0.55
            keep[idx] = valid
            blocks.append(
                (iso(shared[idx[0]]), len(idx), min(levels), min(changes), duplicate, valid)
            )
    write_csv(
        out / "blocks.csv",
        ["first", "seconds", "min_r", "min_change_r", "duplicate", "retained"],
        blocks,
    )
    files_out = ["blocks.csv"]
    n = int(keep.sum())
    if n:
        write_csv(
            out / "grid.csv",
            ["timestamp", "frequency"],
            zip(map(iso, shared[keep]), np.median(traces[keep], axis=1)),
        )
        files_out.append("grid.csv")
    return result(
        "measured" if n else "inconclusive",
        f"Retained {n} of {len(shared)} overlapping UTC seconds from {len(files)} traces",
        artifacts=files_out,
        warnings=notes,
        shared_seconds=len(shared),
        retained_seconds=n,
    )
