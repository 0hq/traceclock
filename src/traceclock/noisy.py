"""A second-pass review queue for noisy grid traces. Never issues a clock."""

import numpy as np

from .search import _smooth, search_many


def _filter(query):
    """Smooth each continuous finite run separately. Never impute missing rows."""
    out = query.copy()
    edges = np.diff(np.r_[0, np.isfinite(query).astype(int), 0])
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        out[a:b] = _smooth(query[a:b])
    return out


def review(segments, cases, device, profile):
    """Cases are (result, centers, query, raw peaks) after normal assessment."""
    from .enf import assess, half_scores, robust_halves

    if profile is None:
        raise ValueError("Noisy review needs calibration")
    pending = []
    for record, centers, query, raw in cases:
        if record["status"] != "inconclusive":
            continue
        diag = record["details"]["noisy_review"] = {}
        if len(raw) < 2 or raw[0][0] < 0.75 or raw[0][0] - raw[1][0] < 0.08:
            diag["decision"] = "Insufficient raw similarity or separation"
            continue
        filtered = _filter(query)
        if np.nanstd(filtered) < 0.001:
            diag["decision"] = "Filtered carrier is too constant"
            continue
        pending.append((record, centers, query, raw[0][1], filtered))
    if not pending:
        return
    width = len(pending[0][-1])
    # The raw and filtered views are dependent. Use the strongest of all three
    # archive-control variants for each excerpt, without increasing sample size.
    controls = dict(profile, max_scores=profile["review_max_scores"])
    ranks, n = search_many(segments, range(width), [x[-1] for x in pending], device)
    for (record, centers, query, start, filtered), peaks in zip(pending, ranks, strict=True):
        diag = record["details"]["noisy_review"]
        if not peaks or peaks[0][1] != start + centers[0]:
            diag["decision"] = "Raw and filtered peaks disagree"
            continue
        trial = dict(status="inconclusive", details={}, warnings=[])
        adjusted = [(s, t - centers[0]) for s, t in peaks]
        ref = assess(trial, segments, centers, filtered, adjusted, n, controls)
        diag["filtered"] = trial["details"]
        if ref is None or len(peaks) < 2:
            diag["decision"] = trial["summary"] if ref is None else "No separated competitor"
            continue
        halves = half_scores(ref, query)
        diag["raw_half_correlations"] = halves
        if min(halves) < 0.55:
            diag["decision"] = "Insufficient raw agreement in both halves"
            continue
        clipped = robust_halves(ref, query)
        diag["raw_robust_half_correlations"] = clipped
        if min(clipped) < 0.55:
            diag["decision"] = "Raw agreement depends on extreme samples"
            continue
        diag["decision"] = "Review only"
        diag["lead_time"] = trial["candidates"][0]["time"]
        record["warnings"].append(
            "Noisy ENF review only. Check against independent evidence before using this time."
        )
