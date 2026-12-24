"""Archive-specific negative controls for the two-stage ENF decision."""

import math
import re
from pathlib import Path

import numpy as np

from . import __version__
from .enf_io import reference
from .search import _smooth, check_device, search_many


def excerpts(segments, width, count, seed):
    """Draw disjoint windows from a different period without crossing gaps."""
    gen = np.random.default_rng(seed)
    blocks = [(seg, i) for seg in segments for i in range(0, len(seg) - width + 1, width)]
    if len(blocks) < count:
        raise ValueError("Too few non-overlapping controls for this width and count")
    sample = gen.choice(len(blocks), size=count, replace=False)
    return [seg[i : i + width] for seg, i in (blocks[j] for j in sample)]


def _disjoint(a, b):
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i][-1, 0] < b[j][0, 0]:
            i += 1
        elif b[j][-1, 0] < a[i][0, 0]:
            j += 1
        else:
            raise ValueError("Control and search reference periods must be disjoint")


def statistic(peaks):
    """Give equal weight to similarity and separation from the strongest alternative."""
    if not peaks:
        return 0.0
    return peaks[0][0] - (0.5 * peaks[1][0] if len(peaks) > 1 else 0.0)


def build(grid, controls, nominal, width=115, count=256, seed=123, device="cpu"):
    from .runner import digest

    if not 50 <= width <= 3600 or not 99 <= count <= 4096:
        raise ValueError("Use 50–3600 samples per trace and 99–4096 controls")
    backend = check_device(device)
    search = reference(grid, nominal)
    other = reference(controls, nominal)
    _disjoint(search, other)
    windows = excerpts(other, width, count, seed)
    null, review = [], []
    # Probe both instantaneous and smoothed measurements. Retain the stronger
    # spurious peak of the two for each control. These are paired observations.
    for i in range(0, count, 16):
        part = windows[i : i + 16]
        raw = np.stack([s[:, 1] for s in part])
        smooth = np.stack([_smooth(x) for x in raw])
        if (np.std(smooth, axis=1) < 0.001).any():
            raise ValueError("Control archive contains flat intervals")
        twice = np.stack([_smooth(x) for x in smooth])
        peaks, n = search_many(search, range(width), np.vstack((raw, smooth, twice)), device)
        if n <= 1 or any(not r for r in peaks):
            raise ValueError("Need a varying reference with enough searchable windows")
        m = len(part)
        for a, b, c in zip(peaks[:m], peaks[m : 2 * m], peaks[2 * m :], strict=True):
            strongest = max(statistic(a), statistic(b))
            null.append(strongest)
            review.append(max(strongest, statistic(c)))
    return dict(
        schema=1,
        method="enf-paired-margin-v1",
        version=__version__,
        backend=backend,
        nominal_hz=nominal,
        width=width,
        seed=seed,
        count=count,
        windows=n,
        reference_sha256=digest(Path(grid)),
        control_sha256=digest(Path(controls)),
        control_starts=[float(s[0, 0]) for s in windows],
        max_scores=null,
        review_max_scores=review,
    )


def read(path, grid, nominal):
    from .integrity import _read
    from .runner import digest

    data, _ = _read(Path(path))
    if not isinstance(data, dict) or (
        data.get("schema") != 1
        or data.get("method") != "enf-paired-margin-v1"
        or data.get("nominal_hz") != nominal
        or data.get("reference_sha256") != digest(Path(grid))
        or data.get("version") != __version__
    ):
        raise ValueError("Calibration does not match this archive, version or nominal frequency")
    values = data.get("max_scores")
    review = data.get("review_max_scores")
    starts = data.get("control_starts")
    if (
        not isinstance(values, list)
        or len(values) != data.get("count")
        or not 99 <= len(values) <= 4096
        or not all(type(v) in (int, float) and 0 <= v <= 1 for v in values)
        or not isinstance(review, list)
        or len(review) != len(values)
        or not all(type(v) in (int, float) and raw <= v <= 1 for v, raw in zip(review, values))
        or not isinstance(starts, list)
        or len(starts) != len(values)
        or not all(type(v) in (int, float) and math.isfinite(v) for v in starts)
        or not isinstance(data.get("control_sha256"), str)
        or not re.fullmatch("[a-f0-9]{64}", data["control_sha256"])
        or data["reference_sha256"] == data["control_sha256"]
        or type(data.get("width")) is not int
        or not 50 <= data["width"] <= 3600
        or type(data.get("windows")) is not int
        or data["windows"] < 2
    ):
        raise ValueError("Invalid calibration values")
    if np.any(np.diff(sorted(starts)) < data["width"] - 1e-4):
        raise ValueError("Overlapping calibration controls")
    return data


def apply_gate(calibration, score, width, windows, details, alpha):
    """A high tail rank can veto an otherwise accepted timestamp. Never promote one."""
    if calibration["width"] != width or calibration["windows"] != windows:
        raise ValueError("Calibration requires matching trace width and searched window count")
    if not math.isfinite(alpha) or not 0 < alpha <= 0.1:
        raise ValueError("Use a maximum control tail fraction in (0, 0.1]")
    count = len(calibration["max_scores"])
    if alpha < 1 / (count + 1):
        raise ValueError("Insufficient controls for this tail fraction")
    exceed = sum(v >= score for v in calibration["max_scores"])
    tail = (exceed + 1) / (count + 1)
    details["control_gate"] = dict(
        statistic=score,
        control_count=count,
        at_least_as_strong=exceed,
        tail_fraction=tail,
        maximum=alpha,
        control_sha256=calibration["control_sha256"],
    )
    return tail <= alpha
