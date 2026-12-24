"""Relative time alignment for recordings, scalar traces and event schedules."""

import csv
import heapq
import math
from pathlib import Path

import numpy as np
from scipy import fft, signal

from .core import iso, parse_time, result, rows, write_csv
from .media import audio


def _trace(path, rate):
    if Path(path).suffix.lower() != ".csv":
        return audio(path, rate), None, 0.0
    # Parse once without retaining one dictionary and strings per input row.
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        records = csv.DictReader(f)
        fields = records.fieldnames or ()
        key = "timestamp" if "timestamp" in fields else "seconds"
        value = "value" if "value" in fields else "frequency"
        if key not in fields or value not in fields:
            raise ValueError("Trace CSV needs timestamp or seconds and value or frequency")
        first = None

        def pairs():
            nonlocal first
            for r in records:
                if first is None:
                    first = r
                yield parse_time(r[key]) if key == "timestamp" else float(r[key])
                yield float(r[value] or "nan")

        data = np.fromiter(pairs(), dtype=float).reshape(-1, 2)
    if len(data) < 4:
        raise ValueError("Need at least 4 trace samples")
    t, values = data.T
    # Check elapsed error as well as individual steps. A small systematic
    # rounding or rate error can otherwise accumulate across a long reference.
    step = 1 / rate
    tol = min(step * 0.1, 1e-5)
    if not np.isfinite(t).all() or np.max(abs(t - t[0] - np.arange(len(t)) * step)) > tol:
        raise ValueError("Trace requires finite, regularly spaced times at rate_hz")
    offset = float(first.get("seconds", 0))
    if not np.isfinite(offset) or np.isinf(values).any():
        raise ValueError("Trace offset and nonmissing samples must be finite")
    return values.copy(), float(t[0]) if key == "timestamp" else None, offset


def _onsets(x, rate):
    """Bandwise log spectral change is less sensitive to mic coloration."""
    hop = rate // 50
    if hop < 8 or len(x) < 8 * hop:
        raise ValueError("Onsets need >400 Hz and a longer recording")
    # Accumulate 12 band powers per frame, discarding the full STFT in chunks.
    nframes = (len(x) - 4 * hop) // hop + 1
    bands = np.empty((12, nframes))
    for first in range(0, nframes, 4096):
        stop = min(first + 4096, nframes)
        part = np.asarray(x[first * hop : (stop + 3) * hop], dtype=float)
        _, _, s = signal.stft(
            part, fs=rate, nperseg=hop * 4, noverlap=hop * 3, boundary=None, padded=False
        )
        for i, band in enumerate(np.array_split(s[1:], 12)):
            bands[i, first:stop] = np.mean(abs(band) ** 2, axis=0)
    floor = np.mean(bands, axis=1, keepdims=True) * 1e-4 + 1e-15
    return np.maximum(0, np.diff(np.log(bands + floor))).mean(axis=0), rate / hop


_BLOCK = 131072


def _window(a, n):
    sums = np.empty(len(a) + 1)
    sums[0] = 0.0
    np.cumsum(a, out=sums[1:])
    return sums[n:] - sums[:-n]


def _blocks(x, y):
    """Yield normalized scores in overlapping FFT blocks, one score per valid start.

    A block reads the previous overlap plus n-1 samples beyond its last offset.
    The valid starts are precisely the nonwrapped part of a circular correlation.
    """
    n = len(y)
    width = max(_BLOCK, n)
    total = len(x) - n + 1
    if total < 1:
        return
    q = np.asarray(y, dtype=float)
    q = q - q.mean()
    norm = np.linalg.norm(q)
    if norm < 1e-10:
        raise ValueError("No variation")
    size = fft.next_fast_len(min(width, total) + n - 1, real=True)
    kernel = fft.rfft(q / norm, n=size).conj()
    for start in range(0, total, width):
        count = min(width, total - start)
        block = np.array(x[start : start + count + n - 1], dtype=float, copy=True)
        missing = ~np.isfinite(block)
        if missing.all():
            yield start, np.zeros(count)
            continue
        if missing.any():
            # Remove the DC offset before zero filling so the blank rows
            # do not dominate energy in a small signal around 50 or 60 Hz.
            block -= np.mean(block, where=~missing)
            block[missing] = 0.0
            bad = _window(missing, n) > 0
        else:
            block -= block.mean()
            bad = False
        energy = _window(block * block, n) - _window(block, n) ** 2 / n
        valid = (energy > max(energy.max() * 1e-11, 1e-20)) & np.logical_not(bad)
        if not valid.any():
            yield start, np.zeros(count)
            continue
        spectrum = fft.rfft(block, n=size)
        spectrum *= kernel
        numer = fft.irfft(spectrum, n=size, overwrite_x=True)[:count]
        np.sqrt(energy, out=energy, where=valid)
        corr = np.divide(numer, energy, out=np.zeros(count), where=valid)
        yield start, np.clip(corr, -1, 1, out=corr)


def _correlate(x, y):
    """Array form for small callers and Pearson parity checks."""
    return np.concatenate([v for _, v in _blocks(x, y)])


def _stretch(y, scale):
    if scale == 1:
        return y
    length = round((len(y) - 1) * scale) + 1
    return np.interp(np.arange(length) / scale, np.arange(len(y)), y)


def _search(x, y, rate, drift, x0, y0, anchor, separation):
    # A heap of block winners avoids sorting every local maximum. Revisit only
    # the blocks that can still win. Apply the same exclusion across all speeds,
    # even when a runner-up lies across a block boundary.
    heap = []
    selected = []
    gap = separation * rate

    def push(scores, start, ppm):
        best = np.abs(scores)
        origin = start - (ppm / 1e6) * y0 * rate
        for previous in selected:
            center = previous - origin
            low = max(0, math.floor(center - gap + 1e-8) + 1)
            high = max(0, math.ceil(center + gap - 1e-8))
            best[low:high] = 0.0
        k = int(best.argmax())
        if best[k] > 0:
            heapq.heappush(
                heap, (-float(best[k]), start + k, ppm, start, float(scores[k]), len(selected))
            )

    tested = 0
    # Cache the last visited block. Small references fit entirely in this cache.
    cache = None
    for ppm in dict.fromkeys(drift):
        q = _stretch(y, 1 + ppm / 1e6)
        for start, scores in _blocks(x, q):
            tested += len(scores)
            cache = (ppm, start)
            push(scores, start, ppm)
    ranked = []
    while heap and len(ranked) < 8:
        score, i, ppm, start, polarity, version = heapq.heappop(heap)
        position = i - (ppm / 1e6) * y0 * rate
        if all(abs(position - r) >= gap - 1e-8 for r in selected[version:]):
            elapsed = position / rate - y0
            item = {
                "offset_s": elapsed + x0,
                "score": -score,
                "polarity": 1 if polarity >= 0 else -1,
                "drift_ppm": ppm,
                "uncertainty_s": 1 / rate,
            }
            if anchor is not None:
                item["time"] = iso(anchor + elapsed)
            selected.append(position)
            ranked.append(item)
            if len(ranked) == 8:
                break
        # An upper bound put this block first. Its next winner must compete
        # with all the other blocks, including those at another clock rate.
        if cache != (ppm, start):
            q = _stretch(y, 1 + ppm / 1e6)
            stop = start + max(_BLOCK, len(q)) + len(q) - 1
            _, scores = next(_blocks(x[start:stop], q))
            cache = (ppm, start)
        push(scores, start, ppm)
    return ranked, tested


def run(path, options, out):
    rate = int(options.get("rate_hz", 1 if path.suffix.lower() == ".csv" else 8000))
    if rate < 1:
        raise ValueError("Use a positive integer sample rate")
    x, anchor, x0 = _trace(options["reference"], rate)
    y, _, y0 = _trace(path, rate)
    if "query_range_s" in options:
        bounds = options["query_range_s"]
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError("query_range_s must be [begin,end] in seconds")
        begin, end = map(float, bounds)
        if not 0 <= begin < end or not math.isfinite(end):
            raise ValueError("Expected 0 <= begin < end in query_range_s")
        # Half-open interval on the original query clock. An extracted trace
        # can already have an offset (for example, an ENF window center).
        first = max(0, math.ceil((begin - y0) * rate - 1e-8))
        last = min(len(y), math.ceil((end - y0) * rate - 1e-8))
        if first >= last:
            raise ValueError("query_range_s does not intersect any input samples")
        y = y[first:last].copy()
        y0 += first / rate
    interval = [y0, y0 + len(y) / rate]
    if "start" in options:
        anchor = parse_time(options["start"]) + x0
    feature = options.get("feature", "waveform")
    if not np.isfinite(y).all():
        return result("inconclusive", "Missing query samples. Select a continuous excerpt.")
    if feature == "onsets":
        if not np.isfinite(x).all():
            return result("inconclusive", "Onset analysis needs a gap-free reference")
        x, _ = _onsets(x, rate)
        y, rate = _onsets(y, rate)
    elif feature != "waveform":
        raise ValueError("feature must be waveform or onsets")
    if len(y) < max(12, rate // 2):
        raise ValueError("Need >=12 samples and >=0.5 s")
    if np.std(y) < 1e-10:
        return result("inconclusive", "Flat signal or silent recording")
    drift = options.get("drift_ppm", [0])
    if (
        not isinstance(drift, list)
        or not 1 <= len(drift) <= 101
        or not all(-100000 <= p <= 100000 for p in drift)
    ):
        raise ValueError("Use 1 to 101 drift_ppm values between -100000 and 100000")
    separation = float(options.get("separation_s", max(2 / rate, 0.5)))
    threshold = float(options.get("min_score", 0.65))
    margin_cutoff = float(options.get("min_margin", 0.08))
    half_cutoff = float(options.get("min_half_score", 0.25))
    if not 0 <= half_cutoff <= 1:
        raise ValueError("min_half_score must be between 0 and 1")
    if (
        not math.isfinite(separation)
        or separation * rate < 1
        or not 0 < threshold <= 1
        or not 0 < margin_cutoff <= 1
    ):
        raise ValueError("Use separation of at least one sample and thresholds in (0,1]")
    ranked, tested = _search(x, y, rate, drift, x0, y0, anchor, separation)
    if not ranked:
        return result("inconclusive", "No usable complete alignment at the tested speeds")
    top = ranked[0]
    margin = top["score"] - (ranked[1]["score"] if len(ranked) > 1 else 0)
    ok = top["score"] >= threshold and margin >= margin_cutoff
    warnings = ["Offset applies to decoded samples. Check edits and encoder delays."]
    if "query_range_s" in options:
        warnings.append(
            "The full clip start is extrapolated from the selected interval. Verify continuity and clock rate outside it."
        )
    fields = list(top)
    write_csv(out / "offsets.csv", fields, ([r[f] for f in fields] for r in ranked))
    scale = 1 + top["drift_ppm"] / 1e6
    index = round((top["offset_s"] - x0 + y0 * scale) * rate)
    sample = np.unique(np.linspace(0, len(y) - 1, num=min(500, len(y)), dtype=int))
    stop = index + round((len(y) - 1) * scale)
    # A single loud pulse can dominate full-window correlation. Verify the
    # sign and shape of each half at that same lag, with no additional tuning.
    q = _stretch(y, scale)
    halves = []
    for part in (slice(None, len(q) // 2), slice(len(q) // 2, None)):
        ref = x[index : stop + 1][part].astype(float)
        probe = q[part].astype(float)
        ref -= ref.mean()
        probe -= probe.mean()
        den = np.linalg.norm(ref) * np.linalg.norm(probe)
        halves.append(
            float(np.clip(top["polarity"] * np.dot(ref, probe) / den, -1, 1)) if den > 0 else 0.0
        )
    reason = "Weak or repeated alignment"
    if ok and half_cutoff > 0 and min(halves) < half_cutoff:
        reason = "Candidate failed the two-half consistency check"
        ok = False
    points = np.minimum(index + sample * scale, stop)
    base = points.astype(int)
    segment = x[base] + (points - base) * (x[np.minimum(base + 1, stop)] - x[base])

    def norm(a):
        return (a - np.mean(a)) / max(1e-12, np.std(a))

    write_csv(
        out / "alignment.csv",
        ["seconds", "query_z", "reference_z"],
        zip(sample / rate + y0, norm(y[sample]) * top["polarity"], norm(segment)),
    )
    return result(
        "match" if ok else "inconclusive",
        f"Best offset {top['offset_s']:+.4f} s into reference" if ok else reason,
        ranked,
        ["offsets.csv", "alignment.csv"],
        warnings,
        query_interval_s=interval,
        tested_offsets=tested,
        half_correlations=halves,
        feature=feature,
        margin=margin,
        rate_hz=rate,
    )


def events(path, options, out):
    """Align ordered, labelled events to repeated timetable entries."""
    observed = [(float(r["seconds"]), r["label"]) for r in rows(path)]
    reference = {}
    for r in rows(options["reference"]):
        reference.setdefault(r["label"], []).append(parse_time(r["timestamp"]))
    tol = float(options.get("tolerance_s", 3))
    if not observed:
        return result("inconclusive", "No events to align")
    if tol <= 0 or not np.isfinite([tol, *[x for x, _ in observed]]).all():
        raise ValueError("Expected events and positive tolerance_s")
    observed.sort()
    reference = {k: np.sort(v) for k, v in reference.items()}
    if sum(len(reference.get(k, ())) for _, k in observed) > 500000:
        raise ValueError("Reduce the number of overlapping events")
    seeds = {t - s for s, k in observed for t in reference.get(k, [])}
    if len(seeds) * len(observed) > 500000:
        raise ValueError("Narrow the schedule or add more specific labels")
    results = []
    for seed in sorted(seeds):
        residual = []
        used = {}
        for s, k in observed:
            if k not in reference:
                continue
            series = reference[k]
            n = np.searchsorted(series, seed + s)
            floor = used.get(k, 0)
            j = max(floor, n)
            if n > floor and (n == len(series) or seed + s - series[n - 1] < series[n] - seed - s):
                j = n - 1
            if j < len(series) and abs(series[j] - seed - s) <= tol:
                residual.append(series[j] - seed - s)
                used[k] = j + 1
        if residual:
            err = np.array(residual)
            score = np.sum(np.exp(-0.5 * (err / tol) ** 2)) / len(observed)
            results.append(
                {"time": iso(seed), "score": float(score), "count": len(err), "uncertainty_s": tol}
            )
    best = []
    for r in sorted(results, key=lambda r: -r["score"]):
        if all(abs(parse_time(r["time"]) - parse_time(b["time"])) > tol for b in best):
            best.append(r)
        if len(best) >= 10:
            break
    ok = (
        best
        and best[0]["count"] >= 3
        and best[0]["score"] >= 0.75
        and (len(best) < 2 or best[0]["score"] - best[1]["score"] > 0.1)
    )
    return result(
        "match" if ok else "inconclusive",
        "Distinct event sequence" if ok else "Insufficient or ambiguous event sequence",
        best,
        warnings=["A schedule may differ from actual arrival or broadcast times."],
    )
