"""Relative time alignment for recordings, scalar traces and event schedules."""

from pathlib import Path

import numpy as np
from scipy import signal

from .core import iso, parse_time, peaks, result, rows, write_csv
from .media import audio


def _trace(path, rate):
    if Path(path).suffix.lower() != ".csv":
        return audio(path, rate).astype(float), None, 0.0
    records = rows(path)
    if len(records) < 4:
        raise ValueError("Need at least 4 trace samples")
    key = "timestamp" if "timestamp" in records[0] else "seconds"
    values = np.array([float(r.get("value", r.get("frequency"))) for r in records])
    t = np.array([parse_time(r[key]) if key == "timestamp" else float(r[key]) for r in records])
    if not np.isfinite(values).all() or not np.allclose(np.diff(t), 1 / rate, atol=1e-5):
        raise ValueError("Trace requires finite, regularly spaced samples at rate_hz")
    return values, float(t[0]) if key == "timestamp" else None, float(records[0].get("seconds", 0))


def _onsets(x, rate):
    """Bandwise log spectral change is less sensitive to mic coloration."""
    hop = rate // 50
    if hop < 8 or len(x) < 8 * hop:
        raise ValueError("Onsets need >400 Hz and a longer recording")
    _, _, s = signal.stft(
        x, fs=rate, nperseg=hop * 4, noverlap=hop * 3, boundary=None, padded=False
    )
    bands = np.array([np.mean(abs(v) ** 2, axis=0) for v in np.array_split(s[1:], 12)])
    floor = np.mean(bands, axis=1, keepdims=True) * 1e-4 + 1e-15
    return np.maximum(0, np.diff(np.log(bands + floor))).mean(axis=0), rate / hop


def _correlate(x, y):
    """Pearson correlation against every complete window of x."""
    y = y - y.mean()
    n = y.size
    norm = np.linalg.norm(y)
    if norm < 1e-10:
        raise ValueError("No variation")

    def window(a):
        cs = np.r_[0.0, np.cumsum(a, dtype=float)]
        return cs[n:] - cs[:-n]

    energy = window(x * x) - window(x) ** 2 / n
    numer = signal.correlate(x, y, mode="valid", method="fft")
    den = norm * np.sqrt(np.maximum(energy, 0))
    valid = energy > max(np.max(energy) * 1e-11, 1e-20)
    return np.clip(np.divide(numer, den, out=np.zeros_like(den), where=valid), -1, 1)


def run(path, options, out):
    rate = int(options.get("rate_hz", 1 if path.suffix.lower() == ".csv" else 8000))
    if rate < 1:
        raise ValueError("Use a positive integer sample rate")
    x, anchor, x0 = _trace(options["reference"], rate)
    y, _, y0 = _trace(path, rate)
    if "start" in options:
        anchor = parse_time(options["start"]) + x0
    feature = options.get("feature", "waveform")
    if feature == "onsets":
        x, _ = _onsets(x, rate)
        y, rate = _onsets(y, rate)
    elif feature != "waveform":
        raise ValueError("feature must be waveform or onsets")
    if len(y) < max(12, rate // 2) or len(x) < len(y):
        raise ValueError("Need >=12 samples, >=0.5 s, and a reference at least as long as input")
    if min(np.std(x), np.std(y)) < 1e-10:
        return result("inconclusive", "Flat signal or silent recording")
    x = x - x.mean()
    drift = options.get("drift_ppm", [0])
    if not isinstance(drift, list) or not 1 <= len(drift) <= 101:
        raise ValueError("Use a list of 1 to 101 drift_ppm hypotheses")
    separation = float(options.get("separation_s", max(2 / rate, 0.5)))
    if separation <= 0:
        raise ValueError("Need positive separation_s")
    choices = []
    for ppm in drift:
        if not -100000 <= ppm <= 100000:
            raise ValueError("Limit drift to ±100000 ppm")
        factor = 1 + ppm / 1e6
        length = round((len(y) - 1) * factor) + 1
        if length > len(x):
            continue
        q = y if ppm == 0 else np.interp(np.arange(length) / factor, np.arange(len(y)), y)
        corr = _correlate(x, q)
        t = np.arange(corr.size) / rate
        for i in peaks(t, abs(corr), separation):
            item = {
                "offset_s": float(t[i] + x0 - y0 * factor),
                "score": float(abs(corr[i])),
                "polarity": 1 if corr[i] >= 0 else -1,
                "drift_ppm": ppm,
                "uncertainty_s": 1 / rate,
            }
            if anchor is not None:
                item["time"] = iso(anchor + t[i] - y0 * factor)
            choices.append(item)
    ranked = []
    for c in sorted(choices, key=lambda k: -k["score"]):
        if all(abs(c["offset_s"] - d["offset_s"]) >= separation for d in ranked):
            ranked.append(c)
        if len(ranked) == 8:
            break
    if not ranked:
        return result("inconclusive", "No full window at the tested speeds")
    top = ranked[0]
    margin = top["score"] - (ranked[1]["score"] if len(ranked) > 1 else 0)
    ok = top["score"] >= float(options.get("min_score", 0.65)) and margin >= float(
        options.get("min_margin", 0.08)
    )
    fields = list(top)
    write_csv(out / "offsets.csv", fields, ([r[f] for f in fields] for r in ranked))
    scale = 1 + top["drift_ppm"] / 1e6
    index = round((top["offset_s"] - x0 + y0 * scale) * rate)
    sample = np.unique(np.linspace(0, len(y) - 1, num=min(500, len(y)), dtype=int))
    points = np.minimum(index + sample * scale, len(x) - 1)
    base = points.astype(int)
    segment = x[base] + (points - base) * (x[np.minimum(base + 1, len(x) - 1)] - x[base])

    def norm(a):
        return (a - np.mean(a)) / max(1e-12, np.std(a))

    write_csv(
        out / "alignment.csv",
        ["seconds", "query_z", "reference_z"],
        zip(sample / rate + y0, norm(y[sample]) * top["polarity"], norm(segment)),
    )
    return result(
        "match" if ok else "inconclusive",
        f"Best offset {top['offset_s']:+.4f} s into reference"
        if ok
        else "Weak or repeated alignment",
        ranked,
        ["offsets.csv", "alignment.csv"],
        ["Offset applies to decoded samples. Check edits and encoder delays."],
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
