"""Compare historical flyby tones with archived 3-D flight tracks."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .core import grid, iso, parse_time
from .media import audio

_RATE = 8000


def _xyz(lat, lon, alt):
    """Geodetic coordinates to Earth-centred Earth-fixed metres (WGS84)."""
    lat, lon, alt = np.asarray([lat, lon, alt], dtype=float)
    if not (np.all(np.abs(lat) <= 90) and np.all(np.abs(lon) <= 180) and np.all(np.isfinite(alt))):
        raise ValueError("Invalid latitude, longitude or altitude")
    phi, lam = np.radians([lat, lon])
    e2 = 0.00669437999014
    n = 6378137.0 / np.sqrt(1.0 - e2 * np.sin(phi) ** 2)
    r = (n + alt) * np.cos(phi)
    return np.stack([r * np.cos(lam), r * np.sin(lam), (n * (1 - e2) + alt) * np.sin(phi)], axis=-1)


def _rows(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError(f"{Path(path).name} requires {', '.join(sorted(fields))}")
        yield from reader


def _tracks(path, max_gap):
    tracks = defaultdict(list)
    for row in _rows(path, {"time", "lat", "lon", "alt_m"}):
        key = row.get("flight") or "1"
        tracks[key].append(
            (parse_time(row["time"]), float(row["lat"]), float(row["lon"]), float(row["alt_m"]))
        )
    result = {}
    for key, rows in tracks.items():
        rows.sort(key=lambda row: row[0])
        t, lat, lon, height = np.asarray(rows, dtype=float).T
        if len(t) < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("Each flight needs at least two distinct, nonduplicated times")
        xyz = _xyz(lat, lon, height)
        # Never interpolate across gaps in a flight log.
        result[key] = [
            (t[idx], xyz[idx])
            for idx in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > max_gap) + 1)
            if len(idx) >= 2
        ]
    return result


def _prediction(t, xyz, observer, c):
    """Interpolate positions, then calculate Doppler shift on the arrival clock."""
    # Subdivide sparse tracks before differentiating near closest approach.
    emission = np.linspace(t[0], t[-1], int(np.ceil((t[-1] - t[0]) * 4)) + 1)
    # Exclude near-duplicate timestamps that would destabilise the derivative.
    emission = np.union1d(emission, t)
    emission = emission[np.r_[True, np.diff(emission) > 1e-5]]
    if len(emission) < 2:
        return None
    pos = np.column_stack([np.interp(emission, t, x) for x in xyz.T])
    distance = np.linalg.norm(pos - observer, axis=1)
    # A positive range rate stretches the interval between arriving wavefronts.
    stretch = 1.0 + np.gradient(distance, emission) / c
    arrival = emission + distance / c
    if np.min(stretch) <= 0 or np.min(np.diff(arrival)) <= 0:
        return None  # No single-valued subsonic prediction.
    return arrival, -np.log(stretch)


def _peaks(samples, start, end, band):
    """Strongest local spectral peak of each overlapping half-second frame."""
    low, high = map(float, band)
    if not 0 < low < high < _RATE / 2:
        raise ValueError("band_hz must be between 0 and 4000 Hz")
    if not 0 <= start < end <= len(samples) / _RATE + 1e-6:
        raise ValueError("Event window must lie within the recording")
    size, nfft = _RATE // 2, _RATE * 2
    window = np.hanning(size)
    a, b = max(1, math.ceil(low * nfft / _RATE)), math.floor(high * nfft / _RATE)
    if b - a < 20:
        raise ValueError("Use a spectral band at least 10 Hz wide")
    rows = []
    for k in range(round(start * _RATE), round(end * _RATE) - size + 1, size // 2):
        y = samples[k : k + size]
        mag = np.abs(np.fft.rfft((y - y.mean()) * window, nfft))[a : b + 1]
        i = int(np.argmax(mag))
        if i == 0 or i == len(mag) - 1 or mag[i] <= 5 * np.median(mag):
            continue
        left, peak, right = np.log(np.maximum(mag[i - 1 : i + 2], 1e-20))
        denom = 2 * peak - left - right
        correction = 0.5 * (right - left) / denom if denom > 0 else 0.0
        rows.append(((k + size / 2) / _RATE, (i + a + correction) * _RATE / nfft))
    return rows


def _observations(path, options):
    groups = defaultdict(list)
    if path.suffix.lower() == ".csv":
        for row in _rows(path, {"seconds", "frequency"}):
            groups[row.get("event") or "1"].append((float(row["seconds"]), float(row["frequency"])))
    else:
        samples = audio(path, rate=_RATE)
        for i, config in enumerate(options.get("events", [{}]), start=1):
            groups[str(i)] = _peaks(
                samples,
                float(config.get("start_s", 0)),
                float(config.get("end_s", len(samples) / _RATE)),
                config.get("band_hz", options.get("band_hz", [60, 1200])),
            )
    result = {}
    for key, rows in groups.items():
        pairs = np.array(sorted(rows), dtype=float).reshape((-1, 2))
        t, f = pairs.T
        if (
            not np.isfinite(pairs).all()
            or np.any(t < 0)
            or np.any(f <= 0)
            or np.any(np.diff(t) == 0)
        ):
            raise ValueError("Each event requires distinct nonnegative seconds and positive Hz")
        result[key] = t, np.log(f)
    return result


def _quality(t, log_f):
    if len(t) < 12 or np.ptp(t) < 5:
        return False
    if np.ptp(np.percentile(log_f, [5, 95])) < 0.04:
        return False
    # A random sequence of spectral peaks can have large variance too.
    return np.median(np.abs(np.diff(log_f))) < 0.2 * np.ptp(log_f)


def _compare(arrival, log_factor, offsets, observed, starts):
    """Fit the unknown emitted frequency as one constant per flyby."""
    pred = np.interp(starts[:, None] + offsets, arrival, log_factor)
    errors = observed - pred
    intercept = errors.mean(axis=1)
    errors -= intercept[:, None]
    rmse = np.sqrt(np.einsum("ij,ij->i", errors, errors) / len(offsets))
    # Require both shape agreement and low absolute pitch error.
    # Reserve zero for missing coverage, even when a poor fit would underflow.
    log_score = -0.5 * ((rmse / 0.025) ** 2 + (rmse / observed.std()) ** 2)
    score = np.exp(np.maximum(log_score, -700))
    return score, intercept, rmse


def _assign(scores):
    """Maximum-sum, one-to-one assignment on all covered starts.

    A zero means no comparison. Never allow a missing pairing to displace a
    complete assignment, even if one of the covered scores is extremely low.
    """
    _, events, flights = scores.shape
    if events > flights:
        return np.empty(0, dtype=int), np.empty((0, events), dtype=int), np.empty((0, events))
    starts = np.flatnonzero(scores.any(axis=2).all(axis=1))
    # A single event or distinct row maxima need no combinatorial search.
    active = scores[starts]
    best = active.argmax(axis=2)
    if events == 2:
        conflict = np.flatnonzero(best[:, 0] == best[:, 1])
        if conflict.size:
            # If both rows prefer one flight, an optimal assignment gives
            # that flight to one row and its best available rival to the other.
            rows = active[conflict]
            pair = np.arange(len(conflict))
            winner = best[conflict, 0]
            preferred = rows[pair, :, winner]
            rows[pair, :, winner] = 0
            alternatives = rows.argmax(axis=2)
            backup = rows.max(axis=2)
            loss = np.where(backup > 0, preferred - backup, np.inf)
            give_up = loss.argmin(axis=1)
            best[conflict, give_up] = alternatives[pair, give_up]
    elif events > 2:
        conflicts = np.any(np.diff(np.sort(best, axis=1), axis=1) == 0, axis=1)
        for i in np.flatnonzero(conflicts):
            matrix = active[i]
            _, best[i] = linear_sum_assignment(np.where(matrix > 0, matrix, -events), maximize=True)
    selected = np.take_along_axis(active, best[:, :, None], axis=2)[:, :, 0]
    ok = (selected > 0).all(axis=1)
    if events == 2:
        # Both alternatives can be missing, leaving a duplicate choice.
        ok &= best[:, 0] != best[:, 1]
    return starts[ok], best[ok], selected[ok]


def _search(events, tracks, observer, c, starts):
    """Retain only the five separated hypotheses that can reach the final list."""
    if len(events) > len(tracks):
        return [], np.empty(0, dtype=int)
    scores = np.zeros((len(starts), len(events), len(tracks)))
    first = starts[0] + min(t[0] for t, _ in events.values())
    last = starts[-1] + max(t[-1] for t, _ in events.values())
    for j, segments in enumerate(tracks.values()):
        for t, xyz in segments:
            # Valid arrival curves are monotone, so endpoint checks are exact.
            if t[0] > last or t[-1] + np.linalg.norm(xyz[-1] - observer) / c < first:
                continue
            forecast = _prediction(t, xyz, observer, c)
            if forecast is None:
                continue
            for i, (offsets, observed) in enumerate(events.values()):
                lo = np.searchsorted(starts, forecast[0][0] - offsets[0])
                hi = np.searchsorted(starts, forecast[0][-1] - offsets[-1], side="right")
                block = max(1, min(2048, 262144 // len(offsets)))
                for a in range(lo, hi, block):
                    b = min(a + block, hi)
                    score, _, _ = _compare(*forecast, offsets, observed, starts[a:b])
                    scores[a:b, i, j] = np.maximum(scores[a:b, i, j], score)
    valid, ids, values = _assign(scores)
    flights = list(tracks)
    results = []
    if valid.size:
        means = values.mean(axis=1)
        times = starts[valid]
        for _ in range(5):
            i = int(means.argmax())
            if means[i] <= 0:
                break
            results.append(
                (
                    float(means[i]),
                    int(valid[i]),
                    [flights[j] for j in ids[i]],
                    float(values[i].min()),
                )
            )
            means[np.abs(times - times[i]) < 3] = 0
    return results, valid


def _write_fit(out, events, tracks, site, c, start, ids):
    with (out / "doppler_fit.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["event", "flight", "seconds", "observed_hz", "predicted_hz", "source_hz"])
        for (key, (offsets, observed)), flight in zip(events.items(), ids):
            best = None
            for t, xyz in tracks[flight]:
                if (
                    t[0] - offsets[0] > start
                    or t[-1] + np.linalg.norm(xyz[-1] - site) / c - offsets[-1] < start
                ):
                    continue
                forecast = _prediction(t, xyz, site, c)
                if forecast is None:
                    continue
                arrival, factor = forecast
                if start < arrival[0] - offsets[0] or start > arrival[-1] - offsets[-1]:
                    continue
                _, intercept, rmse = _compare(*forecast, offsets, observed, np.array([start]))
                if best is None or rmse[0] < best[0]:
                    hz = np.exp(np.interp(start + offsets, arrival, factor) + intercept[0])
                    best = rmse[0], hz, math.exp(intercept[0])
            if best is not None:
                for sec, actual, predicted in zip(offsets, np.exp(observed), best[1]):
                    writer.writerow([key, flight, sec, actual, predicted, best[2]])


def run(path: Path, options: dict, out: Path) -> dict:
    """Rank a finite set of public sites and UTC starts against archival flight tracks."""
    events = _observations(path, options)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "doppler_observed.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["event", "seconds", "frequency"])
        for key, (t, log_f) in events.items():
            for sec, freq in zip(t, np.exp(log_f)):
                writer.writerow([key, sec, freq])
    result = {
        "status": "inconclusive",
        "summary": "Need a sustained, varying tone in each selected event.",
        "artifacts": ["doppler_observed.csv"],
        "warnings": [
            "Assumes a stationary microphone and stable emitted pitch. Scores are fit measures, not probabilities."
        ],
        "details": {"event_samples": {k: len(v[0]) for k, v in events.items()}},
        "candidates": [],
    }
    if not events or not all(_quality(*pair) for pair in events.values()):
        return result
    if not options.get("reference"):
        result.update(
            status="measured", summary="Extracted tones. Supply archived tracks to compare."
        )
        return result
    if "start" not in options and "times" not in options:
        raise ValueError("Doppler comparison needs a UTC start")
    starts = grid(options, step=1)
    c = float(options.get("sound_speed", 343))
    gap = float(options.get("max_gap_s", 10))
    if not (250 <= c <= 400 and 0 < gap <= 120):
        raise ValueError("Check sound_speed and max_gap_s")
    sites = options.get("sites", [options])
    if not sites or any("lat" not in s or "lon" not in s for s in sites):
        raise ValueError("Supply lat and lon for each candidate site")
    tracks = _tracks(options["reference"], gap)
    size = len(starts)
    if size * len(sites) * len(events) * max(1, len(tracks)) > 1000000:
        raise ValueError(
            "Search too large. Narrow times, sites or tracks to one million comparisons."
        )
    rows = []
    covered = np.zeros(size, dtype=bool)
    for j, site in enumerate(sites):
        observer = _xyz(site["lat"], site["lon"], site.get("alt_m", 0))
        local, valid = _search(events, tracks, observer, c, starts)
        covered[valid] = True
        for score, k, ids, weakest in local:
            rows.append((score, k, j, ids, weakest))
    result["details"]["tested_start_count"] = int(covered.sum())
    result["details"].update(sites=len(sites), start_count=size, flights=len(tracks), sound_speed=c)
    if size > 1 and covered.sum() == 1:
        result["warnings"].append(
            "Only one requested start had a complete comparison. Widen track coverage."
        )
    if not rows:
        result["summary"] = "No usable fit with continuous flight coverage for all events."
        return result
    rows.sort(key=lambda row: -row[0])
    top, idx, site_idx, flights, weakest = rows[0]
    if top < 0.80 or weakest < 0.65:
        result["summary"] = "Predicted shifts do not sufficiently explain the observed pitch."
        result["details"]["best_score"] = top
        return result
    for score, k, j, ids, _ in rows[:5]:
        site = sites[j]
        result["candidates"].append(
            {
                "time": iso(float(starts[k])),
                "lat": float(site["lat"]),
                "lon": float(site["lon"]),
                "alt_m": float(site.get("alt_m", 0)),
                "flights": ids,
                "score": score,
            }
        )
    site = sites[site_idx]
    observer = _xyz(site["lat"], site["lon"], site.get("alt_m", 0))
    _write_fit(out, events, tracks, observer, c, starts[idx], flights)
    result["artifacts"].append("doppler_fit.csv")
    if len(events) == 1 and len(sites) > 1:
        result["summary"] = "One flyby cannot reliably disambiguate sites. Candidate fits only."
    elif len(rows) > 1 and result["candidates"][1]["score"] >= top - 0.05:
        result["summary"] = "Competing sites or times give similarly good fits."
    else:
        result.update(
            status="match", summary="Doppler curve agrees with a tested site and UTC start."
        )
    result["warnings"].append(
        "Only supplied sites and times were tested. A match cannot establish provenance."
    )
    return result
