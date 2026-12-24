"""UTC, coordinate and evidence utilities shared by all analyzers."""

import csv
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def parse_time(value):
    """Return POSIX seconds. Never interpret an unspecified local time as UTC."""
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp requires Z or an explicit UTC offset: {value}")
    return dt.timestamp()


def iso(seconds):
    dt = datetime.fromtimestamp(float(seconds), timezone.utc)
    precision = "microseconds" if dt.microsecond % 1000 else "milliseconds"
    return dt.isoformat(timespec=precision).replace("+00:00", "Z")


def site(lat, lon):
    lat, lon = float(lat), float(lon)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Invalid latitude or longitude")
    return lat, lon


def grid(options, step=60, limit=100000):
    if "times" in options:
        points = sorted(set(map(parse_time, options["times"])))
        if not 1 <= len(points) <= limit:
            raise ValueError(f"Supply 1 to {limit} unique candidate times")
        return np.array(points)
    start = parse_time(options["start"])
    end = parse_time(options.get("end", options["start"]))
    delta = float(options.get("step_s", step))
    if end < start or not math.isfinite(delta) or delta <= 0:
        raise ValueError("Expected end >= start and positive step_s")
    n = math.floor((end - start) / delta + 1e-9) + 1
    if n > limit:
        raise ValueError(f"{n} samples exceeds {limit}. Increase step_s or shorten the range")
    return start + np.arange(n) * delta


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, data):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(data)


def result(status, summary, candidates=(), artifacts=(), warnings=(), **details):
    return {
        "status": status,
        "summary": summary,
        "candidates": list(candidates),
        "artifacts": list(artifacts),
        "warnings": list(warnings),
        "details": details,
    }


def peaks(times, scores, separation, count=8, floor=0.0):
    """Thin adjacent bins without discarding distinct local maxima."""
    good = np.where(np.isfinite(scores), scores, -np.inf)
    idx = np.flatnonzero(
        (good >= np.r_[-np.inf, good[:-1]]) & (good >= np.r_[good[1:], -np.inf]) & (good >= floor)
    )
    chosen = []
    for i in idx[np.argsort(-good[idx], kind="stable")]:
        if all(abs(times[j] - times[i]) >= separation for j in chosen):
            chosen.append(int(i))
        if len(chosen) >= count:
            break
    return chosen
