"""Rank times against environmental records and measured celestial directions."""

import json
import math
import warnings

import numpy as np

from .core import grid, iso, parse_time, peaks, result, rows, site, write_csv


def _rank(times, scores, options, out, columns, caveat, stride):
    sep = float(options.get("separation_s", max(1, stride * 2)))
    if sep <= 0:
        raise ValueError("separation_s must be positive")
    count = int(options.get("top", 10))
    if not 1 <= count <= 100:
        raise ValueError("top must be between 1 and 100")
    if "times" in options:
        indices = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] >= 0.01][:count]
    else:
        indices = peaks(times, scores, sep, count=count, floor=0.01)
    write_csv(
        out / "curve.csv",
        ["time", "score", *columns],
        (
            [iso(t), scores[i], *[v[i] for v in columns.values()]]
            for i, t in enumerate(times)
            if np.isfinite(scores[i])
        ),
    )
    ranked = [
        {
            "time": iso(times[i]),
            "score": float(scores[i]),
            **{k: float(v[i]) for k, v in columns.items()},
        }
        for i in indices
    ]
    return result(
        "measured" if ranked else "inconclusive",
        f"{len(ranked)} compatible peaks in {len(times)} time samples"
        if ranked
        else "No compatible sample within the available coverage",
        ranked,
        ["curve.csv"],
        [caveat],
        samples=len(times),
        covered=int(np.isfinite(scores).sum()),
    )


def environment(path, options, out):
    """Compare observed values/ranges to numeric reference columns at measured offsets."""
    records = rows(path)
    if not records:
        raise ValueError("Empty environmental record")
    axis = np.array([parse_time(row["timestamp"]) for row in records])
    if np.any(np.diff(axis) <= 0):
        raise ValueError("Reference timestamps must be strictly increasing")
    times = grid(options) if "start" in options or "times" in options else axis
    clauses = options["observations"]
    if not clauses:
        raise ValueError("At least one observation is required")
    max_gap = float(options.get("max_gap_s", 0))
    if max_gap < 0:
        raise ValueError("max_gap_s must be nonnegative")
    error = np.zeros(times.size)
    fields = {}
    for i, obs in enumerate(clauses):
        field = obs["field"]
        v = np.array([float(r[field] or "nan") for r in records])
        sigma = float(obs["sigma"])
        lo = float(obs.get("min", obs.get("value", -np.inf)))
        hi = float(obs.get("max", obs.get("value", np.inf)))
        if sigma <= 0 or not np.isfinite(sigma) or lo > hi or not np.isfinite([lo, hi]).any():
            raise ValueError("Use positive sigma and a value or valid min/max range")
        when = times + float(obs.get("seconds", 0))
        j = np.searchsorted(axis, when).clip(0, len(axis) - 1)
        prev = np.maximum(0, j - 1)
        ok = (axis[j] == when) | (
            (axis[j] - axis[prev] <= max_gap) & (when >= axis[0]) & (when <= axis[-1])
        )
        samples = np.interp(when, axis, v)
        samples[~ok] = np.nan
        fields[f"{i + 1}_{field}"] = samples
        error += ((samples - np.clip(samples, lo, hi)) / sigma) ** 2
    scores = np.exp(-0.5 * error / len(clauses))
    return _rank(
        times,
        scores,
        options,
        out,
        fields,
        "Regional observations and predictions are proxies. Several dates may fit equally well.",
        0,
    )


def sky(path, options, out):
    """Compare local horizontal measurements against solar, lunar or stellar positions."""
    from astropy import units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_body
    from astropy.time import Time
    from astropy.utils import iers

    measurements = json.loads(path.read_text(encoding="utf-8"))["observations"]
    if not measurements:
        raise ValueError("Need one or more observations")
    lat, lon = site(options["lat"], options["lon"])
    place = EarthLocation.from_geodetic(
        lon * u.deg, lat * u.deg, float(options.get("alt_m", 0)) * u.m
    )
    times = grid(options, limit=30000)
    error = np.zeros(times.size)
    fields = {}
    terms = 0
    visible = np.ones(times.size, dtype=bool)
    with (
        iers.conf.set_temp("auto_download", False),
        warnings.catch_warnings(record=True) as notices,
    ):
        for i, obs in enumerate(measurements):
            t = Time(times + float(obs.get("seconds", 0)), format="unix", scale="utc")
            body = obs.get("body", "sun")
            if body == "star":
                target = SkyCoord(
                    ra=float(obs["ra_deg"]) * u.deg, dec=float(obs["dec_deg"]) * u.deg, frame="icrs"
                )
            else:
                target = get_body(body, t, place)
            local = target.transform_to(AltAz(obstime=t, location=place))
            alt = local.alt.degree
            az = local.az.degree
            fields[f"{i + 1}_{body}_alt"] = alt
            fields[f"{i + 1}_{body}_az"] = az
            visible &= alt > 0
            pos = dict(obs)
            if "shadow_bearing_deg" in obs:
                if body != "sun":
                    raise ValueError("Shadow observations require the Sun")
                pos["az_deg"] = (float(obs["shadow_bearing_deg"]) + 180) % 360
            if "shadow_m" in obs:
                if body != "sun" or min(float(obs["height_m"]), float(obs["shadow_m"])) <= 0:
                    raise ValueError("Shadow needs sun, positive height and length")
                pos["alt_deg"] = math.degrees(
                    math.atan2(float(obs["height_m"]), float(obs["shadow_m"]))
                )
            if "az_deg" not in pos and "alt_deg" not in pos:
                raise ValueError("Supply an altitude, azimuth or shadow observation")
            for k, actual in [("az_deg", az), ("alt_deg", alt)]:
                if k in pos:
                    sigma = float(obs.get("sigma_deg", 1))
                    if not np.isfinite(sigma) or sigma <= 0:
                        raise ValueError("Use positive sigma_deg")
                    diff = actual - float(pos[k])
                    if k == "az_deg":
                        diff = (diff + 180) % 360 - 180
                    error += (diff / sigma) ** 2
                    terms += 1
    scores = np.exp(-0.5 * error / terms)
    scores[~visible] = 0
    report = _rank(
        times,
        scores,
        options,
        out,
        fields,
        "Assumes true north, level ground, geometric altitude, no refraction and fixed stellar coordinates.",
        float(options.get("step_s", 60)),
    )
    report["warnings"] += list(dict.fromkeys(str(w.message)[:200] for w in notices))
    return report
