"""Compare a user-labelled photograph sky mask to local north-up cloud masks."""

import math
from pathlib import Path

import cv2
import numpy as np

from .core import iso, parse_time, result, site, write_csv


def mask(path):
    a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if a is None:
        raise ValueError(f"Cannot read {Path(path).name}")
    return a


def run(path, options, out):
    lat, lon = site(options["lat"], options["lon"])
    if abs(lat) > 85:
        raise ValueError("Local projection requires latitude within ±85 degrees")
    view = mask(path)
    h, w = view.shape
    fov = float(options["hfov_deg"])
    if not 0 < fov < 170:
        raise ValueError("hfov_deg must be between 0 and 170")
    f = w / 2 / math.tan(math.radians(fov / 2))
    y, x = np.where((view < 64) | (view > 191))
    sample = slice(None, None, max(1, len(y) // 75000))
    y, x = y[sample], x[sample]
    truth = view[y, x] > 191
    u, v = (x - (w - 1) / 2) / f, ((h - 1) / 2 - y) / f
    pitch, heading = np.deg2rad([float(options["pitch_deg"]), float(options["heading_deg"])])
    forward = np.cos(pitch) - v * np.sin(pitch)
    up = np.sin(pitch) + v * np.cos(pitch)
    keep = up > 0.08
    east = (forward * np.sin(heading) + u * np.cos(heading))[keep] / up[keep]
    north = (forward * np.cos(heading) - u * np.sin(heading))[keep] / up[keep]
    truth = truth[keep]
    if len(truth) < 100 or np.std(truth) < 0.1:
        return result(
            "inconclusive", "Need at least 100 labelled sky pixels with clear and cloudy areas"
        )
    folder = Path(options["reference"])
    heights = options["heights_m"]
    if not heights or min(heights) <= 0:
        raise ValueError("Supply positive cloud heights above the camera")
    # Each directory entry is self-contained. No arbitrary file names from manifests.
    import csv

    with (folder / "frames.csv").open(encoding="utf-8-sig", newline="") as fp:
        frames = list(csv.DictReader(fp))
    ranked = []
    for row in frames:
        name = row["filename"]
        if Path(name).name != name:
            raise ValueError("Use bare image filenames")
        t = iso(parse_time(row["timestamp"]))
        left, bottom, right, top = [float(row[k]) for k in ["west", "south", "east", "north"]]
        if not left < right or not bottom < top:
            raise ValueError("Invalid geographic bounds")
        ref = mask(folder / name)
        best = None
        for z in heights:
            xx = np.floor(
                (lon + east * z / (111320 * np.cos(np.deg2rad(lat))) - left)
                / (right - left)
                * ref.shape[1]
            ).astype(int)
            yy = np.floor((top - lat - north * z / 111320) / (top - bottom) * ref.shape[0]).astype(
                int
            )
            inside = (xx >= 0) & (xx < ref.shape[1]) & (yy >= 0) & (yy < ref.shape[0])
            rr = ref[yy.clip(0, ref.shape[0] - 1), xx.clip(0, ref.shape[1] - 1)]
            ok = inside & ((rr < 64) | (rr > 191))
            n = len(np.unique(yy[ok] * ref.shape[1] + xx[ok]))
            if ok.mean() < 0.8 or n < 12 or np.std(truth[ok]) < 0.1 or np.std(rr[ok] > 191) < 0.1:
                continue
            score = float(np.corrcoef(truth[ok], rr[ok] > 191)[0, 1])
            if best is None or score > best["score"]:
                best = dict(time=t, score=max(0.0, score), height_m=z, cells=n, frame=name)
        if best and best["score"] > 0:
            ranked.append(best)
    ranked.sort(key=lambda r: -r["score"])
    write_csv(
        out / "clouds.csv",
        ["time", "score", "height_m", "cells", "frame"],
        (r.values() for r in ranked),
    )
    return result(
        "measured" if ranked else "inconclusive",
        f"{len(ranked)} positively correlated frames of {len(frames)}",
        ranked[:10],
        ["clouds.csv"],
        [
            "Exploratory. Flat single cloud layer, rectilinear camera, zero roll, local projection. Satellite parallax and cloud motion matter."
        ],
    )
