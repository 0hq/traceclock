"""Measure a complete CPU Doppler comparison with deterministic CSV input.

Run with the same interpreter, hardware and dependencies against each installed
version. Setup and imports are excluded. CSV loading and artifact writing are timed.
"""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from traceclock import doppler
from traceclock.core import iso


def make_case(folder, dense):
    # Flat-earth fixture independent of Traceclock's ellipsoid model.
    rng = np.random.default_rng(966)
    origin = 1577836800
    tracks, observed = folder / "tracks.csv", folder / "observed.csv"
    with tracks.open("w", newline="") as track, observed.open("w", newline="") as obs:
        positions, tones = csv.writer(track), csv.writer(obs)
        positions.writerow(["flight", "time", "lat", "lon", "alt_m"])
        tones.writerow(["event", "seconds", "frequency"])
        for j in range(4):
            speed, height, center = 99 - 4 * j, 830 + 135 * j, 25 + 38 * j
            times = range(-60, 221, 2) if dense else range(center - 45, center + 45, 2)
            for t in times:
                along = (t - center) * speed
                lon, lat = (along / 111319.49, 0) if j % 2 == 0 else (0, along / 110574.27)
                positions.writerow([f"AC{j}", iso(origin + t), lat, lon, height])
            if j >= 2:
                continue
            for dt in np.arange(-12, 12, 0.25):
                distance = np.hypot(dt * speed, height)
                radial = dt * speed**2 / distance
                noise = rng.normal(0, 0.5)
                tones.writerow(
                    [str(j), center + dt + distance / 343, 387 / (1 + radial / 343) + noise]
                )
    # 21,601 possible starts on a six-hour grid, or 20,001 on a 5 ms grid.
    radius, step = (50, 0.005) if dense else (10800, 1)
    opts = dict(
        reference=tracks,
        lat=0,
        lon=0,
        start=iso(origin - radius),
        end=iso(origin + radius),
        step_s=step,
    )
    return observed, opts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("Expected a positive repeat count")
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for dense in (False, True):
            path, options = make_case(root, dense)

            def measure():
                start = perf_counter()
                run = doppler.run(path, options, root)
                elapsed = perf_counter() - start
                assert run["status"] == "match", run
                first = run["candidates"][0]
                assert first["flights"] == ["AC0", "AC1"]
                return elapsed, first

            measure()
            runs = [measure() for _ in range(args.repeat)]
            print(
                json.dumps(
                    dict(
                        case="dense" if dense else "sparse",
                        median_s=float(np.median([e for e, _ in runs])),
                        repeat=args.repeat,
                        top=runs[0][1],
                    )
                )
            )


if __name__ == "__main__":
    main()
