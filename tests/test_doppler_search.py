"""Sparse coverage, branch equivalence and noisy numeric-flight controls."""

import csv
import itertools

import numpy as np
import pytest

from traceclock import doppler
from traceclock.core import iso, parse_time


@pytest.mark.parametrize("events,flights", [(1, 3), (2, 2), (2, 4), (3, 4), (4, 4), (4, 2)])
def test_assignment_matches_exhaustive_search(events, flights):
    # Quantization creates exact ties. Zeros are missing pairings.
    rng = np.random.default_rng(111)
    batch = rng.integers(0, 6, size=(80, events, flights)) / 5
    batch[rng.random(batch.shape) < 0.25] = 0
    batch[0] = 0
    starts, ids, chosen = doppler._assign(batch)
    wanted = {}
    indices = np.arange(events)
    for k, matrix in enumerate(batch):
        for permutation in itertools.permutations(range(flights), events):
            row = matrix[indices, permutation]
            if row.min() > 0:
                wanted[k] = max(wanted.get(k, 0), row.sum())
    assert list(starts) == list(wanted)
    assert np.allclose(chosen.sum(axis=1), list(wanted.values()))
    for k, selection, r in zip(starts, ids, chosen):
        assert len(set(selection)) == events
        assert np.array_equal(r, batch[k, indices, selection])


@pytest.mark.parametrize("count", [0, 1, 12003])
def test_collision_and_missing_rivals(count):
    scores = np.tile([[[0.99, 0, 0], [0.98, 0.03, 0]]], (count, 1, 1))
    starts, ids, values = doppler._assign(scores)
    assert len(starts) == count
    assert (ids == [0, 1]).all()
    assert (values == [0.99, 0.03]).all()
    scores[:, 1, 1] = 0
    assert len(doppler._assign(scores)[0]) == 0


T0 = parse_time("2001-08-01T00:00:00Z")


def _archive(tmp_path, shifts):
    rng = np.random.default_rng(62)
    tracks = tmp_path / "routes.csv"
    observation = tmp_path / "arrival.csv"
    with tracks.open("w", newline="") as flight, observation.open("w", newline="") as obs:
        writer = csv.writer(flight)
        writer.writerow(["time", "lat", "lon", "alt_m", "flight"])
        for shift in shifts:
            for sec in range(-36, 51, 2):
                writer.writerow([iso(T0 + sec + shift), 0, 90 * sec / 111319.49, 880, "fl1"])
        peaks = csv.writer(obs)
        peaks.writerow(["seconds", "frequency"])
        for dt in np.arange(-13, 13, 0.25):
            # Drop some measurements, jitter pitch, account for propagation.
            if rng.random() < 0.1:
                continue
            r = np.hypot(880, dt * 90)
            pitch = 445 / (1 + dt * 90**2 / (343 * r))
            peaks.writerow([18 + dt + r / 343, pitch + rng.normal(0, 0.8)])
    return observation, dict(
        reference=tracks, lat=0, lon=0, start=iso(T0 - 43000), end=iso(T0 + 43000)
    )


def test_sparse_archive(tmp_path):
    query, opts = _archive(tmp_path, [0])
    r = doppler.run(query, opts, tmp_path)
    assert r["status"] == "match"
    assert r["candidates"][0]["time"] == iso(T0 - 18)
    assert r["details"]["start_count"] == 86001
    assert 1 < r["details"]["tested_start_count"] < 100
    assert len(r["candidates"]) == 5
    times = [parse_time(c["time"]) for c in r["candidates"]]
    assert min(np.diff(sorted(times))) >= 3


def test_repeated_track_remains_ambiguous(tmp_path):
    query, opts = _archive(tmp_path, [0, 3600])
    r = doppler.run(query, opts, tmp_path)
    assert r["status"] == "inconclusive"
    assert {c["time"] for c in r["candidates"][:2]} == {iso(T0 - 18), iso(T0 + 3600 - 18)}


def test_partial_time_coverage(tmp_path):
    query, opts = _archive(tmp_path, [0])
    opts["times"] = [iso(T0 - 18), iso(T0 + 1000)]
    r = doppler.run(query, opts, tmp_path)
    assert r["details"]["tested_start_count"] == 1
    assert any("one requested start" in message for message in r["warnings"])


def test_input_outside_search_does_not_build_prediction(tmp_path, monkeypatch):
    query, opts = _archive(tmp_path, [-90000, 90000])
    monkeypatch.setattr(
        doppler, "_prediction", lambda *args: pytest.fail("unexpected interpolation")
    )
    r = doppler.run(query, opts, tmp_path)
    assert r["status"] == "inconclusive"
    assert r["details"]["tested_start_count"] == 0


def test_out_of_bounds_track_sample(tmp_path):
    query, opts = _archive(tmp_path, [0])
    with opts["reference"].open("a") as f:
        f.write(f"{iso(T0 + 510)},nan,0,800,fl1\n")
    with pytest.raises(ValueError, match="Invalid latitude"):
        doppler.run(query, opts, tmp_path)


def test_large_errors_do_not_impersonate_missing_coverage():
    scores, _, _ = doppler._compare(
        np.arange(15), np.zeros(15), np.arange(15), np.arange(15), np.array([0])
    )
    assert 0 < scores[0] < 1e-100
