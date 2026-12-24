"""Independent flat-earth flyby fixtures with exact sound travel time."""

import csv

import numpy as np
import pytest

from traceclock import doppler
from traceclock.core import iso, parse_time

T0 = parse_time("2003-05-02T20:00:00Z")


def scenario(folder, pair=False):
    obs = folder / "observed.csv"
    tracks = folder / "tracks.csv"
    with tracks.open("w", newline="") as f, obs.open("w", newline="") as o:
        flights, tones = csv.writer(f), csv.writer(o)
        flights.writerow(["flight", "time", "lon", "lat", "alt_m"])
        tones.writerow(["event", "seconds", "frequency"])
        for name, center, height, speed in [
            ("A", 15, 750, 90),
            ("B", 50, 600, 83),
        ][: 2 if pair else 1]:
            for sec in range(-10, 80):
                x = speed * (sec - center)
                flights.writerow(
                    [
                        name,
                        iso(T0 + sec),
                        x / 111319.49 if name == "A" else 0,
                        x / 110574.27 if name == "B" else 0,
                        height,
                    ]
                )
            for dt in np.arange(-12, 12, 0.25):
                distance = np.hypot(dt * speed, height)
                vr = dt * speed**2 / distance
                tones.writerow([name, center + dt + distance / 343, 400 / (1 + vr / 343)])
    options = {"reference": tracks, "start": iso(T0 - 10), "end": iso(T0 + 10), "lat": 0, "lon": 0}
    return obs, options


def test_finds_start(tmp_path):
    obs, options = scenario(tmp_path)
    result = doppler.run(obs, options, tmp_path)
    assert result["status"] == "match"
    assert result["candidates"][0]["time"] == iso(T0)
    assert result["candidates"][0]["score"] > 0.99
    assert (tmp_path / "doppler_fit.csv").exists()


def test_distinct_flights(tmp_path):
    obs, options = scenario(tmp_path, pair=True)
    options["sites"] = [{"lat": 0.02, "lon": 0}, {"lat": 0, "lon": 0}]
    result = doppler.run(obs, options, tmp_path)
    assert result["status"] == "match"
    top = result["candidates"][0]
    assert (top["lat"], top["time"], top["flights"]) == (0, iso(T0), ["A", "B"])


def test_one_flight_ambiguous_sites(tmp_path):
    obs, options = scenario(tmp_path)
    options["sites"] = [{"lat": 0, "lon": 0}, {"lat": 0, "lon": 0.001}]
    assert doppler.run(obs, options, tmp_path)["status"] == "inconclusive"


def test_wrong_tracks_or_time(tmp_path):
    obs, options = scenario(tmp_path)
    options["lon"] = 1
    assert not doppler.run(obs, options, tmp_path)["candidates"]
    options.update(start=iso(T0 + 500), end=iso(T0 + 600))
    assert not doppler.run(obs, options, tmp_path)["candidates"]


def test_rejects_constant_tone_and_noise(tmp_path, monkeypatch):
    t = np.arange(8000 * 15) / 8000
    for samples in (
        np.zeros_like(t),
        np.sin(2 * np.pi * 300 * t),
        np.random.default_rng(100).normal(size=t.size),
    ):
        monkeypatch.setattr(doppler, "audio", lambda path, rate, samples=samples: samples)
        result = doppler.run(tmp_path / "test.wav", {}, tmp_path)
        assert result["status"] == "inconclusive"
        assert not result["candidates"]


def test_extract_audio_fit(tmp_path, monkeypatch):
    _, options = scenario(tmp_path)
    # Numeric test vector constructed on the emission clock.
    t = np.arange(30 * 8000) / 8000
    emit = t.copy()
    for _ in range(20):
        emit = t - np.hypot((emit - 15) * 90, 750) / 343
    data = np.cos(2 * np.pi * 400 * emit)
    monkeypatch.setattr(doppler, "audio", lambda path, rate: data)
    result = doppler.run(tmp_path / "test.wav", options, tmp_path)
    assert result["status"] == "match"
    assert result["candidates"][0]["time"] == iso(T0)


def test_invalid_data(tmp_path):
    obs, options = scenario(tmp_path)
    obs.write_text("seconds,frequency\n0,-3\n")
    with pytest.raises(ValueError, match="positive Hz"):
        doppler.run(obs, options, tmp_path)


def test_does_not_interpolate_track_outages(tmp_path):
    obs, options = scenario(tmp_path)
    options["max_gap_s"] = 0.5
    result = doppler.run(obs, options, tmp_path)
    assert result["status"] == "inconclusive"
    assert not result["candidates"]


def test_extract_csv_is_reusable(tmp_path):
    obs, options = scenario(tmp_path)
    measured = doppler.run(obs, {}, tmp_path / "first")
    assert measured["status"] == "measured"
    options["times"] = [iso(T0), iso(T0 - 10)]
    result = doppler.run(tmp_path / "first" / "doppler_observed.csv", options, tmp_path / "second")
    assert result["status"] == "match"
    assert result["candidates"][0]["time"] == iso(T0)


def test_flight_cannot_explain_two_events(tmp_path):
    obs, options = scenario(tmp_path, pair=True)
    track = options["reference"]
    track.write_text(
        "".join(line for line in track.read_text().splitlines(True) if not line.startswith("B,"))
    )
    assert doppler.run(obs, options, tmp_path)["status"] == "inconclusive"
