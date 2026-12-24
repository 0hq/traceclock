"""Deterministic ENF channel and matching controls. No network or media assets."""

import csv

import cv2
import numpy as np
import pytest

from traceclock import enf
from traceclock.core import iso, parse_time

BASE = parse_time("2025-02-01T20:00:00+01:00")
OFFSET = 427
LENGTH = 105


def grid(nominal=50, seed=33):
    rng = np.random.default_rng(seed)
    return nominal + np.convolve(rng.normal(0, 0.055, 1500), np.ones(5) / 5, "same")


def phase(track, sample_times, harmonic):
    # Continuous phase at nonintegral times, with piecewise-constant
    # frequency centered on each exact reference second.
    time = sample_times + OFFSET + 0.5
    i = time.astype(int)
    cycles = np.r_[0, np.cumsum(track)]
    return 2 * np.pi * harmonic * (cycles[i] + track[i] * (time - i))


def tone(track, harmonic=1):
    t = np.arange(LENGTH * 2000) / 2000
    noise = np.random.default_rng(42).normal(0, 0.15, len(t))
    return 0.4 * np.cos(phase(track, t, harmonic)) + noise


def reference(tmp_path, values, neso=False):
    file = tmp_path / "grid.csv"
    with file.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dtm", "f"] if neso else ["timestamp", "frequency"])
        for i, f in enumerate(values):
            if np.isfinite(f):
                stamp = iso(BASE + i)
                writer.writerow([stamp[:19].replace("T", " ") if neso else stamp, f])
    return file


def verify_start(result):
    assert result["status"] == "match", result
    best = result["candidates"][0]
    assert abs(parse_time(best["time"]) - (BASE + OFFSET)) <= 1
    assert 0.85 < best["score"] <= 1


@pytest.mark.parametrize(("nominal", "harmonic"), [(50, 1), (60, 2), (50, 3)])
def test_audio(tmp_path, monkeypatch, nominal, harmonic):
    values = grid(nominal)
    monkeypatch.setattr(enf, "audio", lambda path, rate: tone(values, harmonic))
    options = {"reference": reference(tmp_path, values, neso=True), "nominal": nominal}
    result = enf.run(None, options, tmp_path)
    verify_start(result)
    assert result["details"]["harmonic"] == harmonic
    assert result["artifacts"] == ["enf.csv", "enf-match.csv"]
    with (tmp_path / "enf-match.csv").open() as stream:
        first = next(csv.DictReader(stream))
        assert parse_time(first["timestamp"]) == BASE + OFFSET + 3
        assert abs(float(first["observed_hz"]) - float(first["reference_hz"])) < 0.02


def test_export_as_reference(tmp_path, monkeypatch):
    values = grid()
    monkeypatch.setattr(enf, "audio", lambda path, rate: tone(values))
    source = tmp_path / "source"
    result = enf.run(None, {"start": iso(BASE + OFFSET)}, source)
    assert result["status"] == "measured"
    monkeypatch.setattr(enf, "audio", lambda path, rate: tone(values, 2))
    result = enf.run(None, {"reference": source / "enf.csv"}, tmp_path / "query")
    verify_start(result)


@pytest.mark.parametrize("control", ["absent", "static", "short", "noise"])
def test_reject_no_fingerprint(tmp_path, monkeypatch, control):
    t = np.arange(LENGTH * 2000) / 2000
    values = {
        "absent": np.zeros_like(t),
        "static": np.sin(2 * np.pi * 50.025 * t),
        "short": tone(grid())[:16000],
        "noise": np.random.default_rng(500).normal(size=len(t)),
    }[control]
    monkeypatch.setattr(enf, "audio", lambda path, rate: values)
    result = enf.run(None, {"reference": reference(tmp_path, grid())}, tmp_path)
    assert result["status"] == "inconclusive"
    assert result["candidates"] == []


@pytest.mark.parametrize("control", ["missing", "ambiguous", "wrong"])
def test_bad_reference(tmp_path, monkeypatch, control):
    values = grid()
    ref = {"missing": values.copy(), "ambiguous": np.tile(values, 2), "wrong": grid(seed=22)}[
        control
    ]
    if control == "missing":
        ref[OFFSET + 40] = np.nan
    monkeypatch.setattr(enf, "audio", lambda path, rate: tone(values))
    result = enf.run(None, {"reference": reference(tmp_path, ref)}, tmp_path)
    assert result["status"] == "inconclusive"
    assert not result["candidates"]


@pytest.mark.parametrize(("nominal", "fps", "readout"), [(50, 30, 0), (50, 25, 20), (60, 30, 15)])
def test_silent_video(tmp_path, nominal, fps, readout):
    values = grid(nominal)
    path = tmp_path / "lamp.avi"
    w, h = 48, 32
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    t = np.arange(LENGTH * fps)[:, None] / fps + np.arange(h) * readout / 1000 / h
    frames = 128 + 35 * np.cos(phase(values, t, 2))
    for rows in frames:
        writer.write(np.tile(rows.astype("uint8")[:, None, None], (1, w, 3)))
    writer.release()
    opts = {"mode": "video", "nominal": nominal, "reference": reference(tmp_path, values)}
    if readout:
        assert enf.run(path, opts, tmp_path)["status"] == "inconclusive"
        opts["readout_ms"] = readout
    verify_start(enf.run(path, opts, tmp_path))


def test_csv_validation(tmp_path):
    file = tmp_path / "ref.csv"
    file.write_text("dtm,f\n2020-03-01 00:00:02 +0000,50.012\n2020-03-01 00:00:01 +0000,49.93\n")
    ref = enf._reference(file, 50)
    assert len(ref) == 1
    assert ref[0][:, 1].tolist() == [49.93, 50.012]
    with pytest.raises(ValueError, match="nominal"):
        enf._reference(file, 60)
    file.write_text("timestamp,frequency\n2020-01-02T00:00:01Z,50\n2020-01-02T00:00:01Z,50\n")
    with pytest.raises(ValueError, match="duplicates"):
        enf._reference(file, 50)
    file.write_text("timestamp,frequency\n2020-01-02T00:00:01,50\n")
    with pytest.raises(ValueError):
        enf._reference(file, 50)


def test_correlation_missing_values():
    ref = np.random.default_rng(111).normal(size=350)
    query = ref[183:316].copy()
    query[::10] = np.nan
    result = enf._scores(ref, query)
    assert result.argmax() == 183
    assert result.max() == pytest.approx(1)


@pytest.mark.parametrize("nominal", [50, 60])
def test_six_harmonic_high_carriers(tmp_path, monkeypatch, nominal):
    from traceclock import harmonics

    values = grid(nominal)
    samples = tone(values, 4) + tone(values, 6)
    monkeypatch.setattr(enf, "audio", lambda path, rate: samples)
    monkeypatch.setattr(harmonics, "_BLOCK", 38)
    options = dict(nominal=nominal, reference=reference(tmp_path, values), harmonic_bank=True)
    result = enf.run(None, options, tmp_path)
    verify_start(result)
    info = result["details"]
    assert info["harmonics"] == list(range(1, 7))
    assert info["harmonic"] == "bank"
    assert result["candidates"][0]["uncertainty_s"] == 5
    assert info["valid_samples"] == info["total_samples"] == LENGTH - 5
    assert info["step_hz"] == 0.002
    assert len((tmp_path / "enf.csv").read_text().splitlines()) == LENGTH - 4


def test_bank_does_not_impute_silence():
    from traceclock.harmonics import track_bank

    samples = tone(grid(), 4)
    samples[35 * 2000 : 55 * 2000] = 0
    centers, y, levels = track_bank(samples, 50)
    inside = (centers >= 38) & (centers <= 52)
    assert len(y) == len(levels) and np.isnan(y[inside]).all()
    assert np.isfinite(y[centers < 30]).all()
    assert all(not len(a) for a in track_bank(samples[:1000], 50))


@pytest.mark.parametrize("wrong", [{"mode": "video"}, {"harmonic": 4}, {"harmonic_bank": "yes"}])
def test_bank_requires_auto_audio(tmp_path, wrong):
    with pytest.raises(ValueError, match="harmonic_bank"):
        enf.run(None, {"harmonic_bank": True, **wrong}, tmp_path)


def test_bank_abstains_on_stationary_and_unrelated(tmp_path, monkeypatch):
    reference_file = reference(tmp_path, grid())
    for samples in [tone(np.full(1500, 50.0), 6), tone(grid(seed=777), 4), np.zeros(2000 * LENGTH)]:
        monkeypatch.setattr(enf, "audio", lambda path, rate: samples)
        result = enf.run(None, dict(reference=reference_file, harmonic_bank=True), tmp_path)
        assert result["status"] == "inconclusive" and not result["candidates"]


def test_grid_veto_two_extreme_samples():
    from traceclock.search import search

    rng = np.random.default_rng(555)
    x = rng.normal(50, 0.003, 115)
    y = x.copy()
    y[:57] = rng.normal(50, 0.003, 57)
    x[:2] = [49.57, 49.56]
    y[:2] = [49.88, 49.89]
    y[20:24] = np.nan
    segment = np.column_stack([np.arange(len(x)) + BASE, x])
    t = np.arange(3, 118)
    peaks, n = search([segment], t, y)
    rec = dict(status="inconclusive", details={}, warnings=[], candidates=[])
    assert peaks[0][0] > 0.95
    assert enf.assess(rec, [segment], t, y, peaks, n) is None
    assert min(rec["details"]["half_correlations"]) > 0.90
    assert rec["details"]["robust_half_correlations"][0] < 0.55
    assert rec["status"] == "inconclusive" and "extreme" in rec["summary"]
    assert not rec["candidates"]


def test_robust_check_needs_paired_observations():
    q = np.full(115, np.nan)
    assert enf.robust_halves(np.zeros((115, 2)), q) == [0, 0]
