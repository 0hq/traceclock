"""Alignment checks across FFT seams, rate hypotheses and missing records."""

import numpy as np
import pytest
from scipy import signal

from traceclock import cues, sync
from traceclock.core import iso, parse_time, write_csv


@pytest.mark.parametrize("chunk", [32, 83, 256])
def test_every_window_matches_direct_pearson(monkeypatch, chunk):
    monkeypatch.setattr(sync, "_BLOCK", chunk)
    rng = np.random.default_rng(103)
    x = 100000 + rng.normal(size=200)
    y = 20 + rng.normal(size=51)
    expected = [np.corrcoef(y, x[i : i + len(y)])[0, 1] for i in range(len(x) - len(y) + 1)]
    np.testing.assert_allclose(sync._correlate(x, y), expected, atol=1e-11)


def test_peak_order_matches_exhaustive_multirate(monkeypatch):
    monkeypatch.setattr(sync, "_BLOCK", 74)
    rng = np.random.default_rng(9)
    x = rng.normal(size=770)
    y = rng.normal(size=45)
    drift = [0, -30000, 50000]
    top, tested = sync._search(x, y, 20, drift, 42, 7, None, 1.5)
    ranked = []
    for ppm in drift:
        factor = 1 + ppm / 1e6
        q = np.interp(np.arange(1 + round((len(y) - 1) * factor)) / factor, np.arange(len(y)), y)
        for i in range(len(x) - len(q) + 1):
            score = abs(np.corrcoef(x[i : i + len(q)], q)[0, 1])
            ranked.append((score, i / 20 + 42 - 7 * factor, ppm))
    assert tested == len(ranked)
    expected = []
    for score, t, p in sorted(ranked, reverse=True):
        if all(abs(t - other[1]) >= 1.5 - 1e-8 for other in expected):
            expected.append((score, t, p))
    np.testing.assert_allclose(
        [(c["score"], c["offset_s"], c["drift_ppm"]) for c in top], expected[:8], atol=1e-10
    )


@pytest.mark.parametrize("offset", [0, 126, 127, 128, 129, 255, 256, 267])
def test_template_on_seam(offset, monkeypatch):
    monkeypatch.setattr(sync, "_BLOCK", 128)
    rng = np.random.default_rng(24)
    x = rng.normal(size=331)
    y = -x[offset : offset + 64]
    hits = list(cues._hits(x, y, "test", 0.96))
    assert len(hits) == 1 and hits[0][:2] == (offset, "test")
    assert hits[0][2] == pytest.approx(1)
    best, _ = sync._search(x, y, 1000, [0], 0, 0, None, 0.03)
    assert best[0]["offset_s"] == offset / 1000
    assert best[0]["polarity"] == -1


def test_drift_and_partial_window(tmp_path, monkeypatch):
    """A faster reference can fit even if the original query has more samples."""
    rng = np.random.default_rng(5000)
    q = rng.normal(size=1201)
    ref = np.r_[rng.normal(size=8), np.interp(np.arange(1177) / 0.98, np.arange(len(q)), q)]
    opts = {"reference": tmp_path / "ref.csv", "drift_ppm": [-20000, 0, 20000], "rate_hz": 40}
    write_csv(opts["reference"], ["seconds", "value"], zip(np.arange(len(ref)) / 40, ref))
    write_csv(tmp_path / "q.csv", ["seconds", "value"], zip(np.arange(len(q)) / 40, q))
    r = sync.run(tmp_path / "q.csv", opts, tmp_path)
    assert r["status"] == "match" and r["details"]["tested_offsets"] == 9
    assert r["candidates"][0]["drift_ppm"] == -20000
    assert r["candidates"][0]["offset_s"] == pytest.approx(0.2)


def test_repeated_windows_and_missing_data(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "_BLOCK", 100)
    rng = np.random.default_rng(33)
    x = rng.normal(size=301)
    y = x[86:146].copy()
    x[193:253] = -y
    ref = tmp_path / "times.csv"
    query = tmp_path / "y.csv"
    start = parse_time("2021-06-01T00:00:00Z")

    def rewrite(blanks):
        write_csv(
            ref,
            ["timestamp", "value"],
            ((iso(start + i), v if i not in blanks else None) for i, v in enumerate(x)),
        )

    write_csv(query, ["seconds", "value"], enumerate(y))
    opts = {"reference": ref, "drift_ppm": [0, 1000]}
    rewrite([])
    r = sync.run(query, opts, tmp_path)
    assert r["status"] == "inconclusive"
    assert {r["candidates"][i]["offset_s"] for i in range(2)} == {86, 193}
    rewrite([99])
    r = sync.run(query, opts, tmp_path)
    assert r["status"] == "match"
    assert r["candidates"][0]["time"] == iso(start + 193)
    rewrite([99, 242])
    assert sync.run(query, opts, tmp_path)["status"] == "inconclusive"
    y[43] = np.nan
    write_csv(query, ["seconds", "value"], enumerate(y))
    assert "Missing query" in sync.run(query, opts, tmp_path)["summary"]


def test_reject_time_error(tmp_path):
    trace = tmp_path / "x.csv"
    write_csv(trace, ["seconds", "value"], ((i * 1.000005, i) for i in range(500)))
    with pytest.raises(ValueError, match="regularly spaced"):
        sync._trace(trace, 1)


def test_onset_blocks_agree():
    x = np.random.default_rng(1).normal(size=153000)
    _, _, s = signal.stft(x, fs=1000, nperseg=80, noverlap=60, boundary=None, padded=False)
    power = np.array([np.mean(abs(v) ** 2, axis=0) for v in np.array_split(s[1:], 12)])
    expected = np.maximum(
        0, np.diff(np.log(power + np.mean(power, axis=1, keepdims=True) * 1e-4 + 1e-15))
    ).mean(axis=0)
    actual, rate = sync._onsets(x, 1000)
    assert rate == 50
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_large_run_uses_bounded_fft(monkeypatch):
    rng = np.random.default_rng(2)
    x = rng.normal(size=1_000_000)
    q = x[393210:395710]
    sizes = []
    transform = sync.fft.rfft

    def capture(a, n):
        sizes.append(n)
        return transform(a, n=n)

    monkeypatch.setattr(sync.fft, "rfft", capture)
    r, _ = sync._search(x, q, 1000, [0], 0, 0, None, 0.5)
    assert max(sizes) < 140000
    assert r[0]["offset_s"] == 393.21


def test_lone_pulse_cannot_anchor_unrelated_traces(tmp_path):
    rng = np.random.default_rng(18)
    x = rng.normal(size=2000)
    y = rng.normal(size=400)
    x[850] = y[50] = 1e4
    write_csv(tmp_path / "x.csv", ["seconds", "value"], enumerate(x))
    write_csv(tmp_path / "y.csv", ["seconds", "value"], enumerate(y))
    r = sync.run(tmp_path / "y.csv", {"reference": tmp_path / "x.csv"}, tmp_path)
    assert r["status"] == "inconclusive"
    assert r["candidates"][0]["score"] > 0.99
    assert r["details"]["half_correlations"][1] < 0.25
    assert "two-half" in r["summary"]


def test_all_missing_is_inconclusive(tmp_path):
    x = tmp_path / "x.csv"
    y = tmp_path / "y.csv"
    write_csv(x, ["seconds", "value"], enumerate([None] * 70))
    write_csv(y, ["seconds", "value"], enumerate(np.arange(61)))
    assert sync.run(y, {"reference": x}, tmp_path)["status"] == "inconclusive"


def test_cropped_query_starts_before_reference(tmp_path):
    query = np.random.default_rng(4).normal(size=850)
    ref = query[150:450]
    write_csv(tmp_path / "ref.csv", ["seconds", "value"], zip(np.arange(len(ref)) / 10, ref))
    write_csv(tmp_path / "q.csv", ["seconds", "value"], zip(np.arange(len(query)) / 10, query))
    opts = {
        "reference": tmp_path / "ref.csv",
        "start": iso(1000),
        "query_range_s": [20, 40],
        "rate_hz": 10,
    }
    r = sync.run(tmp_path / "q.csv", opts, tmp_path)
    assert r["status"] == "match"
    assert r["candidates"][0]["offset_s"] == -15
    assert r["candidates"][0]["time"] == iso(985)
    assert r["details"]["query_interval_s"] == [20, 40]
    with pytest.raises(ValueError, match="query_range_s"):
        sync.run(tmp_path / "q.csv", {**opts, "query_range_s": [90, 91]}, tmp_path)


def test_crop_with_drift_and_existing_offset(tmp_path):
    q = np.random.default_rng(85).normal(size=900)
    # Query starts at 3 s on disk. 13 to 63 s is stretched by 2%, yielding
    # a 510-sample window beginning 5 s into the reference trace.
    ref = np.r_[
        np.zeros(50), np.interp(np.arange(510) / 1.02, np.arange(500), q[100:600]), np.zeros(50)
    ]
    write_csv(tmp_path / "ref.csv", ["seconds", "value"], zip(2 + np.arange(len(ref)) / 10, ref))
    write_csv(tmp_path / "q.csv", ["seconds", "value"], zip(3 + np.arange(len(q)) / 10, q))
    opts = {
        "reference": tmp_path / "ref.csv",
        "start": iso(1000),
        "query_range_s": [13, 63],
        "rate_hz": 10,
        "drift_ppm": [0, 20000],
    }
    r = sync.run(tmp_path / "q.csv", opts, tmp_path)
    assert r["status"] == "match"
    c = r["candidates"][0]
    assert c["drift_ppm"] == 20000
    assert c["offset_s"] == pytest.approx(2 + 5 - 13 * 1.02)
    assert c["time"] == iso(1000 + 2 + 5 - 13 * 1.02)
