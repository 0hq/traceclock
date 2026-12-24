"""Noisy ENF review must be separable from accepted clocks, even in bulk searches."""

import json
import os

import numpy as np
import pytest

from traceclock import calibration, enf, noisy, scan, search
from traceclock.cli import main
from traceclock.core import iso, rows, write_csv
from traceclock.runner import combine


def _archive(n=2000, seed=33, epoch=1_500_000_000):
    jitter = np.random.default_rng(seed).normal(0, 0.05, n)
    return np.column_stack([epoch + np.arange(n), 50 + np.convolve(jitter, np.ones(5) / 5, "same")])


def _query(ref, start=100, sigma=0.02):
    return ref[start : start + 115, 1] + np.random.default_rng(5).normal(0, sigma, 115)


@pytest.fixture(scope="module")
def calibrated(tmp_path_factory):
    root = tmp_path_factory.mktemp("noisy-grid")
    grid, controls, path = (root / name for name in ("grid.npy", "controls.npy", "profile.json"))
    ref = _archive()
    np.save(grid, ref)
    np.save(controls, _archive(115 * 99, 57, 1_500_100_000))
    profile = calibration.build(grid, controls, 50, count=99)
    path.write_text(json.dumps(profile))
    return grid, path, ref, calibration.read(path, grid, 50)


def test_controls_use_three_views_per_excerpt(calibrated):
    grid, _, ref, profile = calibrated
    source = np.load(grid.with_name("controls.npy"))
    # Check both sides of a 16-example calibration batch and the short final batch.
    for i in (0, 15, 16, 98):
        start = int(profile["control_starts"][i] - source[0, 0])
        trace = source[start : start + 115, 1]
        first = noisy._filter(trace)
        scores = [
            calibration.statistic(search.search([ref], range(115), q)[0])
            for q in (trace, first, noisy._filter(first))
        ]
        assert profile["max_scores"][i] == pytest.approx(max(scores[:2]))
        assert profile["review_max_scores"][i] == pytest.approx(max(scores))


def test_review_uses_paired_control_maximum(calibrated):
    _, _, ref, profile = calibrated
    raw, review = np.array(profile["max_scores"]), np.array(profile["review_max_scores"])
    assert len(review) == len(raw) == 99
    assert np.all(review >= raw) and np.any(review > raw)
    t = np.arange(3, 118)
    q = _query(ref)
    peaks, n = search.search([ref], t, q)
    result = dict(status="inconclusive", candidates=[], warnings=[], details={})
    assert enf.assess(result, [ref], t, q, peaks, n, profile) is None
    assert 0.75 < result["details"]["best_score"] < 0.82
    raw_summary = result["summary"]
    # One stronger paired control should veto a review lead even when all raw controls pass.
    stricter = dict(profile, review_max_scores=[1.0, *review[1:]])
    noisy.review([ref], [(result, t, q, peaks)], "cpu", stricter)
    diag = result["details"]["noisy_review"]
    assert "lead_time" not in diag and "negative controls" in diag["decision"]
    assert diag["filtered"]["control_gate"]["tail_fraction"] == 0.02
    assert result["details"]["control_gate"]["tail_fraction"] == 0.01

    noisy.review([ref], [(result, t, q, peaks)], "cpu", profile)
    diag = result["details"]["noisy_review"]
    assert diag["decision"] == "Review only" and diag["lead_time"] == iso(ref[100, 0] - 3)
    assert diag["filtered"]["control_gate"]["control_count"] == 99
    assert diag["filtered"]["best_score"] > 0.82
    assert min(diag["raw_half_correlations"]) > 0.55
    assert result["summary"] == raw_summary
    assert result["status"] == "inconclusive" and result["candidates"] == []
    assert combine([result], 5) == []


@pytest.mark.parametrize("kind", ["missing", "short", "lower", "boolean", "range"])
def test_reject_bad_review_controls(tmp_path, calibrated, kind):
    grid, path, _, _ = calibrated
    data = json.loads(path.read_text())
    review = data["review_max_scores"]
    if kind == "missing":
        del data["review_max_scores"]
    elif kind == "short":
        review.pop()
    else:
        review[0] = {"lower": data["max_scores"][0] - 0.001, "boolean": True, "range": 1.01}[kind]
    invalid = tmp_path / "bad.json"
    invalid.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid calibration"):
        calibration.read(invalid, grid, 50)


def test_filter_preserves_gaps_and_run_boundaries():
    q = np.array([np.nan, 50, 50.2, np.nan, 49, np.nan, np.nan, 51, 51, 51, np.nan])
    before = q.copy()
    filtered = noisy._filter(q)
    np.testing.assert_array_equal(q, before)
    # Edge padding is local to each finite run, including runs shorter than the kernel.
    np.testing.assert_allclose(
        filtered, [np.nan, 50.05, 50.15, np.nan, 49, np.nan, np.nan, 51, 51, 51, np.nan]
    )
    np.testing.assert_array_equal(noisy._filter(np.full(10, np.nan)), np.full(10, np.nan))


def test_review_rejects_missing_or_ambiguous_raw_peaks(calibrated):
    _, _, ref, profile = calibrated
    t, q = np.arange(3, 118), _query(ref)
    stamp = ref[100, 0] - t[0]
    runner = (0.4, stamp + 100)
    cases = []
    for raw in [
        [],
        [(0.79, stamp)],
        [(0.74, stamp), runner],
        [(0.79, stamp), (0.72, stamp + 100)],
    ]:
        record = dict(status="inconclusive", details={}, warnings=[])
        cases.append((record, t, q, raw))
    # A reliable match must never enter the review queue.
    accepted = dict(status="match", details={}, candidates=[{"time": iso(stamp)}])
    cases.append((accepted, t, q, []))
    with pytest.raises(ValueError, match="calibration"):
        noisy.review([ref], cases, "cpu", None)
    noisy.review([ref], cases, "cpu", profile)
    assert accepted["details"] == {}
    for record, *_ in cases[:-1]:
        diag = record["details"]["noisy_review"]
        assert "raw similarity" in diag["decision"] and "lead_time" not in diag
        assert record["status"] == "inconclusive" and not record["warnings"]


def test_review_requires_same_offset_and_both_raw_halves(calibrated):
    _, _, ref, profile = calibrated
    t = np.arange(3, 118)
    # A half-second measurement shift moves the smoothed maximum one second.
    shifted = (ref[100:215, 1] + ref[101:216, 1]) / 2 + np.random.default_rng(1).normal(
        0, 0.0175, 115
    )
    # A noisy first half can pass the filtered checks while failing the raw half check.
    uneven = _query(ref, 30)
    uneven[57:] = ref[87:145, 1]
    cases = []
    for q in (shifted, uneven):
        peaks, n = search.search([ref], t, q)
        record = dict(status="inconclusive", details={}, warnings=[])
        assert enf.assess(record, [ref], t, q, peaks, n, profile) is None
        cases.append((record, t, q, peaks))
    noisy.review([ref], cases, "cpu", profile)
    mismatch, halves = [r["details"]["noisy_review"] for r, *_ in cases]
    assert "peaks disagree" in mismatch["decision"]
    assert min(halves["filtered"]["half_correlations"]) >= 0.55
    assert min(halves["raw_half_correlations"]) < 0.55
    assert "lead_time" not in mismatch and "lead_time" not in halves


def test_review_requires_a_filtered_competitor(tmp_path, calibrated):
    grid, _, ref, _ = calibrated
    # The raw query has two positive peaks. After filtering, only one is left.
    # An inverted copy gives each negative control at least one positive correlation.
    inverse = ref[100:215].copy()
    inverse[:, 0] += 500
    inverse[:, 1] = 100 - inverse[:, 1]
    segments = [ref[100:215], ref[256:371], inverse]
    gapped = tmp_path / "gapped.npy"
    np.save(gapped, np.vstack(segments))
    profile = calibration.build(gapped, grid.with_name("controls.npy"), 50, count=99)
    t, q = np.arange(3, 118), _query(ref)
    raw, n = search.search(segments, t, q)
    assert n == 3 and len(raw) == 2
    record = dict(status="inconclusive", details={}, warnings=[])
    assert enf.assess(record, segments, t, q, raw, n, profile) is None
    noisy.review(segments, [(record, t, q, raw)], "cpu", profile)
    diag = record["details"]["noisy_review"]
    assert diag["filtered"]["runner_up_score"] is None
    assert diag["decision"] == "No separated competitor" and "lead_time" not in diag


def test_review_rejects_flat_filtered_carrier(calibrated):
    _, _, ref, profile = calibrated
    t, q = np.arange(3, 118), _query(ref)
    q = 50 + (q - 50) * 0.0011 / np.std(q)
    assert np.std(q) > 0.001 > np.std(noisy._filter(q))
    peaks, _ = search.search([ref], t, q)
    record = dict(status="inconclusive", details={}, warnings=[])
    noisy.review([ref], [(record, t, q, peaks)], "cpu", profile)
    diag = record["details"]["noisy_review"]
    assert "too constant" in diag["decision"] and "lead_time" not in diag


def _cli(*args):
    return main(list(map(str, args)))


@pytest.mark.parametrize("device", ["cpu", "torch-cpu", "cuda"])
def test_review_only_csv_is_opt_in(tmp_path, calibrated, capsys, device):
    _backend(device)
    grid, profile, ref, _ = calibrated
    gap = _query(ref, start=551)
    gap[40:45] = np.nan
    traces = [_query(ref), _query(ref, sigma=0), gap, _query(ref, sigma=0.024), np.full(115, 50.0)]
    paths = []
    for i, values in enumerate(traces):
        path = tmp_path / f"{i}.csv"
        write_csv(
            path,
            ["seconds", "frequency"],
            [(t, v if np.isfinite(v) else "") for t, v in enumerate(values, i + 3)],
        )
        paths.append(path)
    args = ["match-grid", *paths, "--nominal", 50, "--grid", grid, "--device", device]
    output = tmp_path / "review.csv"
    assert _cli(*args, "--review-noisy", "-o", output) == 2
    assert "requires --calibration" in capsys.readouterr().err
    assert not output.exists()

    args.extend(["--calibration", profile])
    ordinary = tmp_path / "ordinary.csv"
    assert _cli(*args, "-o", ordinary) == 0
    baseline = rows(ordinary)
    assert "review_only_time" not in baseline[0]
    capsys.readouterr()
    assert _cli(*args, "--review-noisy", "-o", output) == 0
    assert "1 of 5 traces matched" in capsys.readouterr().out
    reviewed = rows(output)
    for row, original in zip(reviewed, baseline, strict=True):
        assert {k: row[k] for k in original} == original
    assert [r["time"] for r in reviewed] == ["", iso(ref[100, 0] - 4), "", "", ""]
    assert [r["review_only_time"] for r in reviewed] == [
        iso(ref[100, 0] - 3),
        "",
        iso(ref[551, 0] - 5),
        "",
        "",
    ]
    assert [r["review_tail_fraction"] for r in reviewed] == ["0.01", "", "0.01", "", ""]
    assert "raw similarity" in reviewed[3]["review_decision"]


@pytest.mark.parametrize("value", [True, "false", 1])
def test_review_validation_before_media_access(tmp_path, calibrated, value, capsys):
    grid, profile, *_ = calibrated
    source = tmp_path / "source"
    source.write_bytes(b"undecoded data")
    opts = dict(reference=str(grid), review_noisy=value)
    if value is not True:
        opts["calibration"] = str(profile)
    plan = tmp_path / "case.json"
    step = dict(method="enf", input=source.name, options=opts)
    plan.write_text(json.dumps({"analyses": [step]}))
    assert _cli("validate", plan) == 2
    assert "review_noisy" in capsys.readouterr().err
    with pytest.raises(ValueError, match="review_noisy"):
        enf.run(source, opts, tmp_path / "out")


def test_scan_review_lead_stays_out_of_timeline(tmp_path, calibrated, monkeypatch):
    grid, profile, ref, _ = calibrated
    source = tmp_path / "source"
    source.write_bytes(b"source placeholder")
    # Supply the measured trace at the extraction boundary. Run the actual search and report.
    monkeypatch.setattr(scan, "streams", lambda path: {"audio"})
    monkeypatch.setattr(enf, "audio", lambda path, rate: range(rate * 120))
    monkeypatch.setattr(
        enf, "_track", lambda *a: (np.arange(3, 118), _query(ref), np.full(115, 25.0))
    )
    dest = tmp_path / "out"
    args = [
        "scan",
        source,
        "--grid",
        grid,
        "--nominal",
        50,
        "--strict",
        "--review-noisy",
        "-o",
        dest,
    ]
    assert _cli(*args) == 2
    assert not dest.exists()
    assert _cli(*args, "--calibration", profile) == 3
    report = dest / "report"
    data = json.loads((report / "report.json").read_text())
    (finding,) = data["results"]
    assert finding["status"] == "inconclusive" and finding["candidates"] == []
    assert finding["artifacts"] == ["enf.csv"]
    assert data["timeline"] == []
    lead = finding["details"]["noisy_review"]["lead_time"]
    assert lead == iso(ref[100, 0] - 3)
    html = (report / "index.html").read_text()
    assert "Review only" in html and lead in html
    assert _cli("verify", report) == 0


def _backend(device):
    if device == "torch-cpu":
        pytest.importorskip("torch")
    elif device == "cuda":
        if os.environ.get("TRACECLOCK_TEST_CUDA") != "1":
            pytest.skip("Set TRACECLOCK_TEST_CUDA=1 for mandatory hardware tests")
        search.check_device("cuda")


@pytest.mark.parametrize("device", ["cpu", "torch-cpu", "cuda"])
@pytest.mark.parametrize("pattern", ["shared", "mixed", "unique", "shared_delta"])
def test_masked_batch_matches_isolated_cpu_search(device, pattern):
    _backend(device)
    # First, middle and final tiles, with a second partial batch. Width is not byte-aligned.
    ref = _archive(1376)
    t = np.arange(3, 70)
    seams = np.arange(125, 751, 125)[:, None] + np.array([-1, 0, 1])
    starts = np.r_[0, seams.ravel(), 1249, 1250, len(ref) - len(t)]
    q = ref[starts[:, None] + np.arange(len(t)), 1]
    if pattern == "shared":
        q[:, 2::7] = np.nan
    elif pattern == "mixed":
        q[::3, 10::11] = np.nan
        q[1::3, 2::13] = np.nan
        q[1::3, -1] = np.nan
    elif pattern == "unique":
        q[np.arange(len(q)), 5 + np.arange(len(q))] = np.nan
    else:
        # Each of the first 16 raw masks differs. Differences at lag four all use
        # the same mask, because 4:8 is already missing for every trace.
        q[:, 4:8] = np.nan
        bits = np.arange(len(q))[:, None] & (1 << np.arange(4))
        q[:, :4] = np.where(bits, np.nan, q[:, :4])
        assert len(np.unique(np.isfinite(q[:16]), axis=0)) == 16
        assert len(np.unique(np.isfinite(q[:, 4:] - q[:, :-4]), axis=0)) == 1
    before = q.copy()
    ranks, n = search.search_many([ref], t, q, device, block=125)
    assert n == len(ref) - len(t) + 1
    np.testing.assert_array_equal(q, before)
    for peaks, start, query in zip(ranks, starts, q, strict=True):
        expected, count = search.search([ref], t, query, "cpu")
        assert count == n and len(peaks) == len(expected) == 2
        assert peaks[0][1] == ref[start, 0] - t[0]
        assert [stamp for _, stamp in peaks] == [stamp for _, stamp in expected]
        np.testing.assert_allclose(
            [s for s, _ in peaks], [s for s, _ in expected], atol=1e-8, rtol=0
        )
