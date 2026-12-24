import json
import os

import numpy as np
import pytest

from traceclock import search
from traceclock.cli import main
from traceclock.core import iso, rows, write_csv
from traceclock.enf_io import reference
from traceclock.runner import combine


def archive(size=4000, seed=33):
    rng = np.random.default_rng(seed)
    freq = 50 + np.convolve(rng.normal(size=size) * 0.05, np.ones(5) / 5, "same")
    return np.column_stack([np.arange(size) + 1_500_000_000, freq])


def expected(x, query):
    """Independent scorer using sliding windows and explicit centering."""

    def compare(x, q):
        mask = np.isfinite(q)
        windows = np.lib.stride_tricks.sliding_window_view(x, len(q))[:, mask]
        windows = windows - windows.mean(axis=1)[:, None]
        q = q[mask] - np.mean(q[mask])
        return (windows * q).sum(1) / (np.linalg.norm(windows, axis=1) * np.linalg.norm(q))

    smooth = np.convolve(np.pad(x, 2, mode="edge"), [0.05, 0.20, 0.5, 0.20, 0.05], "valid")
    return (compare(x, query) + compare(smooth[4:] - smooth[:-4], query[4:] - query[:-4])) / 2


def backend(device):
    if device == "torch-cpu":
        pytest.importorskip("torch")
    elif device == "cuda":
        if os.environ.get("TRACECLOCK_TEST_CUDA") != "1":
            pytest.skip("Set TRACECLOCK_TEST_CUDA=1 for mandatory hardware tests")
        search.check_device("cuda")


@pytest.mark.parametrize("device", ["cpu", "torch-cpu", "cuda"])
@pytest.mark.parametrize("missing", [False, True])
def test_blocks(device, missing):
    backend(device)
    ref = archive(641)
    q = np.stack([ref[i : i + 67, 1] for i in [0, 123, 125, 126, 252, 574]])
    if missing:
        q[::2, 7::8] = np.nan
    ranks, windows = search.search_many([ref], np.arange(3, 70), q, device, block=125)
    assert windows == 575
    for peaks, query in zip(ranks, q):
        brute = expected(ref[:, 1], query)
        assert len(peaks) == 2
        for score, stamp in peaks:
            i = brute.argmax()
            assert stamp == ref[i, 0] - 3
            assert score == pytest.approx(brute[i], abs=1e-8)
            brute[max(0, i - 6) : i + 7] = -1


@pytest.mark.parametrize("device", ["cpu", "torch-cpu", "cuda"])
def test_batch_controls(device):
    backend(device)
    # Each side of this gap is too short to contain the true match.
    ref = archive()
    q = ref[950:1050, 1].copy()
    ranked, n = search.search_many(
        [ref[:1000], ref[1010:]], range(100), [q, np.zeros_like(q)], device
    )
    assert n == len(ref) - 10 - 198
    assert ranked[0][0][0] < 0.82
    assert not ranked[1]
    dup = ref.copy()
    dup[:, 0] += 10000
    peaks, n = search.search_many([ref, dup], range(100), [q], device)
    assert abs(peaks[0][0][1] - peaks[0][1][1]) == 10000
    assert abs(peaks[0][0][0] - peaks[0][1][0]) < 1e-8


@pytest.mark.parametrize("device", ["cpu", "torch-cpu", "cuda"])
def test_grid_cli(device, tmp_path):
    backend(device)

    def run(*args):
        return main(list(map(str, args)))

    grid = archive()
    a, b = [tmp_path / n for n in ["a.csv", "b.csv"]]
    for f, span in [(a, grid[:2000]), (b, grid[2000:])]:
        write_csv(f, ["timestamp", "frequency"], [(iso(t), f) for t, f in span])
    output = tmp_path / "archive.npy"
    assert run("compile-grid", a, a, "--nominal", 50, "-o", output) == 2
    assert not output.exists()
    assert run("compile-grid", b, a, "--nominal", 50, "-o", output) == 0
    assert np.array_equal(reference(output, 50)[0], grid)
    assert run("compile-grid", a, "--nominal", 50, "-o", output) == 2
    traces = []
    for i, (start, width) in enumerate([(1940, 115), (10, 115), (1700, 76), (200, 25), (200, 100)]):
        f = tmp_path / f"query{i}.csv"
        traces.append(f)
        vals = grid[start : start + width, 1].copy()
        if i == 1:
            vals[::10] = np.nan
        if i == 4:
            vals[:] = 50
        write_csv(f, ["seconds", "frequency"], enumerate(vals, 3))
    dest = tmp_path / "matches.csv"
    assert (
        run(
            "match-grid", *traces, "--grid", output, "--nominal", 50, "-o", dest, "--device", device
        )
        == 0
    )
    rec = rows(dest)
    assert [r["status"] for r in rec] == ["match"] * 3 + ["inconclusive"] * 2
    assert [r["time"] for r in rec] == [iso(grid[i, 0] - 3) for i in (1940, 10, 1700)] + ["", ""]
    assert run("match-grid", *traces, "--grid", output, "--nominal", 50, "-o", dest) == 2


def test_benchmark_fails_closed(tmp_path):
    file = tmp_path / "result.json"
    assert main(["benchmark", "--require-b300", "-o", str(file)]) == 2
    assert not file.exists()
    assert main(["benchmark", "--queries", "2", "--repeats", "1", "-o", str(file)]) == 0
    r = json.loads(file.read_text())
    assert r["planted_peaks_recovered"] == 2 and r["backend"]["device"] == "cpu"


def test_no_fake_gpu(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        search.check_device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    for index in [1, 255, 256]:
        with pytest.raises(ValueError, match="visible CUDA"):
            search.check_device(f"cuda:{index}")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "NVIDIA B200")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 0))
    dest = tmp_path / "out.json"
    assert main(["benchmark", "--device", "cuda", "--require-b300", "-o", str(dest)]) == 2
    assert not dest.exists()


def test_no_spurious_doppler_time():
    assert (
        combine(
            [
                dict(
                    method="doppler",
                    status="match",
                    candidates=[{"time": iso(0)}],
                    details={"start_count": 600, "tested_start_count": 1},
                )
            ],
            5,
        )
        == []
    )


def test_peak_overlay_with_small_accumulated_clock_drift():
    from traceclock.enf import assess

    ref = archive(14000)
    ref[:, 0] += np.arange(len(ref)) * 0.00008
    t = np.arange(3, 118)
    q = ref[-len(t) :, 1]
    peaks, n = search.search([ref], t, q)
    record = {"details": {}, "warnings": []}
    matched = assess(record, [ref], t, q, peaks, n)
    assert record["status"] == "match"
    np.testing.assert_array_equal(matched, ref[-len(t) :])


@pytest.mark.parametrize("device", ["cpu", "torch-cpu", "cuda"])
def test_masked_constant_half_cannot_pass(device):
    from traceclock.enf import assess

    backend(device)
    rng = np.random.default_rng(1)
    q = np.full(60, 50.01)
    q[:15] = np.nan
    x = np.nan_to_num(q, nan=50.10) + rng.normal(size=len(q)) * 0.002
    ref = archive(120)
    ref[:60, 1] = x
    assert search.scores(x, q)[0] == 0
    assert search.search([ref[:60]], np.arange(60), q, device)[0] == []
    full = np.r_[q, ref[60:, 1]]
    record = {"details": {}, "warnings": []}
    result = assess(record, [ref], np.arange(120), full, [(0.95, ref[0, 0])], 1)
    assert result is None
    assert record["details"]["half_correlations"][0] == 0


@pytest.mark.parametrize("device", ["cpu", "torch-cpu", "cuda"])
def test_second_batch_and_partial_final_block(device):
    backend(device)
    ref = archive(4529)
    starts = np.r_[np.arange(17) * 151, 4321, len(ref) - 115]
    queries = ref[starts[:, None] + np.arange(115), 1]
    queries[::3, 13::23] = np.nan
    ranks, count = search.search_many([ref], range(115), queries, device, block=973)
    assert count == len(ref) - 114
    assert [p[0][1] for p in ranks] == list(ref[starts, 0])
