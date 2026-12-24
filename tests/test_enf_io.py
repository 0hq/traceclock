"""Reference parsing and narrowband transform regressions."""

import numpy as np
import pytest

from traceclock import enf_io
from traceclock.core import parse_time
from traceclock.track import _narrowband, track


def test_compiled_reference_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(enf_io, "_BLOCK", 3)
    file = tmp_path / "ref.csv"
    file.write_text(
        "dtm,f\n"
        + "".join(f"2020-01-01 00:00:{i:02},{50 + i / 1000}\n" for i in (0, 1, 2, 4, 5, 6, 8)),
        encoding="utf-8-sig",
    )
    data = enf_io.reference(file, 50)
    assert [len(x) for x in data] == [3, 3, 1]
    rows = np.concatenate(data)
    assert np.array_equal(
        rows[:, 0], parse_time("2020-01-01T00:00:00Z") + np.array([0, 1, 2, 4, 5, 6, 8])
    )
    compiled = tmp_path / "grid.npy"
    np.save(compiled, rows, allow_pickle=False)
    other = enf_io.reference(compiled, 50)
    assert len(other) == len(data)
    for a, b in zip(data, other):
        np.testing.assert_array_equal(a, b)
        assert not b.flags.writeable
    with pytest.raises(ValueError, match="nominal"):
        enf_io.reference(compiled, 60)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([1.0, 2.0]),
        np.array([[1.0, 60.0]], dtype=np.float32),
        np.array([[0, 60]], dtype=np.int64),
        np.zeros((1, 3)),
        np.empty((0, 2)),
        np.array([[2.0, 60.0], [1.0, 60.0]]),
        np.array([[1.0, 60.0], [1.0, 60.0]]),
        np.array([[1.0, 60.0], [1.3, 60.0]]),
        np.array([[1.0, np.nan]]),
        np.array([[np.inf, 60.0]]),
        np.array([[1e20, 60.0]]),
        np.array([[1.0, 60.0]], dtype=object),
    ],
)
def test_bad_compiled_grid(tmp_path, bad):
    file = tmp_path / "grid.npy"
    np.save(file, bad)
    with pytest.raises(ValueError):
        enf_io.reference(file, 60)


def test_csv_offset_and_subseconds(tmp_path):
    # Conservative fallback handles quoted, offset and fractional dates
    # without truncating either their offsets or subsecond components.
    file = tmp_path / "grid.csv"
    file.write_text(
        "dtm,f\n2020-01-01 05:30:02.250+05:30,50.001\n"
        '"2020-01-01 00:00:01.250",50.02\n'
        "2020-01-01 00:00:03.250,\n"
        "2020-01-01 00:00:04.250,50.03\n"
    )
    a, b = enf_io.reference(file, 50)
    base = parse_time("2020-01-01T00:00:00Z")
    np.testing.assert_array_equal(a[:, 0], base + np.array([1.25, 2.25]))
    assert b[0, 0] == base + 4.25


def test_bad_calendar_date(tmp_path):
    file = tmp_path / "grid.csv"
    file.write_text("dtm,f\n2020-02-31 00:00:00,50.12\n")
    with pytest.raises(ValueError):
        enf_io.reference(file, 50)


@pytest.mark.parametrize("carrier", [50, 60, 120, 150, 300, 360])
def test_narrowband_against_full_fft(carrier):
    # Span multiple 16-window batches and check every search and noise bin.
    source = np.random.default_rng(73).normal(size=(17, 12000))
    bins = np.arange(-84, 85)
    observed = np.concatenate(list(_narrowband(source, carrier, 2000, bins, 48000)))
    mixer = np.hanning(12000) * np.exp(-2j * np.pi * carrier * np.arange(12000) / 2000)
    expected = np.array(
        [abs(np.fft.fft((row - row.mean()) * mixer, 48000)[bins]) for row in source]
    )
    np.testing.assert_allclose(observed, expected, rtol=1e-11, atol=5e-9)


def test_weak_carrier_mask_and_trailing_fraction():
    stream = np.zeros(2000 * 23 + 500, dtype=np.float32)
    centers, freq, snr = track(stream, 2000, 50, 1)
    assert np.array_equal(centers, np.arange(3, 21))
    assert np.isnan(freq).all()
    assert np.isfinite(snr).all()
