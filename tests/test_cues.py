import numpy as np
import pytest

from traceclock import cues
from traceclock.core import iso, rows, write_csv
from traceclock.sync import events


def _mock(tmp_path, monkeypatch, data):
    folder = tmp_path / "templates"
    folder.mkdir()
    for label in data:
        if label != "clip":
            (folder / f"{label}.wav").touch()
    monkeypatch.setattr(cues, "audio", lambda p, rate: data[p.stem])
    return {"reference": folder, "rate_hz": 1000}


def test_edges_repeats_and_schedule(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(2, 250))
    x = rng.normal(scale=0.01, size=7250)
    x[:250] += a
    x[3000:3250] -= b
    x[-250:] += 0.5 * a
    opts = _mock(tmp_path, monkeypatch, {"clip": x, "bell": a, "chime": b})
    result = cues.run(tmp_path / "clip.mp4", opts, tmp_path)
    assert result["status"] == "measured"
    detected = rows(tmp_path / "cues.csv")
    assert [r["label"] for r in detected] == ["bell", "chime", "bell"]
    assert [float(r["seconds"]) for r in detected] == [0.0, 3.0, 7.0]
    schedule = tmp_path / "schedule.csv"
    write_csv(
        schedule,
        ["timestamp", "label"],
        [(iso(500 + s), label) for s, label in [(0, "bell"), (3, "chime"), (7, "bell")]],
    )
    matched = events(tmp_path / "cues.csv", {"reference": schedule, "tolerance_s": 0.1}, tmp_path)
    assert matched["status"] == "match"
    assert matched["candidates"][0]["time"] == iso(500)


def test_withhold_ambiguous(tmp_path, monkeypatch):
    y = np.random.default_rng(4).normal(size=200)
    opts = _mock(tmp_path, monkeypatch, {"clip": y, "bell": y, "other": -y})
    result = cues.run(tmp_path / "clip.mp4", opts, tmp_path)
    assert result["status"] == "inconclusive"
    assert result["details"]["ambiguous"] == 1
    assert rows(tmp_path / "cues.csv") == []


def test_silence(tmp_path, monkeypatch):
    opts = _mock(
        tmp_path,
        monkeypatch,
        {"clip": np.zeros(900), "bell": np.arange(300), "short": np.arange(10)},
    )
    assert cues.run(tmp_path / "clip.mp4", opts, tmp_path)["status"] == "inconclusive"


def test_empty_templates(tmp_path):
    with pytest.raises(ValueError, match="templates"):
        cues.run(tmp_path / "clip.mp4", {"reference": tmp_path}, tmp_path)


def test_suppression():
    hits = [(0, "A", 0.91), (9, "B", 0.72), (50, "A", 0.76), (51, "B", 0.73), (99, "C", 0.90)]
    assert cues._resolve(hits, 10, 0.75, 0.07) == ([(0, "A", 0.91), (99, "C", 0.90)], 1)
