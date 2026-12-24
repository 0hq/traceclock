import hashlib
import io
import os
from pathlib import Path

import numpy as np
import pytest

from traceclock import models, sounds
from traceclock.cli import main
from traceclock.core import rows


class Response(io.BytesIO):
    def geturl(self):
        return "https://example.org/archive"


@pytest.mark.parametrize("content", [b"pin", b"pi", b"pinned", b"xxx"])
def test_only_pinned_downloads(tmp_path, monkeypatch, content):
    record = models.Asset("model/config.json", 3, hashlib.sha256(b"pin").hexdigest())
    monkeypatch.setitem(models.MODELS, "sounds", {"weights": record})
    monkeypatch.setattr(models, "urlopen", lambda *a, **kw: Response(content))
    dest = tmp_path / "check"
    path = str(dest)
    status = main(["models", "fetch", "sounds", "-o", path])
    if content != b"pin":
        assert status == 2 and not dest.exists()
        return
    assert status == 0
    assert main(["models", "list"]) == 0
    assert main(["models", "verify", "sounds", path]) == 0
    assert main(["models", "fetch", "sounds", "-o", path]) == 2
    (dest / "extra").touch()
    assert main(["models", "verify", "sounds", path]) == 2
    (dest / "extra").unlink()
    (dest / "weights").write_bytes(b"PIN")
    with pytest.raises(ValueError, match="checksum"):
        sounds._load(dest, "cpu")


@pytest.mark.parametrize(
    "opt",
    [
        {"batch_size": 0},
        {"labels": []},
        {"labels": ["Bell", "Bell"]},
        {"hop_s": 15},
        {"min_score": np.nan},
    ],
)
def test_sound_options(opt, tmp_path):
    with pytest.raises(ValueError):
        sounds.run(None, opt, tmp_path)


def test_sound_batch_and_offsets(tmp_path, monkeypatch):
    # Mock only the classifier, validating segmentation and conservative interpretation.
    monkeypatch.setattr(
        sounds,
        "_load",
        lambda f, d: (
            {"Aircraft": 0, "Speech": 1},
            lambda parts: np.array([[0.4, 0.01]] * len(parts)),
            {},
        ),
    )
    monkeypatch.setattr(sounds, "audio", lambda *a, **k: np.ones(16000 * 16))
    options = {"model_dir": "unused", "labels": ["Aircraft", "Speech"], "batch_size": 2}
    r = sounds.run(None, options, tmp_path)
    assert r["status"] == "measured"
    assert not any("time" in c for c in r["candidates"])
    windows = rows(tmp_path / "sound-windows.csv")
    assert [float(x["start_s"]) for x in windows] == [0, 5, 6]
    assert [x["label"] for x in windows] == ["Aircraft"] * 3
    monkeypatch.setattr(sounds, "audio", lambda *a, **k: np.zeros(16000 * 20))
    assert sounds.run(None, options, tmp_path)["status"] == "inconclusive"


def test_real_ast_offline(monkeypatch):
    folder = os.environ.get("TRACECLOCK_AST_DIR")
    if not folder:
        pytest.skip("Set TRACECLOCK_AST_DIR to test pinned sound model")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    device = os.environ.get("TRACECLOCK_AST_DEVICE", "cpu")
    ids, infer, backend = sounds._load(Path(folder), device)
    assert set((*sounds._LABELS, *sounds.WIND)) <= ids.keys()
    # Feature pipeline and logits, including model padding and repeated batches.
    x = np.zeros(16000 * 8, dtype=np.float32)
    one = infer([x])
    two = infer([x, x])
    assert backend["device"] == device
    assert len(ids) == 527 and two.shape == (2, 527)
    assert np.isfinite(two).all() and np.all((two >= 0) & (two <= 1))
    np.testing.assert_allclose(two, np.vstack([one, one]), atol=2e-5, rtol=1e-4)


def test_aircraft_preset_is_review_only(tmp_path, monkeypatch):
    ids = {s: i for i, s in enumerate([*sounds.AIRCRAFT, "Wind", "Wind noise (microphone)"])}

    def classify(batch):
        assert all(len(samples) == 80000 for samples in batch)
        return np.array([[0.01, 0.06, 0.02, 0.005, 0.05, 0.33, 0.5]] * len(batch))

    monkeypatch.setattr(sounds, "_load", lambda f, d: (ids, classify, {}))
    monkeypatch.setattr(sounds, "audio", lambda *a, **k: np.ones(16000 * 10))
    config = {"model_dir": "unused", "preset": "aircraft"}
    finding = sounds.run(None, config, tmp_path)
    assert finding["status"] == "inconclusive" and finding["candidates"] == []
    assert finding["details"]["wind_ambiguous_windows"] == 2
    assert finding["details"]["priority_windows"] == 0
    windows = rows(tmp_path / "sound-windows.csv")
    assert len(windows) == 2
    first = windows[0]
    assert first["decision"] == "wind_ambiguous"
    assert first["wind_label"] == "Wind noise (microphone)"
    assert float(first["wind_score"]) == 0.5 and first["label"] == "Aircraft engine"
    assert "time" not in first
    with pytest.raises(ValueError, match="labels"):
        sounds.run(None, {**config, "labels": ["Bell"]}, tmp_path)
    with pytest.raises(ValueError, match="hop_s"):
        sounds.run(None, {**config, "hop_s": 6}, tmp_path)


def test_single_window_inference_preserves_order_and_decisions():
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    sizes = []

    def model(data):
        sizes.append(len(data))
        # Emulate a batch-sensitive backend that crosses a review threshold.
        return SimpleNamespace(logits=data + (0.0004 if len(data) > 1 else 0))

    x = torch.tensor([[-0.0002], [1.0], [-2.0]])
    y = sounds._probabilities(model, x, True)
    assert sizes == [1, 1, 1]
    assert torch.equal(y, x.sigmoid())
    assert (y[:, 0] > 0.5).tolist() == [False, True, False]
    assert sounds._probabilities(model, x, False)[0, 0] > 0.5


def test_aircraft_priority_keeps_broad_screen_in_csv(tmp_path, monkeypatch):
    ids = {s: i for i, s in enumerate((*sounds.AIRCRAFT, *sounds.WIND))}
    scores = np.zeros((6, len(ids)))
    scores[:, ids["Helicopter"]] = [0.009, 0.01, 0.07, 0.8, 0.9, 0.4]
    scores[:, ids["Wind"]] = [0, 0, 0.069, 0.8, 0.91, 0.1]
    scores[-1, ids["Wind noise (microphone)"]] = 0.2
    monkeypatch.setattr(sounds, "audio", lambda *a, **k: np.ones(16000 * 30))

    def load(*args):
        batches = iter((scores[:4], scores[4:]))
        return ids, lambda parts: next(batches), {}

    monkeypatch.setattr(sounds, "_load", load)
    config = {"model_dir": "unused", "preset": "aircraft"}
    report = sounds.run(None, config, tmp_path)
    assert report["status"] == "measured"
    assert [r["start_s"] for r in report["candidates"]] == [25, 10]
    assert all(r["decision"] == "priority" and "time" not in r for r in report["candidates"])
    assert report["candidates"][0]["wind_label"] == "Wind noise (microphone)"
    assert report["details"]["priority_min_score"] == 0.07
    assert report["details"]["screened_hits"] == 5
    assert report["details"]["priority_windows"] == 2
    assert report["details"]["weak_windows"] == 1
    assert report["details"]["wind_ambiguous_windows"] == 2
    assert [r["decision"] for r in rows(tmp_path / "sound-windows.csv")] == [
        "weak",
        "priority",
        "wind_ambiguous",
        "wind_ambiguous",
        "priority",
    ]
    strict = sounds.run(None, {**config, "min_score": 0.3}, tmp_path)
    assert strict["details"]["priority_min_score"] == 0.3
    assert [r["start_s"] for r in strict["candidates"]] == [25]
    assert len(rows(tmp_path / "sound-windows.csv")) == 3


@pytest.mark.parametrize("output", [[[np.nan]], [[1.1]], [[-0.1]], [[0.5, 0.5]], [0.5]])
def test_reject_invalid_scores(tmp_path, monkeypatch, output):
    monkeypatch.setattr(sounds, "audio", lambda *a, **k: np.ones(16000))
    monkeypatch.setattr(
        sounds, "_load", lambda *a: ({"Bell": 0}, lambda parts: np.array(output), {})
    )
    with pytest.raises(ValueError, match="Invalid sound model output"):
        sounds.run(None, {"model_dir": "unused", "labels": ["Bell"]}, tmp_path)
    assert not (tmp_path / "sound-windows.csv").exists()


def test_aircraft_benchmark_source_isolation_and_grouped_counts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from aircraft_review import CATEGORIES, CONTROLS, metrics, select_cutoff, split_cases

    cases = [
        dict(filename=f"{label}-{i}-{n}.wav", fold=i, category=label, src_file=f"{label}-{i}")
        for label in CATEGORIES + CONTROLS
        for i in range(1, 6)
        for n in range(8)
    ]
    groups = split_cases(cases, True)
    assert {k: len(v) for k, v in groups.items()} == {
        "development": 192,
        "reused_holdout": 128,
        "new_negatives": 160,
    }
    assert all(c["fold"] <= 3 and c["category"] not in CONTROLS for c in groups["development"])
    cases[-1]["src_file"] = cases[0]["src_file"]
    with pytest.raises(ValueError, match="recording crosses"):
        split_cases(cases, True)

    examples = [
        dict(
            filename="a",
            source="1",
            category="airplane",
            score=0.1,
            wind_score=0,
            decision="priority",
        ),
        dict(
            filename="b", source="1", category="airplane", score=0.05, wind_score=0, decision="weak"
        ),
        dict(
            filename="c",
            source="2",
            category="wind",
            score=0.08,
            wind_score=0.1,
            decision="wind_ambiguous",
        ),
    ]
    assert select_cutoff(examples, priority=False) == 0.10
    assert select_cutoff(examples, priority=True) == 0.05
    assert metrics(examples, {"priority"}, by_source=True) == dict(
        true_positive=1, true_negative=1, false_positive=0, false_negative=0
    )
