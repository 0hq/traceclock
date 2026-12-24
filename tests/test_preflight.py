"""Validate plans using file metadata and tiny local model fixtures only."""

import hashlib
import json

import pytest

from traceclock import demo, models, preflight
from traceclock.cli import main
from traceclock.runner import METHODS


def write(directory, *steps):
    path = directory / "case.json"
    path.write_text(json.dumps({"analyses": steps}))
    return path


def job(method, source="source", **opts):
    return {"input": source, "method": method, "options": opts}


@pytest.fixture
def folder(tmp_path):
    for name in ("source", "grid", "other"):
        (tmp_path / name).write_text("placeholder")
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    for name in ("frames.csv", "ref.jpg", "cue.mp4"):
        (gallery / name).write_text("intentionally undecodable")
    return tmp_path


@pytest.fixture
def pinned(folder, monkeypatch):
    assets = folder / "assets"
    assets.mkdir()
    (assets / "test").write_bytes(b"test")
    asset = models.Asset("unused", 4, hashlib.sha256(b"test").hexdigest())
    for method in ("ocr", "sounds", "landmark"):
        monkeypatch.setitem(models.MODELS, method, {"test": asset})
    monkeypatch.setattr(preflight, "find_spec", lambda name: True)
    return assets


def test_all_methods_are_covered_without_decoding(folder, pinned, monkeypatch):
    monkeypatch.setattr(models, "install", lambda *a: pytest.fail("attempted download"))
    steps = [
        job("enf", reference="grid", calibration="other", mode="video", harmonic=2, readout_ms=8),
        job("archive", references=["@enf-1/enf.csv"], nominal=50),
        job("doppler", reference="grid", sites=[{"lat": 20, "lon": 45}], times=[0]),
        job("sync", reference="other", feature="onsets", query_range_s=[1, 5]),
        job("cues", reference="gallery"),
        job("events", "@cues-5/cues.csv", reference="other"),
        job("environment", observations=[{"field": "wind", "sigma": 1, "max": 9}]),
        job("sky", lat=50, lon=7, start="2020-01-01T00:00:00Z", step_s=1, top=2),
        job(
            "cloud",
            reference="gallery",
            lat=30,
            lon=20,
            pitch_deg=15,
            heading_deg=90,
            hfov_deg=110,
            heights_m=[3000],
        ),
        job("metadata", offset="+01:00"),
        job("landmark", reference="gallery", model_dir="assets", top_k=3),
        job("sensor", reference="gallery"),
        job("document", images=["other"], mirror=True),
        job(
            "motion",
            point=[1, 2],
            calibration_px=[[0, 0], [0, 1], [1, 1], [1, 0]],
            calibration_m=[[0, 0], [0, 1], [1, 1], [1, 0]],
        ),
        job("ocr", "@document-13/rectified.png", model_dir="assets", device="cpu"),
        job("sounds", model_dir="assets", preset="aircraft", min_score=0.15),
    ]
    assert set(METHODS) == {s["method"] for s in steps}
    case = write(folder, *steps)
    before = set(folder.rglob("*"))
    assert preflight.validate(case) == []
    assert set(folder.rglob("*")) == before


def test_cli_demo_and_aggregate(tmp_path, capsys):
    case = demo.create(tmp_path / "demo")
    assert main(["validate", str(case)]) == 0
    case = write(tmp_path, job("sync", "absent", refrence="x"), job("motion", "absent-2"))
    assert main(["validate", str(case)]) == 2
    captured = capsys.readouterr()
    text = captured.out + captured.err
    for part in ["Did you mean reference?", "absent-2", "sync-1", "motion-2", "point"]:
        assert part in text


@pytest.mark.parametrize(
    "step,expected",
    [
        (job("sync", reference="gallery"), "existing file"),
        (job("cues", reference="source"), "existing directory"),
        (job("sky", lat=45, lon=0), "start or times"),
        (job("enf", harmonic=0), "harmonic"),
        (job("enf", nominal=55), "nominal"),
        (job("enf", calibration="grid"), "needs reference"),
        (job("archive", references=["source"]), "distinct"),
        (job("sync", reference="other", query_range_s=[20, 5]), "query_range_s"),
        (job("document", frames=[4, 4]), "increasing frame"),
        (job("document", images="other"), "array"),
        (job("doppler", reference="other", start=0), "lat and lon"),
        (job("doppler", reference="other", lat=0, lon=1, start="2020-02-02"), "offset"),
        (job("motion", point=[1, 2], calibration_px=[]), "calibration_m"),
        (job("landmark", reference="gallery", retriever="dinov2"), "model_dir"),
        (job("sounds", model_dir="gallery", preset="invalid"), "preset aircraft"),
        (
            job("sounds", model_dir="gallery", preset="aircraft", labels=["Speech"]),
            "preset aircraft",
        ),
        (job("sounds", model_dir="gallery", preset="aircraft", hop_s=6), "hop_s"),
        (job("ocr", model_dir="gallery", long_side=513), "long_side"),
    ],
)
def test_reject_invalid_options(folder, step, expected):
    assert expected in "\n".join(preflight.validate(write(folder, step)))


@pytest.mark.parametrize(
    "value", ["@missing/grid.csv", "@enf-1/../grid.csv", "@enf-1/unknown.csv", "@enf-1", "@enf-1/"]
)
def test_invalid_dependencies(folder, value):
    assert preflight.validate(write(folder, job("enf"), job("metadata", value)))


def test_anchor_identity_and_order(folder):
    src = job("enf", reference="grid")
    step = dict(job("sync", "other", reference="./source"), anchor="enf-1")
    assert preflight.validate(write(folder, src, step)) == []
    assert preflight.validate(write(folder, step, src))
    step["options"]["reference"] = "grid"
    assert preflight.validate(write(folder, src, step))
    step["options"].update(reference="source", start=0)
    assert preflight.validate(write(folder, src, step))


def test_pinned_models_dependencies_and_count(folder, pinned, monkeypatch):
    case = write(folder, job("ocr", model_dir="assets"), job("ocr", model_dir="./assets"))
    original = models.verify
    calls = []

    def verify(name, path):
        calls.append(name)
        original(name, path)

    monkeypatch.setattr(models, "verify", verify)
    assert preflight.validate(case) == []
    assert calls == ["ocr"]
    monkeypatch.setattr(preflight, "find_spec", lambda name: None)
    assert "onnxruntime" in preflight.validate(case)[0]
    (pinned / "test").write_bytes(b"edit")
    assert "checksum mismatch" in preflight.validate(case)[0]


def test_missing_gallery_and_symlink(folder):
    (folder / "gallery/ref.jpg").unlink()
    assert preflight.validate(write(folder, job("landmark", reference="gallery")))
    (folder / "alias").symlink_to(folder / "source")
    assert preflight.validate(write(folder, job("document", "alias")))


@pytest.mark.parametrize(
    "raw", ['{"analyses":[]}', '{"a":1,"a":2}', '{"analyses":[{"method":[]}]}']
)
def test_malformed_case(folder, raw):
    path = folder / "bad.json"
    path.write_text(raw)
    with pytest.raises(ValueError):
        preflight.validate(path)
