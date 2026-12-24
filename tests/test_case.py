import io
import json
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from traceclock import demo, fetch, run_case
from traceclock.cli import main
from traceclock.core import iso, parse_time, write_csv
from traceclock.runner import combine
from traceclock.sync import events, run


def test_run_and_reproduce(tmp_path):
    case = demo.create(tmp_path / "demo")
    reports = [run_case(case, tmp_path / k) for k in ("a", "b")]
    assert reports[0] == reports[1]
    r = reports[0]
    assert [s["status"] for s in r["results"]] == ["match", "match", "inconclusive"]
    assert r["timeline"][0]["state"] == "agreement"
    assert r["timeline"][0]["clocks"][0]["time"] == "2020-03-23T20:03:20.000Z"
    assert json.loads((tmp_path / "a/report.json").read_text()) == r
    assert len(r["inputs_sha256"]["trace.csv"]) == 64
    with pytest.raises(ValueError, match="empty"):
        run_case(case, tmp_path / "a")


def test_conflict(tmp_path):
    case = demo.create(tmp_path / "demo")
    cfg = json.loads(case.read_text())
    cfg["analyses"][1].update(offset_s=10)
    case.write_text(json.dumps(cfg))
    t = run_case(case, tmp_path / "results")["timeline"][0]
    assert t["state"] == "conflict"
    assert t["spread_s"] == 10


def test_anchoring(tmp_path):
    case = demo.create(tmp_path / "demo")
    cfg = json.loads(case.read_text())
    # Run a query on a time-anchored trace that has a relative time axis.
    data = (case.parent / "trace.csv").read_text().splitlines()
    (case.parent / "sub.csv").write_text(
        data[0] + "\n" + "\n".join(f"{i}," + x.split(",")[1] for i, x in enumerate(data[11:80]))
    )
    cfg["analyses"].append(
        dict(
            method="sync", anchor="instrument", input="sub.csv", options={"reference": "trace.csv"}
        )
    )
    case.write_text(json.dumps(cfg))
    report = run_case(case, tmp_path / "results")
    assert report["timeline"][1]["clocks"][0]["time"] == "2020-03-23T20:03:30.000Z"
    assert report["results"][-1]["group"] == "sync"


def test_given_time_is_not_evidence():
    assert (
        combine(
            [
                dict(
                    method="doppler",
                    status="match",
                    candidates=[{"time": iso(0)}],
                    details=dict(start_count=1),
                )
            ],
            5,
        )
        == []
    )


def test_failure_isolation(tmp_path):
    case = demo.create(tmp_path / "demo")
    cfg = json.loads(case.read_text())
    cfg["analyses"][0]["input"] = "<script>alert(1)</script>"
    cfg["title"] = cfg["analyses"][0]["input"]
    case.write_text(json.dumps(cfg))
    assert main(["run", str(case), "-o", str(tmp_path / "results")]) == 1
    page = (tmp_path / "results/index.html").read_text()
    assert cfg["title"] not in page and "Distinct event sequence" in page
    cfg["analyses"][0]["id"] = "SCHEDULE"
    case.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        run_case(case, tmp_path / "two")


def test_time():
    with pytest.raises(ValueError):
        parse_time("1996-01-01 12:00")
    assert parse_time("1996-01-01T12:00:00-08:00") == parse_time("1996-01-01T20:00:00Z")


def test_relative_sampling(tmp_path):
    v = np.random.default_rng(1).normal(size=100)
    write_csv(tmp_path / "a.csv", ["seconds", "value"], enumerate(v, 3))
    write_csv(tmp_path / "b.csv", ["seconds", "value"], enumerate(-v[15:65], 7))
    r = run(tmp_path / "b.csv", {"reference": tmp_path / "a.csv", "start": iso(0)}, tmp_path)
    assert r["candidates"][0]["time"] == iso(11)
    assert r["candidates"][0]["polarity"] == -1
    write_csv(tmp_path / "a.csv", ["seconds", "value"], enumerate(np.tile(v, 2), 3))
    assert (
        run(tmp_path / "b.csv", {"reference": tmp_path / "a.csv"}, tmp_path)["status"]
        == "inconclusive"
    )


def test_silent_and_empty(tmp_path):
    src = tmp_path / "a.csv"
    write_csv(src, ["seconds", "value"], enumerate(np.ones(555)))
    assert run(src, {"reference": src}, tmp_path)["status"] == "inconclusive"
    write_csv(src, ["seconds", "label"], [])
    assert events(src, {"reference": src}, tmp_path)["status"] == "inconclusive"


def test_neso(monkeypatch, tmp_path):
    url = "https://api.neso.energy/example"
    data = {"result": {"resources": [{"name": "March 2020 - example", "url": url}]}}
    csv = b"dtm,f\n2020-03-03 13:00:01,49.99\n"
    buf = io.BytesIO()
    with ZipFile(buf, "w") as file:
        file.writestr("grid.csv", csv)
    monkeypatch.setattr(
        fetch, "_get", lambda u, *_: buf.getvalue() if u == url else json.dumps(data)
    )
    assert fetch.fetch_neso("2020-03", tmp_path / "x.csv") == url
    assert (tmp_path / "x.csv").read_bytes() == csv


def test_scan(tmp_path):
    exif = Image.Exif()
    exif[36867] = "2020:01:01 18:20:15"
    exif[36881] = "+01:00"
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (200, 100)).save(photo, exif=exif)
    assert main(["scan", str(photo), "-o", str(tmp_path / "out")]) == 0
    r = json.loads((tmp_path / "out/report/report.json").read_text())
    assert r["results"][0]["candidates"][0]["time"] == "2020-01-01T17:20:15.000Z"
    assert not r["timeline"]
