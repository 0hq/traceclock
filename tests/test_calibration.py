import json
import shutil

import numpy as np
import pytest

from traceclock import calibration, demo, run_case
from traceclock.cli import main
from traceclock.core import rows, write_csv
from traceclock.enf import assess
from traceclock.runner import combine


def grid(tmp_path, name, t):
    data = np.random.default_rng(t).normal(50, 0.02, 12000)
    f = tmp_path / name
    ref = np.column_stack([np.arange(12000) + t, data])
    np.save(f, ref)
    return f, ref


def test_calibration_cli(tmp_path):
    target, ref = grid(tmp_path, "target.npy", 0)
    controls, _ = grid(tmp_path, "controls.npy", 15000)
    profile = tmp_path / "calibration.json"
    args = [
        "calibrate-grid",
        "--nominal",
        "50",
        "--grid",
        str(target),
        "--count",
        "99",
        "-o",
        str(profile),
        "--controls",
    ]
    assert main(args + [str(target)]) == 2
    assert not profile.exists()
    assert main(args + [str(controls)]) == 0
    p = calibration.read(profile, target, 50)
    assert len(p["max_scores"]) == 99 and len(set(p["control_starts"])) == 99
    assert main(args + [str(controls)]) == 2
    with pytest.raises(ValueError, match="does not match"):
        calibration.read(profile, controls, 50)
    q = tmp_path / "q.csv"
    output = tmp_path / "output.csv"
    write_csv(q, ["seconds", "frequency"], enumerate(ref[50:165, 1], 3))
    query = [
        "match-grid",
        "--nominal",
        "50",
        "--grid",
        str(target),
        "--calibration",
        str(profile),
        "-o",
        str(output),
        str(q),
    ]
    assert main(query) == 0
    assert rows(output)[0]["status"] == "match" and rows(output)[0]["control_count"] == "99"
    output.unlink()
    write_csv(q, ["seconds", "frequency"], enumerate(ref[50:168, 1], 3))
    assert main(query) == 2
    assert not output.exists()
    p["max_scores"][0] = 2
    profile.write_text(json.dumps(p))
    with pytest.raises(ValueError):
        calibration.read(profile, target, 50)


def test_controls_can_only_veto(tmp_path):
    _, ref = grid(tmp_path, "q.npy", 123)
    q = ref[:100, 1]
    profile = dict(width=100, windows=11901, max_scores=[0.8] * 100, control_sha256="a" * 64)
    record = dict(details={}, warnings=[], status="inconclusive")
    assert assess(record, [ref], range(100), q, [(0.96, 123), (0.57, 650)], 11901, profile) is None
    assert record["details"]["control_gate"]["tail_fraction"] == 1
    assert "negative controls" in record["summary"]
    profile["max_scores"] = [0.1] * 100
    assert assess(record, [ref], range(100), q, [(0.90, 123), (0.89, 650)], 11901, profile) is None
    assert "Ambiguous" in record["summary"]
    assert calibration.statistic([]) == 0
    assert calibration.statistic([(0.9, 123), (0.6, 700)]) == pytest.approx(0.6)
    with pytest.raises(ValueError, match="Insufficient"):
        calibration.apply_gate(profile, 0.9, 100, 11901, {}, 0.0001)


def test_duplicate_clocks_and_strict(tmp_path):
    case = demo.create(tmp_path / "trial")
    plan = json.loads(case.read_text())
    base = plan["analyses"][0]
    second = dict(base, id="alias", group="alias", options=dict(reference="copy.csv"))
    shutil.copy(case.parent / base["options"]["reference"], case.parent / "copy.csv")
    plan["analyses"][1] = second
    case.write_text(json.dumps(plan))
    assert main(["run", str(case), "-o", str(tmp_path / "report"), "--strict"]) == 3
    report = json.loads((tmp_path / "report/report.json").read_text())
    assert report["timeline"][0]["state"] == "single group"
    assert (
        combine(
            [
                dict(
                    method="enf",
                    status="match",
                    candidates=[{"time": "1970-01-01T00:00:00Z"}],
                    details={"searched_windows": 1},
                )
            ],
            5,
        )
        == []
    )


@pytest.mark.parametrize(
    "invalid",
    ['{"analyses":[],"analyses":[]}', '{"analyses":[],"x":NaN}', '{"analyses":[],"x":1e999}'],
)
def test_invalid_case_json(tmp_path, invalid):
    case = tmp_path / "case.json"
    case.write_text(invalid)
    with pytest.raises(ValueError):
        run_case(case, tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_precision_and_dependent_clock_merging():
    from traceclock.core import iso

    def item(i, t, refs):
        return dict(
            id=str(i),
            method="events",
            subject="shot",
            offset_s=0,
            group=str(i),
            status="match",
            candidates=[{"time": iso(t)}],
            clock_reference_sha256s=refs,
        )

    examples = [item(1, 0, ["a"]), item(2, 0.0005, ["b"]), item(3, 0, ["b", "a"])]
    report = combine(examples, 0.00025)[0]
    assert report["state"] == "conflict" and report["groups"] == 1
    assert report["spread_s"] == 0.0005
    assert combine(examples, 1)[0]["state"] == "single group"


def test_failed_analyzer_rolls_back(tmp_path, monkeypatch):
    from traceclock import sync

    def broken(path, opts, out):
        (out / "unfinished.txt").write_text("incomplete")
        raise ValueError("unreadable reference")

    monkeypatch.setattr(sync, "run", broken)
    case = demo.create(tmp_path / "trial")
    result = run_case(case, tmp_path / "report")
    assert result["results"][0]["status"] == "error"
    assert not list((tmp_path / "report" / "instrument").iterdir())
    assert result["results"][1]["status"] == "match"


def test_no_self_reference_clock(tmp_path):
    case = demo.create(tmp_path / "trial")
    plan = json.loads(case.read_text())
    step = plan["analyses"][0]
    step["options"] = dict(reference="trace.csv", start="2017-09-05T09:00:00Z")
    plan["analyses"] = [step]
    case.write_text(json.dumps(plan))
    result = run_case(case, tmp_path / "report")
    assert result["results"][0]["same_source"]
    assert result["timeline"] == []
    step["offset_s"] = 1e20
    case.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="offset_s"):
        run_case(case, tmp_path / "impossible")
