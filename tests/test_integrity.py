"""Check report transport, trusted original inputs and independent manifest pins."""

import hashlib
import json
import os
import shutil

import pytest

from traceclock import demo, integrity
from traceclock.cli import main
from traceclock.runner import run_case


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def bundle(tmp_path):
    source = tmp_path / "case.json"
    plan = {
        "analyses": [{"method": "landmark", "input": "query", "options": {"reference": "gallery"}}]
    }
    source.write_text(json.dumps(plan))
    query = tmp_path / "query"
    query.write_text("original")
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    ref = gallery / "ref"
    ref.write_text("reference")
    root = tmp_path / "results"
    folder = root / "landmark-1"
    folder.mkdir(parents=True)
    (root / "index.html").write_text("summary")
    output = folder / "scores.csv"
    output.write_text("score\n0.23\n")
    report = {
        "schema": 1,
        "case": plan,
        "case_sha256": sha(source),
        "inputs_sha256": {"query": sha(query), "gallery": {"ref": sha(ref)}},
        "results": [
            {
                "method": "landmark",
                "input": "query",
                "id": folder.name,
                "status": "inconclusive",
                "artifacts": [output.name],
                "artifact_sha256": {output.name: sha(output)},
            }
        ],
    }
    (root / "report.json").write_text(json.dumps(report))
    return root, source, integrity.seal(root)


def test_seal_and_transport(bundle, tmp_path):
    root, source, digest = bundle
    assert digest == sha(root / "manifest.json")
    assert integrity.verify(root, case=source, expected=digest.upper()) == digest
    with pytest.raises(FileExistsError):
        integrity.seal(root)
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    source.unlink()
    assert integrity.verify(copy, expected=digest) == digest
    with pytest.raises(OSError):
        integrity.verify(copy, case=source)


def test_real_case(tmp_path, capsys):
    source = demo.create(tmp_path / "demo")
    report = tmp_path / "report"
    run_case(source, report)
    digest = sha(report / "manifest.json")
    assert integrity.verify(report, source) == digest
    assert main(["verify", str(report), "--case", str(source), "--expected", digest]) == 0
    assert digest in capsys.readouterr().out
    assert main(["verify", str(report), "--expected", "0" * 64]) == 2


@pytest.mark.parametrize("action", ["edit", "delete", "new", "directory", "replace-folder"])
def test_modified_report(bundle, action):
    root, _, _ = bundle
    if action == "edit":
        (root / "index.html").write_text("altered")
    elif action == "delete":
        (root / "landmark-1/scores.csv").unlink()
    elif action == "new":
        (root / "new.txt").write_text("extra")
    elif action == "directory":
        (root / "empty").mkdir()
    else:
        (root / "landmark-1").rename(root / "moved")
    with pytest.raises(ValueError):
        integrity.verify(root)


@pytest.mark.parametrize("relative", ["case.json", "query", "gallery/ref", "gallery/other"])
def test_changed_originals_require_explicit_case(bundle, relative):
    root, source, digest = bundle
    with (source.parent / relative).open("a") as f:
        f.write(" ")
    assert integrity.verify(root) == digest
    with pytest.raises(ValueError):
        integrity.verify(root, source)


@pytest.mark.parametrize(
    "target", ["manifest.json", "report.json", "landmark-1", "landmark-1/scores.csv"]
)
def test_links(bundle, tmp_path, target):
    root, _, _ = bundle
    item = root / target
    other = item.rename(tmp_path / "outside")
    item.symlink_to(other, target_is_directory=other.is_dir())
    with pytest.raises(ValueError):
        integrity.verify(root)


def test_input_symlink(bundle):
    root, source, _ = bundle
    ref = source.parent / "gallery/ref"
    destination = ref.rename(source.parent / "ref")
    ref.symlink_to(destination)
    assert integrity.verify(root)
    with pytest.raises(ValueError):
        integrity.verify(root, source)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires Unix FIFO")
def test_reject_special_file(bundle):
    root, _, _ = bundle
    os.mkfifo(root / "pipe")
    with pytest.raises(ValueError, match="special"):
        integrity.verify(root)


@pytest.mark.parametrize("data", ["[", "null", '{"x":NaN}', '{"a":0,"a":0}', '{"schema":true}'])
def test_malformed_manifest(bundle, data):
    root, _, _ = bundle
    (root / "manifest.json").write_text(data)
    with pytest.raises(ValueError):
        integrity.verify(root)


def test_external_pin(bundle):
    root, _, digest = bundle
    manifest = root / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    assert integrity.verify(root) != digest
    with pytest.raises(ValueError, match="SHA-256"):
        integrity.verify(root, expected=digest)


def _replace_report(root, report):
    path = root / "report.json"
    path.write_text(json.dumps(report))
    manifest = root / "manifest.json"
    m = json.loads(manifest.read_text())
    m["files"]["report.json"] = sha(path)
    manifest.write_text(json.dumps(m))


@pytest.mark.parametrize(
    "kind", ["artifact", "missing-input", "evil-input", "step", "case", "path"]
)
def test_internal_consistency_even_without_pin(bundle, kind):
    root, source, _ = bundle
    report = json.loads((root / "report.json").read_text())
    step = report["results"][0]
    if kind == "artifact":
        step["artifact_sha256"]["scores.csv"] = "0" * 64
    elif kind == "missing-input":
        del report["inputs_sha256"]["query"]
    elif kind == "evil-input":
        report["inputs_sha256"]["../unexpected"] = "0" * 64
    elif kind == "step":
        step["id"] = "../gallery"
    elif kind == "case":
        report["case"]["title"] = "different case"
    else:
        step.update(artifacts=["../query"], artifact_sha256={"../query": "0" * 64})
    _replace_report(root, report)
    with pytest.raises(ValueError):
        integrity.verify(root, source)


def test_never_resolve_manifest_paths(bundle, monkeypatch):
    root, _, _ = bundle
    file = root / "manifest.json"
    data = json.loads(file.read_text())
    data["files"]["../unexpected"] = "f" * 64
    file.write_text(json.dumps(data))
    original = integrity._hash

    def local_only(path):
        assert path.resolve().is_relative_to(root.resolve())
        return original(path)

    monkeypatch.setattr(integrity, "_hash", local_only)
    with pytest.raises(ValueError):
        integrity.verify(root)


def test_failed_step_may_lack_source_digest(tmp_path):
    source = demo.create(tmp_path / "demo")
    cfg = json.loads(source.read_text())
    cfg["analyses"][0]["input"] = "absent-input"
    source.write_text(json.dumps(cfg))
    report = tmp_path / "failed-report"
    record = run_case(source, report)
    assert record["results"][0]["status"] == "error"
    assert integrity.verify(report, source) == sha(report / "manifest.json")


def test_earlier_artifact_must_exist(bundle):
    root, _, _ = bundle
    report = json.loads((root / "report.json").read_text())
    report["case"]["analyses"][0]["input"] = "@other/imaginary"
    report["results"][0]["input"] = "@other/imaginary"
    del report["inputs_sha256"]["query"]
    _replace_report(root, report)
    with pytest.raises(ValueError, match="earlier artifact"):
        integrity.verify(root)


def test_untrusted_report_cannot_authorize_external_inputs(bundle, monkeypatch):
    root, source, _ = bundle
    report = json.loads((root / "report.json").read_text())
    helper = source.parent / "other"
    report["case"]["analyses"][0]["input"] = str(helper)
    report["results"][0]["input"] = str(helper)
    report["inputs_sha256"][str(helper)] = report["inputs_sha256"].pop("query")
    _replace_report(root, report)
    original = integrity._hash

    def inside_only(path):
        assert path.is_relative_to(root)
        return original(path)

    monkeypatch.setattr(integrity, "_hash", inside_only)
    assert integrity.verify(root)
    with pytest.raises(ValueError, match="Case changed"):
        integrity.verify(root, case=source)
