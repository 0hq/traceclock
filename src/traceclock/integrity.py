"""Seal complete report trees and independently recheck the recorded evidence."""

import hashlib
import json
import re
import stat
from pathlib import Path

_MANIFEST = "manifest.json"
_SHA = re.compile(r"[0-9a-f]{64}")


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _invalid(value):
    raise ValueError(f"Invalid JSON constant {value}")


def _read(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Expected a regular file: {path.name}")
    raw = path.read_bytes()
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_fields, parse_constant=_invalid)
    except RecursionError as exc:
        raise ValueError("Excessively nested JSON") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return obj, hashlib.sha256(raw).hexdigest()


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _directory(root):
    _check(stat.S_ISDIR(root.lstat().st_mode), "Expected an ordinary report directory")


def _member(name):
    return (
        isinstance(name, str)
        and name not in ("", ".", "..")
        and not re.search(r"[/\\:\x00-\x1f]", name)
    )


def _snapshot(root):
    # Walk names obtained from the filesystem. Never open a path copied from
    # the manifest or a step's artifact list.
    _directory(root)
    files, directories, pending = {}, [], [root]
    while pending:
        for path in pending.pop().iterdir():
            name = path.relative_to(root).as_posix()
            _check(_member(path.name), f"Invalid report filename: {name!r}")
            st = path.lstat()
            if stat.S_ISDIR(st.st_mode):
                pending.append(path)
                directories.append(name)
            elif stat.S_ISREG(st.st_mode) and st.st_nlink == 1:
                if name != _MANIFEST:
                    files[name] = _hash(path)
            else:
                raise ValueError(f"Unexpected link or special file in report: {name}")
    _check({"report.json", "index.html"} <= files.keys(), "Incomplete report")
    return {"schema": 1, "files": files, "directories": sorted(directories)}


def _declared(job):
    opts = job.get("options", {})
    _check(isinstance(opts, dict), "Invalid case options")
    paths = [
        job.get("input"),
        *(opts.get(k) for k in ("reference", "model_dir", "calibration", "embedding_cache")),
    ]
    for key in ("images", "references"):
        if isinstance(opts.get(key), list):
            paths.extend(opts[key])
    return {v for v in paths if isinstance(v, str) and v}


def _report(root, tree):
    report, digest = _read(root / "report.json")
    files = tree["files"]
    _check(digest == files["report.json"], "Report changed during verification")
    _check(isinstance(report.get("case"), dict), "Missing case definition")
    case_digest = report.get("case_sha256")
    _check(isinstance(case_digest, str) and _SHA.fullmatch(case_digest), "Invalid case digest")
    plan, results = report["case"].get("analyses"), report.get("results")
    inputs = report.get("inputs_sha256")
    _check(isinstance(inputs, dict), "Missing input digests")
    _check(isinstance(plan, list) and plan and isinstance(results, list), "Missing analyses")
    _check(len(results) == len(plan), "Case and result counts differ")
    allowed, required, seen, generated = set(), set(), set(), set()
    for i, (job, step) in enumerate(zip(plan, results), 1):
        _check(isinstance(job, dict) and isinstance(step, dict), "Malformed analysis")
        ident = step.get("id")
        _check(
            _member(ident)
            and ident in tree["directories"]
            and ident not in seen
            and ident == job.get("id", f"{job.get('method')}-{i}")
            and isinstance(job.get("input"), str)
            and job["input"] == step.get("input")
            and isinstance(job.get("method"), str)
            and job["method"] == step.get("method"),
            "Result disagrees with case",
        )
        seen.add(ident)
        refs = _declared(job)
        internal = {ref for ref in refs if ref.startswith("@")}
        allowed.update(refs - internal)
        if step.get("status") != "error":
            _check(internal <= generated, "Invalid reference to an earlier artifact")
            required.update(refs - internal)
        names = step.get("artifacts")
        hashes = step.get("artifact_sha256", {})
        _check(
            isinstance(names, list)
            and all(_member(n) for n in names)
            and isinstance(hashes, dict)
            and len(names) == len(hashes)
            and set(names) == hashes.keys(),
            f"Invalid artifact list for {ident}",
        )
        for name in names:
            location = f"{ident}/{name}"
            generated.add("@" + location)
            _check(
                location in files and files[location] == hashes[name],
                f"Artifact mismatch: {location}",
            )
    _check(
        set(files) == {"report.json", "index.html"} | {name[1:] for name in generated},
        "Undeclared report artifact",
    )
    _check(set(tree["directories"]) == seen, "Undeclared report directory")
    _check(required <= inputs.keys() <= allowed, "Input list disagrees with case")
    for record in inputs.values():
        if isinstance(record, dict):
            _check(all(_member(k) for k in record), "Invalid directory member")
            values = record.values()
        else:
            values = [record]
        _check(
            all(isinstance(v, str) and _SHA.fullmatch(v) for v in values), "Invalid input digest"
        )
    return report


def _sources(case, report):
    # Only caller-supplied case paths can grant access beyond the report.
    cfg, digest = _read(case)
    _check(digest == report["case_sha256"] and cfg == report["case"], "Case changed")
    base = case.resolve(strict=True).parent
    for name, expected in report["inputs_sha256"].items():
        path = base / name
        mode = path.lstat().st_mode
        if isinstance(expected, dict):
            _check(stat.S_ISDIR(mode), f"Expected source directory: {name}")
            actual = {}
            for child in path.iterdir():
                kind = child.lstat().st_mode
                if stat.S_ISDIR(kind):
                    continue  # The runner records direct files only.
                _check(stat.S_ISREG(kind), f"Expected regular file in {name}")
                actual[child.name] = _hash(child)
        else:
            _check(stat.S_ISREG(mode), f"Expected regular source: {name}")
            actual = _hash(path)
        _check(actual == expected, f"Source changed: {name}")


def seal(root):
    """Record a completed report tree once. Return the manifest SHA-256."""
    root = Path(root)
    tree = _snapshot(root)
    _report(root, tree)
    raw = (json.dumps(tree, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with (root / _MANIFEST).open("xb") as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def verify(root, case=None, expected=None):
    """Recheck files, artifact claims and optionally a pinned digest and trusted inputs."""
    root = Path(root)
    _directory(root)
    manifest, digest = _read(root / _MANIFEST)
    if expected is not None:
        _check(
            isinstance(expected, str) and expected.lower() == digest, "Manifest SHA-256 mismatch"
        )
    _check(
        type(manifest.get("schema")) is int and manifest == _snapshot(root),
        "Report tree or manifest changed",
    )
    report = _report(root, manifest)
    if case is not None:
        _sources(Path(case), report)
    return digest
