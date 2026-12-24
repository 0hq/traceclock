"""Run case steps in order and preserve evidence, options, failures and provenance."""

import hashlib
import importlib
import json
import math
import platform
import re
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import __version__
from .core import iso, parse_time
from .report import render

METHODS = {
    "enf": ("enf", "run"),
    "archive": ("archive", "run"),
    "doppler": ("doppler", "run"),
    "cues": ("cues", "run"),
    "sync": ("sync", "run"),
    "events": ("sync", "events"),
    "sky": ("context", "sky"),
    "environment": ("context", "environment"),
    "cloud": ("cloud", "run"),
    "metadata": ("metadata", "run"),
    **{name: ("vision", "run") for name in ("document", "motion", "landmark", "sensor")},
}
DEPS = [
    "numpy",
    "scipy",
    "astropy",
    "astropy-iers-data",
    "opencv-python-headless",
    "pillow",
    "imageio-ffmpeg",
]


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(x) for x in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _has_clock(step):
    return (
        step["status"] == "match"
        and bool(step["candidates"])
        and "time" in step["candidates"][0]
        and not (
            step["method"] == "doppler"
            and step["details"].get("tested_start_count", step["details"]["start_count"]) <= 1
        )
    )


def combine(steps, tolerance):
    """Cross-check first accepted times. Never average incompatible clocks."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Use a nonnegative tolerance_s")
    subjects = {}
    for step in steps:
        if not _has_clock(step):
            continue
        c = step["candidates"][0]
        t = parse_time(c["time"]) - step["offset_s"]
        subjects.setdefault(step["subject"], []).append(
            dict(
                id=step["id"],
                group=step["group"],
                time=iso(t),
                uncertainty_s=c.get("uncertainty_s"),
            )
        )
    results = []
    for subject, clocks in subjects.items():
        t = [parse_time(o["time"]) for o in clocks]
        spread = max(t) - min(t)
        groups = {c["group"] for c in clocks}
        state = (
            "conflict" if spread > tolerance else "agreement" if len(groups) > 1 else "single group"
        )
        results.append(
            dict(
                subject=subject,
                state=state,
                clocks=clocks,
                spread_s=round(spread, 4),
                groups=len(groups),
            )
        )
    return results


def _validate(case):
    if (
        not isinstance(case, dict)
        or not isinstance(case.get("analyses"), list)
        or not case["analyses"]
    ):
        raise ValueError("Case requires a nonempty analyses list")
    ids = set()
    for i, step in enumerate(case["analyses"], 1):
        if not isinstance(step, dict) or step.get("method") not in METHODS:
            raise ValueError(f"Step {i} needs a supported method: {', '.join(METHODS)}")
        name = step.get("id", f"{step['method']}-{i}")
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name)
            or name.casefold() in ids
        ):
            raise ValueError(f"Duplicate or invalid id: {name}")
        if not isinstance(step.get("input"), str) or not isinstance(step.get("options", {}), dict):
            raise ValueError(f"{name} needs an input path and an optional options object")
        if not math.isfinite(float(step.get("offset_s", 0))):
            raise ValueError(f"{name} needs finite offset_s")
        if not isinstance(step.get("subject", ""), str) or not isinstance(
            step.get("group", ""), str
        ):
            raise ValueError("subject and group must be strings")
        ids.add(name.casefold())
        yield name, step


def run_case(case, output):
    """Execute a trusted local JSON case into an empty directory, isolating step errors."""
    src = Path(case).resolve(strict=True)
    cfg = json.loads(src.read_text(encoding="utf-8"))
    plan = list(_validate(cfg))
    tolerance = float(cfg.get("tolerance_s", 5))
    combine([], tolerance)
    root = Path(output).resolve()
    root.mkdir(exist_ok=True, parents=True)
    if any(root.iterdir()):
        raise ValueError(f"Output must be empty: {root}")
    steps = []
    manifest = {}
    completed = {}

    def resolve(name):
        if not isinstance(name, str) or not name:
            raise ValueError("Expected a local path")
        if name.startswith("@"):
            job, _, artifact = name[1:].partition("/")
            if job not in completed or artifact not in completed[job]["artifacts"]:
                raise ValueError(f"Unavailable earlier artifact: {name}")
            return root / job / artifact
        file = (src.parent / name).resolve(strict=True)
        if root == file or root.is_relative_to(file):
            raise ValueError("Choose an output directory outside all reference directories")
        if name not in manifest:
            if file.is_dir():
                manifest[name] = {p.name: digest(p) for p in sorted(file.iterdir()) if p.is_file()}
            else:
                manifest[name] = digest(file)
        return file

    for ident, job in plan:
        method = job["method"]
        folder = root / ident
        folder.mkdir()
        info = dict(
            id=ident,
            method=method,
            input=job["input"],
            subject=job.get("subject", job["input"]),
            group=job.get("group", method),
            offset_s=float(job.get("offset_s", 0)),
        )
        try:
            path = resolve(job["input"])
            opts = dict(job.get("options", {}))
            if "reference" in opts:
                opts["reference"] = resolve(opts["reference"])
            for field in ("images", "references"):
                if field in opts:
                    opts[field] = [resolve(x) for x in opts[field]]
            if "anchor" in job:
                key = job["anchor"]
                if method != "sync" or "start" in opts or key not in completed:
                    raise ValueError("anchor requires sync, a preceding id and no manual start")
                source = completed[key]
                if not _has_clock(source) or resolve(source["input"]) != opts["reference"]:
                    raise ValueError("Anchor needs an accepted time for this reference recording")
                opts["start"] = source["candidates"][0]["time"]
                info["group"] = source["group"]
            mod, func = METHODS[method]
            if mod == "vision":
                opts["operation"] = method
            finding = clean(
                getattr(importlib.import_module("." + mod, __package__), func)(path, opts, folder)
            )
            finding["artifact_sha256"] = {}
            for item in finding["artifacts"]:
                if Path(item).name != item:
                    raise ValueError("Unexpected artifact path")
                finding["artifact_sha256"][item] = digest(folder / item)
            if "anchor" in job:
                finding["warnings"].append(
                    f"Inherits the clock and potential errors of {job['anchor']}."
                )
            info.update(finding)
        except Exception as exc:
            info.update(
                status="error",
                summary=f"{type(exc).__name__}: {exc}",
                candidates=[],
                artifacts=[],
                warnings=[],
                details={},
            )
        completed[ident] = info
        steps.append(info)
    report = dict(
        schema=1,
        version=__version__,
        python=platform.python_version(),
        dependencies={p: version(p) for p in DEPS},
        case=cfg,
        case_sha256=digest(src),
        title=str(cfg.get("title", src.stem)),
        inputs_sha256=manifest,
        tolerance_s=tolerance,
        timeline=combine(steps, tolerance),
        results=steps,
    )
    (root / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (root / "index.html").write_text(render(report, root), encoding="utf-8")
    return report
