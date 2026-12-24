"""Read-only case checks before decoding media or loading any model."""

import json
import re
from difflib import get_close_matches
from importlib.util import find_spec
from pathlib import Path

from . import models
from .core import grid, parse_time, site
from .integrity import _member, _read
from .runner import _validate, combine

# Allow only user-facing options. The runner supplies vision.operation itself.
_TIME = "start end step_s times "
_OPTIONS = {
    "enf": "mode nominal harmonic readout_ms roi start reference device calibration review_noisy harmonic_bank",
    "archive": "references nominal block_s",
    "doppler": _TIME + "reference sites lat lon alt_m events band_hz sound_speed max_gap_s",
    "sync": "reference start feature rate_hz drift_ppm min_score min_margin min_half_score "
    "separation_s query_range_s",
    "cues": "reference rate_hz min_score min_margin separation_s",
    "events": "reference tolerance_s",
    "environment": _TIME + "observations max_gap_s separation_s top",
    "sky": _TIME + "lat lon alt_m separation_s top",
    "cloud": "reference lat lon heading_deg pitch_deg hfov_deg heights_m",
    "metadata": "offset",
    "landmark": "reference retriever top_k model_dir batch_size device embedding_cache",
    "sensor": "reference",
    "document": "reference images frames corners other_corners size mirror",
    "motion": "point first_frame max_frames fps start stabilize_px calibration_px calibration_m",
    "ocr": "model_dir device min_score long_side",
    "sounds": "model_dir device batch_size labels min_score hop_s preset",
}
_REQUIRED = {
    "archive": "references",
    "cues": "reference",
    "sync": "reference",
    "events": "reference",
    "environment": "observations",
    "sky": "lat lon",
    "cloud": "reference lat lon heading_deg pitch_deg hfov_deg heights_m",
    "landmark": "reference",
    "sensor": "reference",
    "motion": "point",
    "ocr": "model_dir",
    "sounds": "model_dir",
}
_EXPORTS = {
    "enf": "enf.csv enf-match.csv",
    "archive": "blocks.csv grid.csv",
    "doppler": "doppler_observed.csv doppler_fit.csv",
    "sync": "offsets.csv alignment.csv",
    "cues": "cues.csv",
    "environment": "curve.csv",
    "sky": "curve.csv",
    "cloud": "clouds.csv",
    "landmark": "retrieval.json correspondences.png",
    "sensor": "offsets.csv",
    "document": "rectified.png median.png mirrored.png contrast.png",
    "motion": "track.csv path.png",
    "ocr": "boxes.png ocr.json",
    "sounds": "sound-windows.csv",
}
_DIRECTORIES = {"cloud", "cues", "landmark", "sensor"}
_ERRORS = (KeyError, ValueError, TypeError, OverflowError, OSError, RuntimeError)


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _location(base, value, directory, previous):
    _check(isinstance(value, str) and value, "expected a nonempty local path")
    if value.startswith("@"):
        source, _, name = value[1:].partition("/")
        _check(not directory, "a generated artifact cannot supply a directory")
        _check(source in previous and _member(name), f"expected @earlier-id/filename, got {value}")
        method = previous[source][0]
        numbered = method == "ocr" and re.fullmatch(r"crop-\d{3}\.png", name)
        _check(numbered or name in _EXPORTS.get(method, "").split(), f"unknown artifact {value}")
        return value
    path = base / value
    _check(not path.is_symlink(), f"symbolic link is not supported: {value}")
    if directory:
        _check(path.is_dir(), f"expected an existing directory: {value}")
        for p in path.iterdir():
            _check(not p.is_symlink() and (p.is_file() or p.is_dir()), f"invalid member {p.name}")
    else:
        _check(path.is_file(), f"expected an existing file: {value}")
    return path.resolve(strict=True)


def _directory_contents(method, directory):
    if method == "cloud":
        _check((directory / "frames.csv").is_file(), "cloud directory needs frames.csv")
    elif method in ("landmark", "sensor"):
        from .vision import _files

        _files({"reference": directory})
    elif method == "cues":
        from .cues import _EXTS

        labels = [
            p.stem
            for p in directory.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _EXTS
        ]
        _check(labels and len(set(labels)) == len(labels), "expected distinct audio templates")


def _model(method, opts, folder, checked):
    device = opts.get("device", "cpu")
    _check(
        isinstance(device, str) and re.fullmatch(r"cpu|torch-cpu|cuda(?::\d+)?", device),
        "invalid device",
    )
    if method == "landmark":
        retriever = opts.get("retriever", "dinov2" if "model_dir" in opts else "sift")
        if retriever == "sift":
            _check(
                not {"model_dir", "batch_size", "top_k", "embedding_cache"} & opts.keys(),
                "SIFT cannot use DINOv2 settings",
            )
            return
        _check(retriever == "dinov2" and "model_dir" in opts, "dinov2 requires model_dir")
    if method in models.MODELS:
        if folder is not None and (method, folder) not in checked:
            models.verify(method, folder)
            checked.add((method, folder))
        if method == "ocr":
            _check(device == "cpu", "ocr supports device cpu only")
            packages = ("onnxruntime", "yaml")
        else:
            packages = ("torch", "transformers", "safetensors")
        extra = method
    elif method == "enf" and device != "cpu":
        packages, extra = ("torch",), "torch"
    else:
        return
    missing = [p for p in packages if find_spec(p) is None]
    _check(not missing, f"missing {', '.join(missing)}. Install traceclock[{extra}]")


def _model_settings(method, opts):
    if method == "sounds":
        if "preset" in opts:
            _check(
                opts["preset"] == "aircraft" and "labels" not in opts,
                "use preset aircraft or explicit labels, never both",
            )
        if "labels" in opts:
            labels = opts["labels"]
            _check(
                isinstance(labels, list)
                and 1 <= len(labels) <= 32
                and all(isinstance(v, str) and v for v in labels)
                and len(set(labels)) == len(labels),
                "supply 1–32 distinct labels",
            )
        hop = opts.get("hop_s", 5)
        maximum = 5 if opts.get("preset") == "aircraft" else 10
        _check(
            type(hop) is int and 1 <= hop <= maximum,
            f"hop_s must be an integer from 1 to {maximum}",
        )
    if method in ("sounds", "ocr"):
        _check(0 < float(opts.get("min_score", 1)) <= 1, "min_score must be in (0,1]")
    if method == "ocr":
        side = opts.get("long_side", 960)
        _check(
            type(side) is int and 512 <= side <= 2048 and side % 32 == 0,
            "long_side must be in 32-pixel steps from 512 to 2048",
        )
    if method in ("sounds", "landmark"):
        batch = opts.get("batch_size", 4)
        maximum = 16 if method == "sounds" else 32
        _check(type(batch) is int and 1 <= batch <= maximum, f"batch_size must be 1–{maximum}")
    if method == "landmark" and opts.get("top_k") is not None:
        _check(type(opts["top_k"]) is int and opts["top_k"] >= 2, "top_k must be at least 2")


def _settings(method, opts):
    _model_settings(method, opts)
    if method in ("sky", "doppler", "environment"):
        if method == "sky" or (method == "doppler" and "reference" in opts):
            _check("times" in opts or "start" in opts, "supply start or times")
        if "start" in opts or "times" in opts:
            grid(
                opts,
                step=1 if method == "doppler" else 60,
                limit=30000 if method == "sky" else 100000,
            )
        else:
            _check("end" not in opts and "step_s" not in opts, "end and step_s require start")
    elif "start" in opts:
        parse_time(opts["start"])
    if method in ("sky", "cloud"):
        site(opts["lat"], opts["lon"])
    if method == "doppler" and "reference" in opts:
        sites = opts.get("sites", [opts])
        _check(isinstance(sites, list) and sites, "expected a nonempty sites list")
        for target in sites:
            _check(
                isinstance(target, dict) and {"lat", "lon"} <= target.keys(),
                "supply lat and lon per site",
            )
            site(target["lat"], target["lon"])
    if method == "environment":
        obs = opts["observations"]
        _check(isinstance(obs, list) and obs, "expected nonempty observations")
        for item in obs:
            _check(
                isinstance(item, dict)
                and item.get("field")
                and float(item.get("sigma", 0)) > 0
                and item.keys() & {"value", "min", "max"},
                "observations need field, positive sigma and value or bounds",
            )
    if method in ("enf", "archive"):
        _check(float(opts.get("nominal", 50)) in (50, 60), "nominal must be 50 or 60")
    if method == "enf":
        _check(opts.get("mode", "audio") in ("audio", "video"), "mode must be audio or video")
        _check(type(opts.get("review_noisy", False)) is bool, "expected boolean review_noisy")
        if opts.get("review_noisy"):
            _check("calibration" in opts, "review_noisy requires calibration")
        _check(type(opts.get("harmonic_bank", False)) is bool, "expected boolean harmonic_bank")
        if opts.get("harmonic_bank"):
            _check(
                opts.get("mode", "audio") == "audio" and "harmonic" not in opts,
                "harmonic_bank needs audio and cannot use harmonic",
            )
        harmonic = opts.get("harmonic", 2)
        _check(type(harmonic) is int and 1 <= harmonic <= 6, "expected harmonic from 1 to 6")
        if opts.get("device", "cpu") != "cpu" or "calibration" in opts:
            _check("reference" in opts, "accelerated or calibrated search needs reference")
    if method == "motion":
        _check(len(opts["point"]) == 2, "point must be [x, y]")
        _check(
            ("calibration_px" in opts) == ("calibration_m" in opts),
            "supply both calibration_px and calibration_m",
        )
    if method == "document" and "frames" in opts:
        frames = opts["frames"]
        _check(
            not opts.get("images")
            and isinstance(frames, list)
            and 1 <= len(frames) <= 32
            and all(type(f) is int and f >= 0 for f in frames)
            and frames == sorted(set(frames)),
            "supply increasing frame indices or separate images",
        )
    if method == "sync":
        _check(opts.get("feature", "waveform") in ("waveform", "onsets"), "unknown feature")
        if "query_range_s" in opts:
            a, b = map(float, opts["query_range_s"])
            _check(0 <= a < b, "query_range_s must be increasing and nonnegative")


def validate(path: Path) -> list[str]:
    """Return step-specific diagnostics without decoding, running inference or fetching assets."""
    source = Path(path).resolve(strict=True)
    cfg, _ = _read(source)
    try:
        json.dumps(cfg, allow_nan=False)
        plan = list(_validate(cfg))
        combine([], float(cfg.get("tolerance_s", 5)))
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid case structure: {exc}") from exc

    issues, previous, checked = [], {}, set()
    for ident, job in plan:
        method, opts = job["method"], job.get("options", {})
        available = _OPTIONS[method].split()
        for key in sorted(opts.keys() - set(available)):
            match = get_close_matches(key, available, n=1)
            hint = f". Did you mean {match[0]}?" if match else ""
            issues.append(f"{ident}: unknown {method} option {key}{hint}")
        missing = set(_REQUIRED.get(method, "").split()) - opts.keys()
        if missing:
            issues.append(f"{ident}: missing required options {', '.join(sorted(missing))}")

        def locate(key, value, directory=False):
            try:
                return _location(source.parent, value, directory, previous)
            except _ERRORS as exc:
                issues.append(f"{ident}.{key}: {exc}")
                return None

        primary = locate("input", job["input"])
        ref = (
            locate("reference", opts["reference"], method in _DIRECTORIES)
            if "reference" in opts
            else None
        )
        if "calibration" in opts:
            locate("calibration", opts["calibration"])
        cache = (
            locate("embedding_cache", opts["embedding_cache"])
            if "embedding_cache" in opts
            else None
        )
        folder = locate("model_dir", opts["model_dir"], True) if "model_dir" in opts else None
        for field in ("images", "references"):
            if field in opts:
                if not isinstance(opts[field], list):
                    issues.append(f"{ident}.{field}: expected an array of paths")
                    continue
                items = [primary] + [locate(f"{field}[{j}]", v) for j, v in enumerate(opts[field])]
                if field == "references" and (
                    not 2 <= len(items) <= 12 or len(set(items)) != len(items)
                ):
                    issues.append(f"{ident}: supply 2–12 distinct archive inputs")
        if "anchor" in job:
            key = job["anchor"]
            if (
                method != "sync"
                or "start" in opts
                or not isinstance(key, str)
                or key not in previous
            ):
                issues.append(f"{ident}: anchor requires sync, an earlier id and no manual start")
            elif (
                ref is None
                or previous[key][1] != ref
                or previous[key][0] not in {"enf", "doppler", "sync", "events"}
            ):
                issues.append(f"{ident}: anchor must be a clock for the reference input")
        try:
            if method in _DIRECTORIES and ref is not None:
                _directory_contents(method, ref)
            _model(method, opts, folder, checked)
            if method == "landmark" and cache is not None and ref is not None:
                from .landmark_model import verify_cache

                _check(isinstance(cache, Path), "embedding_cache must be a local index file")
                verify_cache(ref, cache)
        except _ERRORS as exc:
            issues.append(f"{ident}: {exc}")
        if not missing:
            try:
                _settings(method, opts)
            except _ERRORS as exc:
                issues.append(f"{ident}: invalid options ({exc})")
        previous[ident] = (method, primary)
    return issues
