"""Electrical network frequency (ENF) estimates and one-second reference search."""

import csv
from pathlib import Path

import cv2
import numpy as np

from .core import iso, parse_time
from .enf_io import reference as _reference
from .media import audio, video_file
from .search import check_device
from .search import scores as _scores
from .search import search as _search
from .track import WINDOW
from .track import track as _track

MIN_PAIRS = 50


def _video(path, opts):
    file = video_file(path)
    capture = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not capture.isOpened() or not 8 <= fps <= 1000:
            raise ValueError("Video input requires a known, constant frame rate")
        readout = float(opts.get("readout_ms", 0)) / 1000
        if not 0 <= readout <= 1.01 / fps:
            raise ValueError("readout_ms must be between zero and one frame period")
        samples, pts = [], []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            x, y, w, h = map(int, opts.get("roi", (0, 0, width, height)))
            if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
                raise ValueError("roi must lie inside the video frame")
            gray = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
            samples.append(gray.mean(axis=1) if readout else gray.mean())
            pts.append(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        if not samples:
            raise ValueError("No decodable frames")
        if np.ptp(pts) > 0 and np.ptp(pts - np.arange(len(pts)) / fps) > 0.5 / fps:
            raise ValueError("Irregular frame spacing. Use an original constant-rate clip.")
        values = np.asarray(samples)
        if not readout:
            return values, fps

        # A rolling shutter samples successive rows at different phases. Regress
        # each frame onto the spatial quadratures, removing fixed image texture
        # and a per-frame brightness gradient. This keeps the frequency sign
        # even when the carrier aliases to DC in the frame-mean series.
        carrier = float(opts.get("nominal", 50)) * int(opts.get("harmonic", 2))
        if h < 8 or readout * carrier * h / height < 0.65:
            raise ValueError("Too few row phases. Use a taller ROI, or omit readout_ms.")
        rows = np.arange(h) / height
        phase = 2 * np.pi * carrier * readout * rows
        basis = np.column_stack([np.cos(phase), np.sin(phase), np.ones(h), rows])
        weights = np.linalg.pinv(basis)
        values -= values.mean(axis=0)
        return values @ (weights[0] - 1j * weights[1]), fps
    finally:
        capture.release()


def run(path: Path, options: dict, out: Path) -> dict:
    """Estimate electrical frequency, optionally searching a one-second reference CSV."""
    nominal = float(options.get("nominal", 50))
    mode = options.get("mode", "audio")
    if nominal not in (50, 60) or mode not in ("audio", "video"):
        raise ValueError("Use nominal 50 or 60 and mode audio or video")
    bank = options.get("harmonic_bank", False)
    if type(bank) is not bool or (bank and (mode != "audio" or "harmonic" in options)):
        raise ValueError("harmonic_bank must be boolean and is exclusive to auto-harmonic audio")
    harmonics = [1, 2, 3] if mode == "audio" else [2]
    if "harmonic" in options:
        h = options["harmonic"]
        if type(h) is not int or not 1 <= h <= 6:
            raise ValueError("harmonic must be an integer from 1 to 6")
        harmonics = [h]
    device = options.get("device", "cpu")
    if device != "cpu" and not options.get("reference"):
        raise ValueError("Accelerated ENF search requires a reference grid")
    if options.get("calibration") and not options.get("reference"):
        raise ValueError("Calibration requires a reference grid")
    review_noisy = options.get("review_noisy", False)
    if type(review_noisy) is not bool or (review_noisy and not options.get("calibration")):
        raise ValueError("review_noisy must be boolean and requires calibration when enabled")
    backend = check_device(device)
    details = {"backend": backend, "mode": mode, "nominal_hz": nominal, "window_s": WINDOW}
    warnings = ["A matching periodic tone may come from playback or later copying."]
    result = {
        "status": "inconclusive",
        "summary": "No usable ENF trace",
        "details": details,
        "warnings": warnings,
        "artifacts": [],
        "candidates": [],
    }
    if mode == "audio":
        rate = 2000
        values = audio(path, rate=rate)
    else:
        values, rate = _video(path, options)
        warnings.append("Video estimates depend on frame timing, lighting, and motion.")
    details["sample_rate"] = rate
    if len(values) < round(rate * WINDOW):
        result["summary"] = f"ENF extraction needs at least {WINDOW} seconds"
        return result

    tracks = {}
    if bank:
        from .harmonics import track_bank

        tracks["bank"] = track_bank(values, nominal)
        details.update(harmonics=[1, 2, 3, 4, 5, 6], estimator="harmonic-bank-v1", step_hz=0.002)
        warnings.append(
            "Experimental six-harmonic estimate. Motor tones can follow a similar path."
        )
    for h in [] if bank else harmonics:
        track = _track(values, rate, nominal, h)
        if track is not None:
            tracks[h] = track
    if not tracks:
        result["summary"] = "Flicker aliases near DC or Nyquist. Try calibrated readout_ms."
        return result

    def quality(h):
        _, freq, snr = tracks[h]
        dynamic = np.isfinite(freq).sum() >= max(2, 0.8 * len(freq)) and np.nanstd(freq) > 0.001
        return (dynamic, float(np.mean(np.where(np.isfinite(freq), np.minimum(snr, 40), 0))))

    harmonic = max(tracks, key=quality)
    centers, freq, snr = tracks[harmonic]
    valid = np.isfinite(freq)
    count = int(valid.sum())
    details.update(
        harmonic=harmonic,
        valid_samples=count,
        total_samples=len(freq),
        median_snr_db=round(float(np.median(snr)), 2),
    )
    if count < 0.8 * len(freq) or count < 2:
        result["summary"] = "Insufficient stable, high-SNR samples near the expected frequency"
        return result
    if np.nanstd(freq) < 0.001:
        result["summary"] = "Carrier is too constant to timestamp"
        return result

    start = parse_time(options["start"]) if options.get("start") else None
    out.mkdir(parents=True, exist_ok=True)
    with (out / "enf.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        header = ["seconds", "frequency", "snr_db"]
        writer.writerow(header if start is None else ["timestamp", *header])
        for offset, value, level in zip(centers, freq, snr):
            row = [int(offset), f"{value:.7f}" if np.isfinite(value) else "", f"{level:.2f}"]
            writer.writerow(row if start is None else [iso(start + float(offset)), *row])
    result["artifacts"].append("enf.csv")
    if not options.get("reference"):
        result.update(
            status="measured", summary=f"Extracted {count} ENF samples at harmonic {harmonic}"
        )
        return result
    if count < MIN_PAIRS:
        result["summary"] = f"Need at least {MIN_PAIRS} valid samples to search"
        return result

    segments = _reference(options["reference"], nominal)
    best, tested = _search(segments, centers, freq, device)
    calibration = None
    if options.get("calibration"):
        from .calibration import read

        calibration = read(options["calibration"], options["reference"], nominal)
    ref = assess(result, segments, centers, freq, best, tested, calibration)
    if review_noisy:
        from .noisy import review

        review(segments, [(result, centers, freq, best)], device, calibration)
    if ref is not None:
        with (out / "enf-match.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["timestamp", "seconds", "observed_hz", "reference_hz"])
            for (t, reference_hz), offset, value in zip(ref, centers, freq):
                writer.writerow(
                    [
                        iso(t),
                        int(offset),
                        f"{value:.7f}" if np.isfinite(value) else "",
                        reference_hz,
                    ]
                )
        result["artifacts"].append("enf-match.csv")
    return result


def _bounded(values):
    center = np.median(values)
    radius = 3 * 1.4826 * np.median(np.abs(values - center))
    return np.clip(values, center - radius, center + radius)


def robust_halves(ref, freq):
    """Require each half to survive clipping at three robust standard deviations."""
    out = []
    for part in (slice(None, len(freq) // 2), slice(len(freq) // 2, None)):
        valid = np.isfinite(freq[part])
        if valid.sum() < 2:
            return [0.0, 0.0]
        x, y = _bounded(ref[part, 1][valid]), _bounded(freq[part][valid])
        out.append(float(_scores(x, y)[0]))
    return out


def half_scores(ref, freq):
    return [
        float(_scores(ref[part, 1], freq[part])[0])
        for part in (slice(None, len(freq) // 2), slice(len(freq) // 2, None))
    ]


def assess(result, segments, centers, freq, best, tested, calibration=None):
    """Share thresholds and half-window checks between scan and batch searches."""
    details = result["details"]
    warnings = result["warnings"]
    details.update(
        searched_windows=tested,
        best_score=round(best[0][0], 6) if best else None,
        runner_up_score=round(best[1][0], 6) if len(best) > 1 else None,
    )
    passed = True
    if calibration is not None:
        from .calibration import apply_gate, statistic

        passed = apply_gate(calibration, statistic(best), len(freq), tested, details, 0.01)
        warnings.append(
            "The control tail fraction is an empirical diagnostic, not a probability that a date is correct."
        )
    if tested == 0:
        result["summary"] = "Reference contains no continuous window spanning this trace"
    elif not best or best[0][0] < 0.82:
        result["summary"] = "Reference correlation too weak"
    elif len(best) > 1 and best[0][0] - best[1][0] < 0.08:
        result["summary"] = "Ambiguous reference peaks"
    elif not passed:
        result["summary"] = "Candidate failed the archive-specific negative controls"
    else:
        r, stamp = best[0]
        first = stamp + centers[0]
        segment = next(s for s in segments if s[0, 0] - 1e-5 <= first <= s[-1, 0] + 1e-5)
        # Tiny accepted spacing errors can accumulate over a long archive.
        # Locate the actual peak row, even if the archive clock drifted.
        i = np.searchsorted(segment[:, 0], first - 1e-5)
        ref = segment[i : i + len(freq)]
        # Avoid accepting a single dramatic excursion followed by unrelated
        # material. The halves are diagnostic checks, not independent trials.
        halves = half_scores(ref, freq)
        details["half_correlations"] = halves
        if min(halves) < 0.55:
            result["summary"] = "Candidate failed the two-half consistency check"
            return None
        clipped = robust_halves(ref, freq)
        details["robust_half_correlations"] = clipped
        if min(clipped) < 0.55:
            result["summary"] = "Candidate depends on extreme samples in one or both halves"
            return None
        result.update(
            status="match",
            summary=f"Candidate clip start {iso(stamp)} (score {r:.3f})",
            candidates=[
                {
                    "time": iso(stamp),
                    "score": r,
                    "uncertainty_s": 5 if details.get("harmonic") == "bank" else WINDOW // 2,
                }
            ],
        )
        warnings.append(
            "Correlation and window width are heuristics. Verify on independent material."
        )
        if tested == 1:
            warnings.append(
                "Only one offset was possible. This is a consistency check and cannot independently establish the time."
            )
        return ref
    return None
