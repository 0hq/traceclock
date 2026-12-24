"""Electrical network frequency (ENF) estimates and one-second reference search."""

import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy import signal

from .core import iso, parse_time
from .media import audio

WINDOW = 6  # seconds, centered on each estimate
MIN_PAIRS = 50


def _video(path, opts):
    file = Path(path).resolve(strict=True)
    if not file.is_file():
        raise ValueError("Expected a local video file")
    capture = cv2.VideoCapture(str(file))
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


def _track(values, rate, nominal, harmonic):
    """Estimate one harmonic with overlapping, Hann-tapered local spectra."""
    carrier = nominal * harmonic
    alias = (carrier + rate / 2) % rate - rate / 2
    span = harmonic * 0.25
    # The magnitude spectrum of a real signal cannot tell opposite signs apart.
    if not np.iscomplexobj(values) and min(abs(alias), rate / 2 - abs(alias)) <= span + 0.4:
        return None
    size = round(rate * WINDOW)
    taper = np.hanning(size)
    centers = np.arange(WINDOW // 2, (len(values) - size) / rate + WINDOW // 2 + 1e-8)
    # Mix the signed alias to baseband. Fourier indeterminacy at multiples
    # of frame rate is resolved by the specified grid and harmonic.
    mixer = taper * np.exp(-2j * np.pi * alias * np.arange(size) / rate)
    nfft = 4 * size
    df = rate / nfft
    bins = np.arange(-int(3.5 / df), int(3.5 / df) + 1)
    search = np.flatnonzero(np.abs(bins * df) <= span + df)
    baseline = np.abs(bins * df) >= span + 0.5
    freqs, snrs = [], []
    for center in centers:
        start = round((center - WINDOW // 2) * rate)
        block = values[start : start + size]
        if not np.iscomplexobj(values):
            block = block - block.mean()
        amp = np.abs(np.fft.fft(block * mixer, n=nfft)[bins])
        peak = search[amp[search].argmax()]
        log_amp = np.log(np.maximum(amp, 1e-15))
        a, b, c = log_amp[peak - 1 : peak + 2]
        denom = a - 2 * b + c
        delta = 0.5 * (a - c) / denom if denom < 0 else 0
        offset = (bins[peak] + delta) * df
        snr = 20 * (b - np.median(log_amp[baseline])) / np.log(10)
        valid = abs(offset) <= span and abs(delta) <= 0.5 and snr >= 14
        freqs.append(nominal + offset / harmonic if valid else np.nan)
        snrs.append(snr)
    return centers, np.array(freqs), np.array(snrs)


def _reference(path, nominal):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = {f.lower().strip(): f for f in reader.fieldnames or ()}
        if {"timestamp", "frequency"}.issubset(fields):
            key, value = "timestamp", "frequency"
        elif {"dtm", "f"}.issubset(fields):
            key, value = "dtm", "f"
        else:
            raise ValueError("Expected timestamp,frequency or dtm,f in reference CSV")

        def pairs():
            time_field, frequency_field = fields[key], fields[value]
            for row in reader:
                if not row[time_field] or not row[frequency_field]:
                    continue
                stamp = row[time_field].strip()
                # NESO exports can contain bare UTC timestamps.
                if key == "dtm" and datetime.fromisoformat(stamp).tzinfo is None:
                    stamp += "+00:00"
                yield parse_time(stamp)
                yield float(row[frequency_field])

        data = np.fromiter(pairs(), dtype=float).reshape(-1, 2)
    if len(data) == 0 or not np.isfinite(data).all():
        raise ValueError("Reference requires finite values and absolute timestamps")
    if np.any(np.abs(data[:, 1] - nominal) > 2):
        raise ValueError("Unexpected reference frequency. Check nominal, units and missing data.")
    # Archive exports need not be chronological.
    if np.any(np.diff(data[:, 0]) < 0):
        data = data[data[:, 0].argsort()]
    intervals = np.diff(data[:, 0])
    if (intervals < 0.9999).any():
        raise ValueError("Expected one reference sample per second, without duplicates")
    # Never slide across a missing interval or silently change the time axis.
    return np.split(data, np.flatnonzero(intervals > 1.0001) + 1)


def _scores(reference, query):
    """Sliding Pearson correlation, using identical valid positions at each lag."""
    valid = np.isfinite(query)
    q = np.where(valid, query - np.nanmean(query), 0)
    ref = reference - reference.mean()
    if not np.any(q):
        return np.zeros(len(ref) - len(query) + 1)

    def corr(a, b):
        return signal.correlate(a, b, mode="valid", method="auto")

    mask = valid.astype(float)
    energy = corr(ref**2, mask) - corr(ref, mask) ** 2 / valid.sum()
    denom = np.sqrt(np.maximum(energy, 0) * np.dot(q, q))
    # Skip nearly constant reference windows, including telemetry freezes.
    values = np.divide(
        corr(ref, q),
        denom,
        out=np.zeros_like(denom),
        where=(denom > 0) & (energy > valid.sum() * 1e-6),
    )
    return np.clip(values, -1, 1)


def _combined_scores(reference, query):
    # Long trends can look convincing even with an unrelated fingerprint.
    # Check shorter-term movements too. Smooth the reference to roughly match
    # the Hann-window estimator before differencing to limit noise amplification.
    lag = 4
    smooth = np.convolve(
        np.pad(reference, 2, mode="edge"), [0.05, 0.2, 0.5, 0.2, 0.05], mode="valid"
    )
    local = _scores(smooth[lag:] - smooth[:-lag], query[lag:] - query[:-lag])
    return (_scores(reference, query) + local) / 2


def _search(segments, centers, query):
    """Keep runner-up windows far enough apart to represent different events."""
    ranked = []
    tested = 0
    for segment in segments:
        for pos in range(0, len(segment) - len(query) + 1, 262144):
            part = segment[pos : pos + 262144 + len(query) - 1]
            scores = _combined_scores(part[:, 1], query)
            tested += len(scores)
            for _ in range(3):
                index = int(scores.argmax())
                if scores[index] <= 0:
                    break
                ranked.append((float(scores[index]), float(part[index, 0] - centers[0])))
                scores[max(0, index - WINDOW) : index + WINDOW + 1] = -1
    best = []
    for score, stamp in sorted(ranked, reverse=True):
        if all(abs(stamp - other) > WINDOW for _, other in best):
            best.append((score, stamp))
        if len(best) == 2:
            break
    return best, tested


def run(path: Path, options: dict, out: Path) -> dict:
    """Estimate electrical frequency, optionally searching a one-second reference CSV."""
    nominal = float(options.get("nominal", 50))
    mode = options.get("mode", "audio")
    if nominal not in (50, 60) or mode not in ("audio", "video"):
        raise ValueError("Use nominal 50 or 60 and mode audio or video")
    harmonics = [1, 2, 3] if mode == "audio" else [2]
    if "harmonic" in options:
        h = options["harmonic"]
        if type(h) is not int or not 1 <= h <= 6:
            raise ValueError("harmonic must be an integer from 1 to 6")
        harmonics = [h]
    details = {"mode": mode, "nominal_hz": nominal, "window_s": WINDOW}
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
    for h in harmonics:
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
    best, tested = _search(segments, centers, freq)
    details.update(
        searched_windows=tested,
        best_score=round(best[0][0], 6) if best else None,
        runner_up_score=round(best[1][0], 6) if len(best) > 1 else None,
    )
    if tested == 0:
        result["summary"] = "Reference contains no continuous window spanning this trace"
    elif not best or best[0][0] < 0.82:
        result["summary"] = "Reference correlation too weak"
    elif len(best) > 1 and best[0][0] - best[1][0] < 0.08:
        result["summary"] = "Ambiguous reference peaks"
    else:
        r, stamp = best[0]
        first = stamp + centers[0]
        segment = next(s for s in segments if s[0, 0] <= first <= s[-1, 0])
        i = round(first - segment[0, 0])
        ref = segment[i : i + len(freq)]
        # Avoid accepting a single dramatic excursion followed by unrelated
        # material. The halves are diagnostic checks, not independent trials.
        half_scores = [
            float(_scores(ref[part, 1], freq[part])[0])
            for part in (slice(None, len(freq) // 2), slice(len(freq) // 2, None))
        ]
        details["half_correlations"] = half_scores
        if min(half_scores) < 0.55:
            result["summary"] = "Candidate failed the two-half consistency check"
            return result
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
        result.update(
            status="match",
            summary=f"Candidate clip start {iso(stamp)} (score {r:.3f})",
            candidates=[{"time": iso(stamp), "score": r, "uncertainty_s": WINDOW // 2}],
        )
        warnings.append(
            "Correlation and window width are heuristics. Verify on independent material."
        )
    return result
