"""Spot known, repeatable audio snippets in a longer historical recording."""

import math
import re
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from .core import result, write_csv
from .media import audio
from .sync import _blocks

_EXTS = {".wav", ".flac", ".m4a", ".mp3", ".aac", ".ogg", ".opus", ".aif", ".aiff", ".mp4", ".webm"}


def _resolve(hits, separation, threshold, margin):
    """Compare competing labels within one refractory period of the strongest hit."""
    hits.sort()
    keep = np.ones(len(hits), dtype=bool)
    times = np.array([t for t, _, _ in hits])
    accepted = []
    count = 0
    for i in sorted(range(len(hits)), key=lambda i: -hits[i][2]):
        t, name, score = hits[i]
        if score < threshold:
            break
        if not keep[i]:
            continue
        lo, hi = np.searchsorted(times, [t - separation, t + separation + 1])
        rivals = [s for k, (_, label, s) in enumerate(hits[lo:hi], lo) if keep[k] and label != name]
        keep[lo:hi] = False
        if rivals and score - max(rivals) <= margin:
            count += 1
            continue
        accepted.append((t, name, score))
    return sorted(accepted), count


def _hits(x, y, label, cutoff):
    """Find score peaks with the adjacent sample on each side of a block."""
    previous = None
    offset, left = 0, -1.0
    for start, corr in _blocks(x, y):
        current = np.abs(corr)
        if previous is not None:
            scores = np.r_[left, previous, current[0]]
            idx, _ = find_peaks(scores, height=cutoff)
            yield from ((offset + int(i) - 1, label, float(scores[i])) for i in idx)
        left = -1.0 if previous is None else previous[-1]
        previous = current
        offset = start
    if previous is not None:
        scores = np.r_[left, previous, -1.0]
        idx, _ = find_peaks(scores, height=cutoff)
        yield from ((offset + int(i) - 1, label, float(scores[i])) for i in idx)


def run(path, options, out):
    folder = Path(options["reference"])
    if not folder.is_dir():
        raise ValueError("Cues reference must be a directory of audio templates")
    files = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in _EXTS and not p.name.startswith(".")
    )
    labels = [p.stem for p in files]
    if not files or len(set(labels)) != len(files):
        raise ValueError("Supply one or more templates with distinct filename stems")
    if any(not re.fullmatch(r"\w[\w. -]*", label) for label in labels):
        raise ValueError(
            "Start each template label with a letter, digit or underscore. Use simple filenames."
        )
    rate = int(options.get("rate_hz", 8000))
    threshold = float(options.get("min_score", 0.75))
    margin = float(options.get("min_margin", 0.07))
    sep = float(options.get("separation_s", 0.3))
    if (
        not 100 <= rate <= 48000
        or not 0 <= margin < threshold <= 1
        or not 0 < sep
        or not math.isfinite(sep)
    ):
        raise ValueError(
            "Check rate_hz (100–48000), 0 <= min_margin < min_score <= 1 and positive separation_s"
        )
    gap = max(1, round(sep * rate))
    x = audio(path, rate)
    hits = []
    notices = []
    for file in files:
        y = audio(file, rate).astype(float)
        if not max(32, rate // 10) <= len(y) <= len(x) or np.std(y) < 1e-10:
            notices.append(f"Skipped {file.name}: too long, too short or flat.")
            continue
        # Keep slightly sub-threshold competitors until the competing-label
        # margin check. Suppress nearby repeats jointly across all templates.
        hits.extend(_hits(x, y, file.stem, threshold - margin))
    selected, ambiguous = _resolve(hits, gap, threshold, margin)
    write_csv(
        out / "cues.csv",
        ["seconds", "label", "score"],
        ((i / rate, label, score) for i, label, score in selected),
    )
    if ambiguous:
        notices.append(f"Withheld {ambiguous} detections with competing labels.")
    notices.append(
        "Offsets refer to the start of each template. Check for repeated or rebroadcast material."
    )
    return result(
        "measured" if selected else "inconclusive",
        f"{len(selected)} distinct cue detections from {len(files)} templates",
        artifacts=["cues.csv"],
        warnings=notices,
        rate_hz=rate,
        ambiguous=ambiguous,
        detections=len(selected),
    )
