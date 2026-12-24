"""Full-recording ENF-WHU field trial. Only local, user-supplied dataset files are read."""

import argparse
import json
import sys
import wave
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

from traceclock import __version__, enf
from traceclock.core import parse_time, rows
from traceclock.search import scores, search

REVISION = "78ed7f3784949f769f291fc1cb94acd10da6322f"


def mains(path):
    """Demodulate the power measurement independently of microphone audio."""
    rate, data = wavfile.read(path, mmap=True)
    if rate != 400 or data.ndim != 1:
        raise ValueError(f"Expected a mono 400 Hz power record in {path}")
    n = len(data) // rate
    # Each 100 ms window spans exactly five nominal cycles.
    z = data[: n * rate].reshape(-1, 40) @ np.exp(-2j * np.pi * np.arange(40) / 8)
    changes = np.angle(z[1:] * z[:-1].conj()) * (10 / (2 * np.pi))
    power = 50 + np.convolve(changes, np.ones(11) / 11, mode="valid")[::10]
    return np.column_stack((np.arange(1, n), power))


def truth(day, short):
    """Locate the short mains trace in its day, independently of microphone audio."""
    # Phase can drift between recorders despite identical frequency changes.
    # Limit isolated phase discontinuities only for ground-truth alignment.
    value = scores(np.clip(day[:, 1], 49.92, 50.08), np.clip(short[:, 1], 49.92, 50.08))
    best = int(value.argmax())
    score = float(value[best])
    value[max(0, best - 60) : best + 61] = 0
    return best, score, score - float(value.max())


def assess_recording(path, grid, other, temporary, expected, bank):
    output = temporary / ("bank" if bank else "standard")
    result = enf.run(path, dict(nominal=50, harmonic_bank=bank, reference=grid), output)
    details = result["details"]
    fields = dict(
        valid=details.get("valid_samples", 0),
        total=details.get("total_samples", 0),
        harmonic=details.get("harmonic"),
        score=details.get("best_score"),
    )
    if result["status"] == "match":
        if expected is None:
            fields.update(decision="false_match")
        else:
            delta = parse_time(result["candidates"][0]["time"]) - expected
            fields.update(error_s=delta, decision="within_5s" if abs(delta) <= 5 else "wrong")
    else:
        fields.update(decision="withheld")
    if expected is not None:
        fields["alternate_day_match"] = False
        if "enf.csv" in result["artifacts"]:
            trace = rows(output / "enf.csv")
            y = np.array([float(row["frequency"] or "nan") for row in trace])
            t = np.array([float(row["seconds"]) for row in trace])
            peaks, n = search([other], t, y)
            control = dict(status="inconclusive", details={}, warnings=[])
            enf.assess(control, [other], t, y, peaks, n)
            fields["alternate_day_match"] = control["status"] == "match"
    return fields


def _excerpt(path, tmp, first120, last120):
    if not (first120 or last120):
        return path, 0
    clip = tmp / "prefix.wav"
    with wave.open(str(path), "rb") as source, wave.open(str(clip), "wb") as dest:
        frames = 120 * source.getframerate()
        if source.getnframes() < frames:
            raise ValueError("The 120-second test requires complete excerpts")
        start = source.getnframes() - frames if last120 else 0
        source.setpos(start)
        offset = start / source.getframerate()
        dest.setparams(source.getparams())
        dest.writeframes(source.readframes(frames))
    return clip, offset


def run(root, split, first120=False, last120=False):
    days = sorted((root / "H1_ref_one_day").glob("*_ref.wav"))
    if len(days) != 28:
        raise ValueError("Supply ENF-WHU-Dataset with all 28 daily references")
    targets = {p.name: [int(i) for i in p.stem.split("_")[0].split("-")] for p in days}
    results = []
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        grid = tmp / "day.npy"
        for i, file in enumerate(days):
            labels = targets[file.name]
            if (split == "development") != (labels[0] <= 42):
                continue
            trace = mains(file)
            other_file = days[(i + 1) % len(days)]
            other = mains(other_file)
            np.save(grid, trace)
            for number in range(labels[0], labels[-1] + 1):
                path = root / "H1" / f"{number:03d}.wav"
                ref = root / "H1_ref" / f"{number:03d}_ref.wav"
                aligned, agreement, margin = truth(trace, mains(ref))
                entry = dict(
                    clip=path.name,
                    day=file.name,
                    alternate=other_file.name,
                    alignment=round(agreement, 6),
                    alignment_margin=round(margin, 6),
                    verified_reference=agreement >= 0.90 and margin >= 0.05,
                )
                path, offset = _excerpt(path, tmp, first120, last120)
                for bank in (False, True):
                    trial = assess_recording(path, grid, other, tmp, aligned + offset, bank)
                    if not entry["verified_reference"] and "error_s" in trial:
                        trial["decision"] = "unverified_match"
                    entry["bank" if bank else "standard"] = trial
                results.append(entry)
                print(
                    entry["clip"],
                    entry["alignment"],
                    entry["standard"]["decision"],
                    entry["bank"]["decision"],
                    entry["bank"].get("error_s"),
                    file=sys.stderr,
                    flush=True,
                )
        if split == "test":
            for index in range(10):
                path = root / "H0" / f"O{index + 1:02d}.wav"
                file = days[index]
                np.save(grid, mains(file))
                entry = dict(clip=path.name, day=file.name)
                path, offset = _excerpt(path, tmp, first120, last120)
                for bank in (False, True):
                    entry["bank" if bank else "standard"] = assess_recording(
                        path, grid, None, tmp, None, bank
                    )
                results.append(entry)
    tot = {}
    for method in ("standard", "bank"):
        counts = Counter(row[method]["decision"] for row in results if "alignment" in row)
        counts["wrong_day"] = sum(row[method].get("alternate_day_match", False) for row in results)
        counts["negative_matches"] = sum(
            row[method]["decision"] == "false_match" for row in results
        )
        tot[method] = counts
    return dict(
        version=__version__,
        source_revision=REVISION,
        split=split,
        excerpt="first120" if first120 else "last120" if last120 else "full",
        totals=tot,
        records=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    timing = p.add_mutually_exclusive_group()
    timing.add_argument(
        "--last120",
        action="store_true",
        help="use only the last 120 seconds of each microphone recording",
    )
    timing.add_argument(
        "--first120",
        action="store_true",
        help="use only the first 120 seconds of each microphone recording",
    )
    p.add_argument("--split", required=True, choices=("development", "test"))
    print(json.dumps(run(**vars(p.parse_args())), indent=2, allow_nan=False))
