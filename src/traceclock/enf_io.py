"""Load grid references, retaining missing intervals as hard search boundaries."""

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from .core import parse_time

_BLOCK = 262144


def _neso(stream):
    """Fast path for NESO's bare UTC YYYY-MM-DD HH:MM:SS,f rows."""
    pieces = []
    # Use S20, not S19. Detect an extra character before casting so an offset
    # or fractional second never silently disappears inside a fixed-width field.
    while stream.peek(1):
        chunk = np.loadtxt(
            stream, delimiter=",", dtype="S20,f8", comments=None, max_rows=_BLOCK, ndmin=1
        )
        stamps = chunk["f0"]
        if not len(stamps):
            break
        raw = chunk.view(np.uint8).reshape(len(chunk), -1)
        if np.any(np.char.str_len(stamps) != 19) or any(
            np.any(raw[:, pos] != ord(char)) for pos, char in zip((4, 7, 10, 13, 16), "-- ::")
        ):
            raise ValueError("Alternate timestamp format")
        block = np.empty((len(chunk), 2), dtype=np.float64)
        block[:, 0] = stamps.astype("datetime64[s]").astype(np.int64)
        block[:, 1] = chunk["f1"]
        pieces.append(block)
    if not pieces:
        raise ValueError("Empty reference")
    return np.concatenate(pieces) if len(pieces) > 1 else pieces[0]


def _csv(path):
    with path.open("rb") as stream:
        if stream.readline().decode("utf-8-sig").strip() == "dtm,f":
            try:
                return _neso(stream)
            except (TypeError, ValueError, OverflowError):
                # Quoted values, offsets, missing samples or malformed rows.
                pass
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        fields = {k.strip().lower(): i for i, k in enumerate(next(reader, []))}
        if {"timestamp", "frequency"}.issubset(fields):
            key, value = "timestamp", "frequency"
        elif {"dtm", "f"}.issubset(fields):
            key, value = "dtm", "f"
        else:
            raise ValueError("Expected timestamp,frequency or dtm,f in reference CSV")

        def pairs():
            t, f = fields[key], fields[value]
            for row in reader:
                if len(row) <= max(t, f) or not row[t] or not row[f]:
                    continue
                stamp = row[t].strip()
                if key == "dtm" and datetime.fromisoformat(stamp).tzinfo is None:
                    stamp += "+00:00"
                yield parse_time(stamp)
                yield float(row[f])

        return np.fromiter(pairs(), dtype=np.float64).reshape(-1, 2)


def _validate(data, nominal):
    gaps = []
    unsorted = False
    if data.ndim != 2 or data.shape[1] != 2 or data.dtype.kind != "f" or data.dtype.itemsize != 8:
        raise ValueError("Expected float64 grid array with two columns")
    if not len(data):
        raise ValueError("Reference requires finite values and absolute timestamps")
    for i in range(0, len(data), _BLOCK):
        block = data[i : i + _BLOCK + 1]
        if not np.isfinite(block).all():
            raise ValueError("Reference requires finite values and absolute timestamps")
        if (block[:, 0] < -62135596800).any() or (block[:, 0] >= 253402300800).any():
            raise ValueError("UTC timestamp outside the supported date range")
        if np.any(np.abs(block[:, 1] - nominal) > 2):
            raise ValueError(
                "Unexpected reference frequency. Check nominal, units and missing data."
            )
        intervals = np.diff(block[:, 0])
        if (intervals < 0.9999).any():
            unsorted = True
        gaps.extend(np.flatnonzero(intervals > 1.0001) + i + 1)
    return gaps, unsorted


def reference(path, nominal):
    """Return one view per contiguous interval of [POSIX seconds, frequency Hz]."""
    if nominal not in (50, 60):
        raise ValueError("Use nominal 50 or 60")
    file = Path(path)
    compiled = file.suffix.lower() == ".npy"
    if compiled:
        data = np.load(file, allow_pickle=False, mmap_mode="r")
        if not isinstance(data, np.ndarray):
            data.close()
            raise ValueError("Expected a single .npy array")
    else:
        data = _csv(file)
    gaps, unsorted = _validate(data, nominal)
    if unsorted and not compiled:
        data = data[data[:, 0].argsort()]
        gaps, unsorted = _validate(data, nominal)
    if unsorted:
        raise ValueError("Expected ordered one-second grid samples without duplicates")
    return np.split(data, gaps) if gaps else [data]
