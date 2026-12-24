"""Bounded device checks and reproducible search-only timing trials."""

import json
import platform
import re
import statistics
from time import perf_counter

import numpy as np

from . import __version__
from .enf_io import reference
from .search import check_device, search_many


def _examples(segments, count, width):
    rng = np.random.default_rng(65656)
    ref = max(segments, key=len)
    if len(ref) < 2 * width:
        raise ValueError("Benchmark needs a continuous grid at least twice the query length")
    offsets = rng.integers(0, len(ref) - width + 1, count)
    queries = np.stack([ref[i : i + width, 1] for i in offsets])
    queries += rng.normal(size=queries.shape) * 0.0005
    queries[1::2, 9::17] = np.nan
    centers = np.arange(3, width + 3)
    return centers, queries, ref[offsets, 0] - centers[0]


def _validate(result, baseline, truth):
    ranks, tested = result
    expected, expected_n = baseline
    if tested != expected_n or len(ranks) != len(expected):
        raise RuntimeError("Backend evaluated a different number of positions")
    errors = []
    exact = 0
    for peaks, ref, t in zip(ranks, expected, truth):
        if len(peaks) != len(ref) or not peaks:
            raise RuntimeError("No peaks or different candidate counts")
        exact += int(peaks[0][1] == t)
        for (s, p), (s0, p0) in zip(peaks, ref):
            if abs(s - s0) > 1e-7 or p != p0:
                raise RuntimeError(f"Peak differs from CPU: {(s, p)} versus {(s0, p0)}")
            errors.append(abs(s - s0))
    if exact != len(ranks):
        raise RuntimeError(
            f"Recovered {exact}/{len(ranks)} planted times. Check reference quality."
        )
    return {"max_score_difference": float(max(errors)), "planted_peaks_recovered": exact}


def run(args):
    info = check_device(args.device)
    if args.require_b300 and (
        not args.device.startswith("cuda") or not re.search(r"\bB300\b", info.get("name", ""), re.I)
    ):
        raise RuntimeError("Expected a CUDA device named B300. No benchmark recorded.")
    if not 1 <= args.queries <= 256 or not 50 <= args.width <= 3600 or not 1 <= args.repeats <= 25:
        raise ValueError("Use 1–256 queries, 50–3600 samples and 1–25 repeats")
    if args.output and args.output.exists():
        raise ValueError("Choose an unused output file")
    if args.grid:
        from .runner import digest

        segments = reference(args.grid, args.nominal)
        source = {"sha256": digest(args.grid), "nominal_hz": args.nominal}
    else:
        size = 86400
        rng = np.random.default_rng(17)
        data = args.nominal + np.convolve(
            rng.normal(size=size) * 0.048, np.ones(5) / 5, mode="same"
        )
        segments = [np.column_stack([np.arange(size), data])]
        source = {"synthetic": True, "nominal_hz": args.nominal}
    centers, queries, truth = _examples(segments, args.queries, args.width)
    baseline = search_many(segments, centers, queries)

    def search():
        return search_many(segments, centers, queries, device=args.device)

    validation = _validate(search(), baseline, truth)
    gpu = args.device.startswith("cuda")
    if gpu:
        import torch

        torch.cuda.synchronize(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    elapsed = []
    for _ in range(args.repeats):
        start = perf_counter()
        result = search()
        if gpu:
            torch.cuda.synchronize(args.device)
        elapsed.append(perf_counter() - start)
        _validate(result, baseline, truth)
    if gpu:
        info["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
    measured = statistics.median(elapsed)
    report = {
        "version": __version__,
        "platform": platform.system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "backend": info,
        "scope": "ENF peak search, including transfers. Excludes grid I/O, extraction and validation.",
        "source": source,
        "samples_per_trace": args.width,
        "queries": args.queries,
        "offsets_per_trace": baseline[1],
        "seconds": elapsed,
        "median_s": measured,
        "offsets_per_s": args.queries * baseline[1] / measured,
        **validation,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)
    return 0
