"""Batched ENF matching. Time and frequency values are always double precision."""

import re

import numpy as np
from scipy import signal

from .track import WINDOW

# Width of the exclusion region plus one guarantees a distinct runner-up.
_K = 2 * WINDOW + 2
_WEIGHTS = (0.05, 0.2, 0.5, 0.2, 0.05)
_LAG = 4
_BLOCK = 262144


def check_device(device):
    if device == "cpu":
        return {"device": "cpu"}
    if device != "torch-cpu" and not re.fullmatch(r"cuda(:[0-9]+)?", str(device)):
        raise ValueError("Choose cpu, torch-cpu or cuda[:index]")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "This backend requires optional PyTorch. Install traceclock[torch]."
        ) from exc
    info = {"device": device, "torch_version": str(torch.__version__)}
    if device != "torch-cpu":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Refusing to substitute CPU results.")
        if ":" in device and int(device.split(":")[1]) >= torch.cuda.device_count():
            raise ValueError(f"Device {device} is outside the visible CUDA device range")
        target = torch.device(device)
        info.update(
            name=torch.cuda.get_device_name(target),
            cuda_version=torch.version.cuda,
            capability=list(torch.cuda.get_device_capability(target)),
        )
    return info


def scores(reference, query):
    """Sliding Pearson correlation with invalid query positions masked at each offset."""
    valid = np.isfinite(query)
    n = int(valid.sum())
    total = len(reference) - len(query) + 1
    if n < 2:
        return np.zeros(total)
    q = np.where(valid, query - query[valid].mean(), 0.0)
    power = q @ q
    # Repeated decimal values can leave a small centering residual. With
    # holes, this residual can otherwise correlate against the mask itself.
    if power <= n * 1e-24:
        return np.zeros(total)
    x = reference - reference.mean()

    def corr(a, b):
        return signal.correlate(a, b, mode="valid", method="auto")

    if n == len(query):

        def sums(a):
            cs = np.empty(len(a) + 1, dtype=float)
            cs[0] = 0.0
            np.cumsum(a, out=cs[1:])
            return cs[n:] - cs[:-n]

        energy = sums(x * x) - sums(x) ** 2 / n
    else:
        mask = valid.astype(float)
        energy = corr(x * x, mask) - corr(x, mask) ** 2 / n
    denom = np.sqrt(np.maximum(energy, 0) * power)
    num = corr(x, q)
    good = (denom > 0) & (energy > n * 1e-6)
    np.divide(num, denom, out=num, where=good)
    num[~good] = 0
    return np.clip(num, -1, 1, out=num)


def _smooth(x):
    return np.convolve(np.pad(x, 2, mode="edge"), _WEIGHTS, mode="valid")


def combined_scores(reference, query):
    smoothed = _smooth(reference)
    return (
        scores(reference, query)
        + scores(smoothed[_LAG:] - smoothed[:-_LAG], query[_LAG:] - query[:-_LAG])
    ) * 0.5


def _peaks(a):
    # Only copy a handful of maxima, including bins either side of a block seam.
    idx = np.argmax(a)
    lo, hi = max(idx - WINDOW, 0), min(idx + WINDOW + 1, len(a))
    positions = list(range(lo, hi))
    if lo:
        positions.append(np.argmax(a[:lo]))
    if hi < len(a):
        positions.append(hi + np.argmax(a[hi:]))
    # An adjacent block may own the global peak. Keep its best possible
    # competitor outside the first or last WINDOW bins as well.
    if len(a) > WINDOW * 2:
        positions.extend([np.argmax(a[WINDOW:]) + WINDOW, np.argmax(a[:-WINDOW])])
    return [(float(a[i]), int(i)) for i in positions if a[i] > 0]


def _mask_indices(valid, device):
    """Compute each repeated gap pattern's window energy just once per tile."""
    if valid.all():
        return None
    keys = np.packbits(valid, axis=1)
    _, first, restore = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    if len(first) == len(keys):
        return (None, None)
    import torch

    return (
        torch.as_tensor(first, device=device),
        torch.as_tensor(restore.reshape(-1), device=device),
    )


def _query_spectrum(queries, indices, length):
    import torch

    valid = torch.isfinite(queries)
    q = torch.where(valid, queries, 0.0)
    count = valid.sum(1, keepdim=True).clamp_min(1)
    q = torch.where(valid, q - q.sum(1, keepdim=True) / count, 0.0)
    qspec = torch.fft.rfft(q, n=length).conj()
    mask = None
    if indices is not None:
        first, restore = indices
        compact = valid if first is None else valid.index_select(0, first)
        sizes = count if first is None else count.index_select(0, first)
        mask = (torch.fft.rfft(compact.to(torch.float64), n=length).conj(), sizes, restore)
    return queries.shape[1], count, q.square().sum(1, keepdim=True), qspec, mask


def _torch_scores(ref, spectrum, length):
    import torch

    # For valid lags the tail of a circular correlation cannot wrap into the result.
    m, count, power, qspec, mask = spectrum
    x = ref - ref.mean()
    freq = torch.fft.rfft(x, n=length)

    def inv(v):
        return torch.fft.irfft(v, n=length)[..., : len(x) - m + 1]

    numerator = inv(freq * qspec)
    if mask is None:
        # With no holes all traces share the same rolling variance.
        def window(y):
            cs = torch.cat([y.new_zeros(1), y.cumsum(0)])
            return cs[m:] - cs[:-m]

        energy = window(x * x) - window(x).square() / m
    else:
        # Arbitrary gaps require weighted local means and sums of squares.
        spectrum_mask, sizes, restore = mask
        energy = inv(torch.fft.rfft(x * x, n=length) * spectrum_mask)
        energy.sub_(inv(freq * spectrum_mask).square() / sizes)
        if restore is not None and len(energy) > 1:
            energy = energy.index_select(0, restore)
    den = (energy.clamp_min(0) * power).sqrt()
    good = (energy > count * 1.0e-6) & (power > count * 1e-24)
    return torch.where(good, numerator / den, 0.0).clamp_(-1.0, 1.0)


def _tensor_blocks(segment, queries, device, block):
    import torch

    target = "cpu" if device == "torch-cpu" else device
    q = torch.as_tensor(queries, dtype=torch.float64, device=target)
    width = q.shape[1]
    valid = np.isfinite(queries)
    raw_masks = _mask_indices(valid, target)
    diff_masks = _mask_indices(valid[:, _LAG:] & valid[:, :-_LAG], target)
    # Leave room for the query overlap inside a power-of-two FFT.
    if block == _BLOCK:
        if target != "cpu":
            # Amortize transfers and kernel launches for small CUDA batches
            # without exceeding 2**22 query-by-FFT elements per full tile.
            block <<= min(3, (16 // len(queries)).bit_length() - 1)
        if width <= block // 2:
            block = block - width + 1
    previous_length = 0
    change = q[:, _LAG:] - q[:, :-_LAG]
    weights = torch.tensor(_WEIGHTS, dtype=torch.float64, device=target)
    # Two extra samples on both ends keep smoothing identical at chunk edges.
    for begin in range(0, len(segment) - width + 1, block):
        end = min(begin + block + width - 1, len(segment))
        start = max(0, begin - 2)
        stop = min(end + 2, len(segment))
        v = torch.as_tensor(
            np.array(segment[start:stop, 1], dtype=np.float64, copy=True), device=target
        )
        x = v[begin - start : end - start]
        padded = torch.cat([v[:1].expand(2 + start - begin), v, v[-1:].expand(2 + end - stop)])
        smooth = padded.unfold(0, 5, 1) @ weights
        delta = smooth[_LAG:] - smooth[:-_LAG]
        # Reuse the query FFTs and masks while working through the archive.
        length = 1 << (len(x) - 1).bit_length()
        if length != previous_length:
            raw_spec = _query_spectrum(q, raw_masks, length)
            diff_spec = _query_spectrum(change, diff_masks, length)
            previous_length = length
        rank = _torch_scores(x, raw_spec, length)
        rank.add_(_torch_scores(delta, diff_spec, length)).mul_(0.5)
        high, indices = rank.topk(min(_K, rank.shape[1]), dim=1)
        yield begin, [list(zip(s, t)) for s, t in zip(high.tolist(), indices.tolist())]


def _numpy_blocks(segment, queries, block):
    width = queries.shape[1]
    for begin in range(0, len(segment) - width + 1, block):
        end = min(begin + block + width - 1, len(segment))
        start = max(0, begin - 2)
        smooth = _smooth(segment[start : end + 2, 1])[begin - start : end - start]
        x = segment[begin:end, 1]
        delta = smooth[_LAG:] - smooth[:-_LAG]
        yield (
            begin,
            [_peaks((scores(x, q) + scores(delta, q[_LAG:] - q[:-_LAG])) * 0.5) for q in queries],
        )


def search_many(segments, centers, queries, device="cpu", block=_BLOCK):
    """Return (best two separated peaks per query, windows tested per query)."""
    check_device(device)
    queries = np.asarray(queries, dtype=np.float64)
    if (
        queries.ndim != 2
        or queries.shape[1] <= _LAG
        or len(centers) != queries.shape[1]
        or not len(queries)
    ):
        raise ValueError("Need a matrix of equal-length ENF traces with corresponding centers")
    if block < 1:
        raise ValueError("Use a positive search block size")
    kept = [[] for _ in queries]
    tested = 0
    for seg in segments:
        windows = len(seg) - queries.shape[1] + 1
        if windows <= 0:
            continue
        tested += windows
        # Bound device memory independent of the query count.
        batch = max(1, min(16, 4194304 // max(block, queries.shape[1])))
        for start in range(0, len(queries), batch):
            subset = queries[start : start + batch]
            chunks = (
                _numpy_blocks(seg, subset, block)
                if device == "cpu"
                else _tensor_blocks(seg, subset, device, block)
            )
            for pos, rows in chunks:
                for j, items in enumerate(rows, start):
                    kept[j].extend(
                        (s, float(seg[pos + k, 0] - centers[0])) for s, k in items if s > 0
                    )
    out = []
    for peaks in kept:
        ranked = []
        for score, stamp in sorted(peaks, reverse=True):
            if not ranked or abs(stamp - ranked[0][1]) > WINDOW:
                ranked.append((score, stamp))
            if len(ranked) == 2:
                break
        out.append(ranked)
    return out, tested


def search(segments, centers, query, device="cpu"):
    ranks, tested = search_many(segments, centers, [query], device)
    return ranks[0], tested
