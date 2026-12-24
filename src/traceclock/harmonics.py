"""Reference-blind evidence pooling across six harmonics of a grid frequency."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .track import WINDOW, _narrowband

_HZ = 2000
_HARMONICS = range(1, 7)
_STEP = 0.002
_AXIS = np.arange(-90, 91) * _STEP
_SIZE = _HZ * WINDOW
_FFT = 4 * _SIZE
_DF = _HZ / _FFT
_RADIUS = int(3.5 / _DF)
_BINS = np.arange(-_RADIUS, _RADIUS + 1)
_BLOCK = 1024
_CONTEXT = 48


def _support(amp, h):
    """Interpolate log amplitudes onto a single grid of fundamental frequencies."""
    db = 20 * np.log10(np.maximum(amp, 1e-15))
    off_carrier = np.abs(_BINS * _DF) > 0.25 * h + 0.5
    db -= np.median(db[:, off_carrier], axis=1, keepdims=True)
    positions = _RADIUS + _AXIS * h / _DF
    k = np.rint(positions).astype(int)
    u = positions - k
    left, center, right = db[:, k - 1], db[:, k], db[:, k + 1]
    return center + 0.5 * u * ((right - left) + u * (left + right - 2 * center))


def _trace(blocks, nominal):
    pooled = np.zeros((len(blocks), len(_AXIS)))
    strongest = np.full_like(pooled, -np.inf)
    for h in _HARMONICS:
        cursor = 0
        for amp in _narrowband(blocks, nominal * h, _HZ, _BINS, _FFT):
            section = slice(cursor, cursor + len(amp))
            support = _support(amp, h)
            strongest[section] = np.maximum(strongest[section], support)
            # A loud interfering tone can contribute only a bounded vote.
            # Subtract the excess uniformly, retaining sub-bin peak curvature.
            floor = np.maximum(5, support.max(axis=1, keepdims=True) - 22)
            pooled[section] += np.maximum(support - floor, 0) ** 1.35
            cursor += len(amp)

    # Propagate local support forward and backward with an 8 mHz Gaussian
    # kernel. Bound the influence of accumulated support on each new frame.
    ridge = pooled.copy()
    for order in (slice(None), slice(None, None, -1)):
        history = np.zeros(len(_AXIS))
        for score, row in zip(pooled[order], ridge[order], strict=True):
            row += history
            history = gaussian_filter1d(history + score, 4)
            history = np.maximum(history - history.max(), -32)
    best = ridge.argmax(axis=1)
    level = strongest[np.arange(len(best)), best]
    frequency = nominal + _AXIS[best]
    # Never turn interpolation across a dropout into an observation.
    frequency[(level < 9) | (best == 0) | (best == len(_AXIS) - 1)] = np.nan
    return frequency, level


def track_bank(samples, nominal):
    """Use the same 2 kHz audio stream, centers and missing-value contract as track."""
    if len(samples) < _SIZE:
        return (np.empty(0), np.empty(0), np.empty(0))
    blocks = np.lib.stride_tricks.sliding_window_view(samples, _SIZE)[::_HZ]
    frequency = np.empty(len(blocks))
    level = np.empty(len(blocks))
    for i in range(0, len(blocks), _BLOCK):
        stop = min(i + _BLOCK, len(blocks))
        start = max(0, i - _CONTEXT)
        y, snr = _trace(blocks[start : stop + _CONTEXT], nominal)
        core = slice(i - start, stop - start)
        frequency[i:stop], level[i:stop] = y[core], snr[core]
    return np.arange(len(blocks)) + WINDOW // 2, frequency, level
