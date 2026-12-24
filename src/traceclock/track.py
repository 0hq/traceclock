"""Windowed narrowband harmonic estimation for electrical grid traces."""

import numpy as np
from scipy import fft

WINDOW = 6
_GROUP = 80
_TERMS = 12


def _narrowband(blocks, carrier, rate, bins, nfft):
    """Batched partial Fourier transform for the 2 kHz audio channel.

    Write n = group * 80 + r, demodulate the carrier exactly, and use the
    shifted Taylor expansion of the remaining phase across each 80-sample
    group. At ±3.5 Hz and 2000 samples/s, |phase| < 0.435 rad. The discarded
    remainder of exp(i*phase) is below 0.435**12/12! per input sample.
    The outer FFT is only 600 points instead of 48,000.
    """
    group_count = blocks.shape[-1] // _GROUP
    pos = np.arange(_GROUP)
    center = (_GROUP - 1) / 2
    orders = np.arange(_TERMS)
    phase = -2j * np.pi * carrier / rate
    within = np.exp(phase * pos[:, None]) * ((pos[:, None] - center) / _GROUP) ** orders
    rotations = np.exp(phase * _GROUP * np.arange(group_count))
    delta = -2j * np.pi * bins * _GROUP / nfft
    factorials = np.cumprod(np.maximum(orders, 1))
    kernel = (delta ** orders[:, None] / factorials[:, None]) * np.exp(delta * center / _GROUP)
    taper = np.hanning(blocks.shape[-1])
    for start in range(0, len(blocks), 16):
        subset = blocks[start : start + 16]
        centered = (subset - subset.mean(axis=1, keepdims=True)) * taper
        projected = centered.reshape(-1, group_count, _GROUP) @ within
        moments = projected.transpose(0, 2, 1) * rotations
        spectrum = fft.fft(moments, n=nfft // _GROUP, axis=-1)
        yield np.abs((spectrum[:, :, bins] * kernel).sum(axis=1))


def _full(values, centers, rate, size, alias, bins, nfft):
    """Native frame-rate and complex rolling-shutter traces have short windows."""
    mixer = np.hanning(size) * np.exp(-2j * np.pi * alias * np.arange(size) / rate)
    for center in centers:
        start = round((center - WINDOW // 2) * rate)
        block = values[start : start + size]
        if not np.iscomplexobj(values):
            block = block - block.mean()
        yield np.abs(np.fft.fft(block * mixer, n=nfft)[bins])[None, :]


def track(values, rate, nominal, harmonic):
    """Estimate a harmonic at one-second spacing with six-second Hann windows."""
    carrier = nominal * harmonic
    alias = (carrier + rate / 2) % rate - rate / 2
    span = harmonic * 0.25
    if not np.iscomplexobj(values) and min(abs(alias), rate / 2 - abs(alias)) <= span + 0.4:
        return None
    size = round(rate * WINDOW)
    centers = np.arange(WINDOW // 2, (len(values) - size) / rate + WINDOW // 2 + 1e-8)
    if not len(centers):
        return centers, np.empty(0), np.empty(0)
    nfft = 4 * size
    df = rate / nfft
    bins = np.arange(-int(3.5 / df), int(3.5 / df) + 1)
    search = np.flatnonzero(abs(bins * df) <= span + df)
    baseline = abs(bins * df) >= span + 0.5
    if rate == 2000 and not np.iscomplexobj(values):
        blocks = np.lib.stride_tricks.sliding_window_view(values, size)[::2000]
        spectra = _narrowband(blocks, alias, rate, bins, nfft)
    else:
        spectra = _full(values, centers, rate, size, alias, bins, nfft)
    freq = np.full(len(centers), np.nan)
    snr = np.empty(len(centers))
    start = 0
    for amp in spectra:
        end = start + len(amp)
        peak = search[amp[:, search].argmax(axis=1)]
        log_amp = np.log(np.maximum(amp, 1e-15))
        a, b, c = log_amp[np.arange(len(amp))[:, None], peak[:, None] + np.arange(-1, 2)].T
        denom = a - 2 * b + c
        delta = np.divide(0.5 * (a - c), denom, out=np.zeros_like(denom), where=denom < 0)
        offset = (bins[peak] + delta) * df
        level = 20 * (b - np.median(log_amp[:, baseline], axis=1)) / np.log(10)
        valid = (abs(offset) <= span) & (abs(delta) <= 0.5) & (level >= 14)
        freq[start:end] = np.where(valid, nominal + offset / harmonic, np.nan)
        snr[start:end] = level
        start = end
    return centers, freq, snr
