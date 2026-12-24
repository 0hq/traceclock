"""Decode local media using the bundled FFmpeg or IMAGEIO_FFMPEG_EXE."""

import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np


def audio(path, rate=8000):
    file = Path(path).resolve(strict=True)
    if not file.is_file() or not 1 <= rate <= 192000:
        raise ValueError("Expected a local media file and a valid sample rate")
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-i",
        str(file),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(int(rate)),
        "-f",
        "f32le",
        "pipe:1",
    ]
    run = subprocess.run(cmd, capture_output=True, check=False)
    if run.returncode or not run.stdout:
        raise ValueError("No decodable audio: " + run.stderr.decode(errors="replace")[:300])
    samples = np.frombuffer(run.stdout, dtype="<f4").copy()
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains non-finite samples")
    return samples
