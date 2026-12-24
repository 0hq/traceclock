"""Bounded reads from local, self-contained media via imageio-ffmpeg."""

import os
import re
import subprocess
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
from time import monotonic

import imageio_ffmpeg
import numpy as np

# Input protocols alone do not prevent a local playlist loading other files.
# Keep single-file demuxers only. In particular, omit concat, HLS, DASH and image2.
_FORMATS = (
    "aac,ac3,aiff,amr,ape,apng,asf,au,avi,caf,dts,dv,eac3,flac,flv,gif,h264,hevc,"
    "ivf,m4v,matroska,webm,mjpeg,mov,mp4,m4a,3gp,3g2,mj2,mp3,mpeg,mpegts,mxf,"
    "nut,ogg,opus,rm,sox,tta,voc,w64,wav,wv,yuv4mpegpipe"
)
_STREAM = re.compile(r"^\s*Stream #0:\d+(?:\[[^]]+\])?(?:\([^)]+\))?: (Audio|Video):")
_MIB = 1 << 20


def _limit(name, default, maximum):
    raw = os.environ.get(name, str(default))
    if not re.fullmatch(r"[0-9]{1,8}", raw) or not 1 <= int(raw) <= maximum:
        raise ValueError(f"{name} must be an integer between 1 and {maximum}")
    return int(raw)


def local_file(path):
    file = Path(path).resolve(strict=True)
    if not file.is_file() or "\n" in str(file) or "\r" in str(file):
        raise ValueError("Expected a regular local media file")
    return file


def _input(file):
    return [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        _FORMATS,
        "-max_streams",
        "64",
        "-threads",
        "2",
        "-i",
        str(file),
    ]


def _read(stream, limit, label):
    buf = bytearray()
    while chunk := stream.read1(65536):
        if len(buf) + len(chunk) > limit:
            raise ValueError(f"FFmpeg {label} exceeded {limit} bytes")
        buf.extend(chunk)
    return buf


def _bounded(cmd, *, timeout, output_limit):
    # Drain both pipes concurrently. A stalled decoder, oversized stream or
    # interrupted read must stop the child before waiting for reader shutdown.
    with (
        subprocess.Popen(
            cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ) as proc,
        ThreadPoolExecutor(max_workers=2) as readers,
    ):
        try:
            deadline = monotonic() + timeout
            out = readers.submit(_read, proc.stdout, output_limit, "output")
            err = readers.submit(_read, proc.stderr, _MIB, "diagnostics")
            done, pending = wait([out, err], timeout=timeout, return_when=FIRST_EXCEPTION)
            for future in done:
                future.result()
            if pending:
                raise subprocess.TimeoutExpired(cmd, timeout)
            status = proc.wait(timeout=max(0, deadline - monotonic()))
            return status, out.result(), err.result()
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"FFmpeg exceeded the {timeout:g} second time limit") from exc
        finally:
            if proc.poll() is None:
                proc.kill()


def probe(path):
    file = local_file(path)
    timeout = _limit("TRACECLOCK_PROBE_TIMEOUT_S", 30, 3600)
    # With no output specified FFmpeg prints stream labels and exits nonzero.
    _, _, desc = _bounded(_input(file), timeout=timeout, output_limit=0)
    return {
        m.group(1).lower()
        for line in desc.decode(errors="replace").splitlines()
        if "attached pic" not in line and (m := _STREAM.match(line))
    }


def video_file(path):
    file = local_file(path)
    if "video" not in probe(file):
        raise ValueError("Expected a supported standalone video with a video stream")
    return file


def audio(path, rate=8000):
    file = local_file(path)
    if isinstance(rate, bool) or not isinstance(rate, (int, np.integer)) or not 1 <= rate <= 192000:
        raise ValueError("Expected a sample rate in whole Hz from 1 to 192000")
    size = _limit("TRACECLOCK_MAX_AUDIO_MIB", 256, 16384) * _MIB
    timeout = _limit("TRACECLOCK_DECODE_TIMEOUT_S", 300, 86400)
    cmd = _input(file)
    cmd[1:1] = ["-v", "error", "-xerror"]
    cmd.extend(["-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-f", "f32le", "pipe:1"])
    status, raw, _ = _bounded(cmd, timeout=timeout, output_limit=size)
    if status or not raw or len(raw) % 4:
        raise ValueError(
            "No decodable audio. Check the recording for damage or unsupported format."
        )
    # The bytearray backs a writable view, avoiding a second recording-sized copy.
    samples = np.frombuffer(raw, dtype="<f4")
    for start in range(0, len(samples), _MIB):
        if not np.isfinite(samples[start : start + _MIB]).all():
            raise ValueError("Audio contains non-finite samples")
    return samples
