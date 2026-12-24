"""Bounded subprocess behavior and local decoder admission, without network access."""

import sys
from pathlib import Path

import numpy as np
import pytest

from traceclock import media
from traceclock.scan import streams


def _python(script):
    return [sys.executable, "-I", "-c", script]


def test_drain_both_pipes_and_check_boundary():
    cmd = _python(
        "import sys; sys.stderr.buffer.write(b'x'*200000); sys.stdout.buffer.write(b'y'*131072)"
    )
    status, out, err = media._bounded(cmd, timeout=10, output_limit=131072)
    assert status == 0
    assert err == b"x" * 200000 and out == b"y" * 131072


@pytest.mark.parametrize(("fd", "cause"), [(1, "output"), (2, "diagnostics")])
def test_reap_decoder_on_pipe_limit(monkeypatch, fd, cause):
    launched = []
    original = media.subprocess.Popen

    def recording(*args, **kwargs):
        launched.append(original(*args, **kwargs))
        return launched[-1]

    monkeypatch.setattr(media.subprocess, "Popen", recording)
    cmd = _python(
        f"import os, time\nfor _ in range(300): os.write({fd}, b'x'*8192)\ntime.sleep(20)"
    )
    with pytest.raises(ValueError, match=cause):
        media._bounded(cmd, timeout=5, output_limit=8192)
    assert launched[0].returncode is not None
    assert launched[0].stdout.closed and launched[0].stderr.closed


@pytest.mark.parametrize("close_pipes", [True, False])
def test_reap_stalled_decoder(close_pipes):
    close = "os.close(1); os.close(2);" if close_pipes else ""
    cmd = _python(f"import os,time; {close} time.sleep(20)")
    with pytest.raises(ValueError, match="time limit"):
        media._bounded(cmd, timeout=0.25, output_limit=32)


def test_stream_parser_and_local_denylist(monkeypatch):
    def fake(cmd, *, timeout, output_limit):
        assert cmd[cmd.index("-protocol_whitelist") + 1] == "file"
        formats = set(cmd[cmd.index("-format_whitelist") + 1].split(","))
        assert not {"concat", "hls", "dash", "image2"} & formats
        assert {"matroska", "mov", "avi", "wav", "ogg"} <= formats
        assert "-nostdin" in cmd and timeout == 12 and output_limit == 0
        return (
            1,
            b"",
            (
                b"  Stream #0:0[0x1](eng): Audio: aac\n"
                b"  Stream #0:1: Video: mjpeg (attached pic)\n"
                b"  Stream #0:2: Subtitle: english\n"
            ),
        )

    monkeypatch.setenv("TRACECLOCK_PROBE_TIMEOUT_S", "12")
    monkeypatch.setattr(media, "_bounded", fake)
    assert media.probe(__file__) == {"audio"}
    with pytest.raises(ValueError, match="video stream"):
        media.video_file(__file__)


@pytest.mark.parametrize("suffix", [".ffconcat", ".mp4"])
def test_reject_playlist_by_content(tmp_path, suffix):
    path = tmp_path / f"edit{suffix}"
    path.write_text("ffconcat version 1.0\nfile 'absent.mov'\n")
    assert not streams(path)
    with pytest.raises(ValueError, match="No decodable audio"):
        media.audio(path)
    with pytest.raises(ValueError, match="standalone"):
        media.video_file(path)


def test_regular_files_only(tmp_path):
    for fn in (streams, media.audio, media.video_file):
        with pytest.raises(ValueError, match="regular local"):
            fn(tmp_path)
    with pytest.raises(FileNotFoundError):
        media.audio(tmp_path / "absent")


@pytest.mark.parametrize("rate", [True, -1, 0, 4.5, 192001])
def test_invalid_rate(rate):
    with pytest.raises(ValueError, match="sample rate"):
        media.audio(__file__, rate)


def test_decode_limits_and_memory(monkeypatch):
    raw = bytearray(np.array([0.0, 0.25, -0.5], dtype="<f4"))

    def fake(cmd, *, timeout, output_limit):
        assert timeout == 7 and output_limit == 2 * 1024**2
        assert "-xerror" in cmd
        assert cmd[cmd.index("-i") + 1] == str(Path(__file__).resolve())
        return 0, raw, b""

    monkeypatch.setenv("TRACECLOCK_MAX_AUDIO_MIB", "2")
    monkeypatch.setenv("TRACECLOCK_DECODE_TIMEOUT_S", "7")
    monkeypatch.setattr(media, "_bounded", fake)
    samples = media.audio(__file__)
    np.testing.assert_array_equal(samples, [0.0, 0.25, -0.5])
    assert np.shares_memory(samples, np.frombuffer(raw, dtype="<f4"))


@pytest.mark.parametrize(
    ("status", "raw", "message"),
    [
        (0, b"", "No decodable"),
        (0, bytes(7), "No decodable"),
        (1, bytes(8), "No decodable"),
        (0, np.array([np.inf], dtype="<f4").tobytes(), "non-finite"),
    ],
)
def test_no_partial_or_corrupt_output(monkeypatch, status, raw, message):
    monkeypatch.setattr(media, "_bounded", lambda *a, **kw: (status, raw, b""))
    with pytest.raises(ValueError, match=message):
        media.audio(__file__)


@pytest.mark.parametrize("limit", ["0", "nan", "-5", "16385", "1e3"])
def test_invalid_resource_configuration(monkeypatch, limit):
    monkeypatch.setenv("TRACECLOCK_MAX_AUDIO_MIB", limit)
    with pytest.raises(ValueError, match="TRACECLOCK_MAX_AUDIO_MIB"):
        media.audio(__file__)
