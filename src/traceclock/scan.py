"""Create a portable starting plan for one local recording or photograph."""

import json
import os
import re
import subprocess

import imageio_ffmpeg
from PIL import Image, UnidentifiedImageError


def streams(path):
    try:
        with Image.open(path) as image:
            if not getattr(image, "is_animated", False):
                return {"image"}
    except UnidentifiedImageError:
        pass
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-protocol_whitelist",
        "file",
        "-i",
        str(path),
    ]
    probe = subprocess.run(cmd, capture_output=True, timeout=30)
    desc = probe.stderr.decode(errors="replace")
    return {
        m.group(1).lower()
        for line in desc.splitlines()
        if "attached pic" not in line and (m := re.match(r"^\s*Stream #.*?: (Audio|Video):", line))
    }


def scan(args):
    root = args.output.resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose a new or empty scan folder")
    path = args.media.resolve(strict=True)
    if not path.is_file():
        raise ValueError("Expected one local file")
    kinds = streams(path)

    def relative(file):
        return os.path.relpath(file.resolve(strict=True), root)

    src = relative(path)
    jobs = []

    def step(ident, method, **opts):
        jobs.append(dict(id=ident, method=method, input=src, options=opts))

    if "image" in kinds:
        step("camera", "metadata")
        if args.gallery:
            step("scene", "landmark", reference=relative(args.gallery))
    for mode in ("audio", "video"):
        if mode in kinds:
            for hz in [args.nominal] if args.nominal else [50, 60]:
                opts = {"mode": mode, "nominal": hz, "device": args.device}
                if args.grid:
                    opts["reference"] = relative(args.grid)
                step(f"{mode}-{hz}hz", "enf", **opts)
    if args.device != "cpu" and not args.grid:
        raise ValueError("Accelerated ENF search needs --grid")
    if args.grid and not args.nominal:
        raise ValueError("Specify --nominal 50 or 60 with --grid")
    if args.reference_audio:
        opts = {"reference": relative(args.reference_audio)}
        if args.start:
            opts["start"] = args.start
        step("sync", "sync", **opts)
    if args.gallery and "image" not in kinds:
        raise ValueError("--gallery needs a still image")
    if args.grid and "image" in kinds:
        raise ValueError("--grid needs a recording")
    if args.reference_audio and "audio" not in kinds:
        raise ValueError("--reference-audio needs an audio stream")
    if args.start and not args.reference_audio:
        raise ValueError("--start is for --reference-audio")
    if not jobs:
        raise ValueError("No supported media stream found")
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "case.json"
    dest.write_text(
        json.dumps({"title": path.name, "analyses": jobs}, indent=2) + "\n", encoding="utf-8"
    )
    return dest
