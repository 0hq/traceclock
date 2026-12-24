"""Create a portable starting plan for one local recording or photograph."""

import json
import os

from PIL import Image, UnidentifiedImageError

from .media import local_file, probe


def streams(path):
    path = local_file(path)
    try:
        with Image.open(path) as image:
            if not getattr(image, "is_animated", False):
                return {"image"}
    except UnidentifiedImageError:
        pass
    return probe(path)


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

    if args.calibration and not args.grid:
        raise ValueError("--calibration requires --grid")
    if args.harmonic_bank and "audio" not in kinds:
        raise ValueError("--harmonic-bank needs an audio stream")
    if args.embedding_cache and args.embedding_cache.is_symlink():
        raise ValueError("--embedding-cache must be an ordinary index file")
    if args.review_noisy and not args.calibration:
        raise ValueError("--review-noisy requires --calibration")
    if args.embedding_cache and not args.landmark_model:
        raise ValueError("--embedding-cache requires --landmark-model")
    if args.landmark_model and not args.gallery:
        raise ValueError("--landmark-model requires --gallery")
    if args.ocr_model and "image" not in kinds:
        raise ValueError("--ocr-model requires a still image")
    if args.aircraft and not args.sounds_model:
        raise ValueError("--aircraft requires --sounds-model")
    if args.sounds_model and "audio" not in kinds:
        raise ValueError("--sounds-model requires an audio stream")
    if args.model_device != "cpu" and not (args.landmark_model or args.sounds_model):
        raise ValueError("--model-device requires --landmark-model or --sounds-model")
    if "image" in kinds:
        step("camera", "metadata")
        if args.gallery:
            model_opts = (
                {"model_dir": relative(args.landmark_model), "device": args.model_device}
                if args.landmark_model
                else {}
            )
            if args.embedding_cache:
                model_opts["embedding_cache"] = relative(args.embedding_cache)
            step("scene", "landmark", reference=relative(args.gallery), **model_opts)
        if args.ocr_model:
            step("reading", "ocr", model_dir=relative(args.ocr_model))
    if args.sounds_model:
        preset = {"preset": "aircraft"} if args.aircraft else {}
        step(
            "sounds",
            "sounds",
            model_dir=relative(args.sounds_model),
            device=args.model_device,
            **preset,
        )
    for mode in ("audio", "video"):
        if mode in kinds:
            for hz in [args.nominal] if args.nominal else [50, 60]:
                opts = {"mode": mode, "nominal": hz, "device": args.device}
                if args.grid:
                    opts["reference"] = relative(args.grid)
                if args.calibration:
                    opts["calibration"] = relative(args.calibration)
                if args.harmonic_bank and mode == "audio":
                    opts["harmonic_bank"] = True
                if args.review_noisy:
                    opts["review_noisy"] = True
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
