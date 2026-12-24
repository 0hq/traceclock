"""Traceclock command line."""

import argparse
import sys
from pathlib import Path

from . import __version__


def parser():
    p = argparse.ArgumentParser(
        prog="traceclock", description="Investigate local media with independent historical clocks."
    )
    p.add_argument("--version", action="version", version=__version__)
    actions = p.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="analyze a local JSON case")
    run.add_argument("case", type=Path)
    run.add_argument(
        "-o", "--output", type=Path, required=True, help="new or empty report directory"
    )
    scan = actions.add_parser("scan", help="inspect a local file and create a starter case")
    scan.add_argument("media", type=Path)
    scan.add_argument("-o", "--output", type=Path, required=True)
    scan.add_argument("--nominal", type=int, choices=[50, 60])
    scan.add_argument("--grid", type=Path, help="one-second ENF CSV or compiled .npy")
    scan.add_argument(
        "--device", default="cpu", help="ENF search backend: cpu, torch-cpu or cuda[:index]"
    )
    compile_cmd = actions.add_parser(
        "compile-grid", help="compile ordered reference intervals for memory-mapped reuse"
    )
    compile_cmd.add_argument("paths", type=Path, nargs="+")
    compile_cmd.add_argument("--nominal", type=int, choices=[50, 60], required=True)
    compile_cmd.add_argument("-o", "--output", type=Path, required=True)
    batch = actions.add_parser(
        "match-grid", help="search multiple exported ENF traces against one archive"
    )
    batch.add_argument("paths", type=Path, nargs="+")
    batch.add_argument("-o", "--output", type=Path, required=True)
    bench = actions.add_parser("benchmark", help="check planted peaks and time the ENF backend")
    for cmd in (batch, bench):
        cmd.add_argument("--grid", type=Path, required=cmd is batch)
        cmd.add_argument("--nominal", type=int, choices=[50, 60], default=50, required=cmd is batch)
        cmd.add_argument("--device", default="cpu", help="cpu, torch-cpu or cuda[:index]")
    bench.add_argument(
        "--require-b300", action="store_true", help="fail unless running on NVIDIA B300"
    )
    bench.add_argument("--queries", type=int, default=8)
    bench.add_argument("--width", type=int, default=115)
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("-o", "--output", type=Path)

    for cmd in (run, scan):
        cmd.add_argument(
            "--strict",
            action="store_true",
            help="exit 3 on unresolved evidence or conflicting clocks",
        )
    for cmd in (batch, scan):
        cmd.add_argument("--calibration", type=Path, help="archive-specific negative controls")
        cmd.add_argument(
            "--review-noisy",
            action="store_true",
            help="recheck inconclusive ENF traces for review only, requires --calibration",
        )
    scan.add_argument(
        "--harmonic-bank",
        action="store_true",
        help="pool six grid harmonics in the audio stream (experimental)",
    )
    gallery = actions.add_parser(
        "index-gallery", help="precompute local DINOv2 gallery descriptors"
    )
    gallery.add_argument("gallery", type=Path)
    gallery.add_argument("--model-dir", type=Path, required=True)
    gallery.add_argument("--device", default="cpu")
    gallery.add_argument("--batch-size", type=int, default=8)
    gallery.add_argument("-o", "--output", type=Path, required=True)
    scan.add_argument("--embedding-cache", type=Path, help="verified index from index-gallery")
    scan.add_argument("--landmark-model", type=Path, help="local verified DINOv2 directory")
    scan.add_argument("--ocr-model", type=Path, help="local verified PP-OCRv5 directory")
    scan.add_argument("--sounds-model", type=Path, help="local verified AudioSet AST directory")
    scan.add_argument(
        "--model-device", default="cpu", help="landmark and sound inference on cpu or cuda[:index]"
    )
    scan.add_argument(
        "--aircraft", action="store_true", help="use the aircraft sound review preset"
    )
    validate = actions.add_parser(
        "validate", help="check case settings, references and pinned model directories"
    )
    validate.add_argument("case", type=Path)
    verify = actions.add_parser(
        "verify", help="check all report files and optionally original evidence"
    )
    verify.add_argument("report", type=Path)
    verify.add_argument(
        "--case", type=Path, help="trusted original case, for checking source files"
    )
    verify.add_argument("--expected", help="independent SHA-256 of manifest.json")
    from .models import MODELS

    models = actions.add_parser("models", help="manage pinned model files").add_subparsers(
        dest="operation", required=True
    )
    models.add_parser("list")
    fetch_model = models.add_parser("fetch")
    fetch_model.add_argument("name", choices=MODELS)
    fetch_model.add_argument("-o", "--output", type=Path, required=True)
    check = models.add_parser("verify")
    check.add_argument("name", choices=MODELS)
    check.add_argument("output", type=Path)
    cfg = actions.add_parser("calibrate-grid", help="measure peaks from an unrelated grid period")
    cfg.add_argument("--grid", type=Path, required=True)
    cfg.add_argument("--controls", type=Path, required=True)
    cfg.add_argument("--nominal", type=int, choices=(50, 60), required=True)
    cfg.add_argument("--count", type=int, default=256)
    cfg.add_argument("--width", type=int, default=115)
    cfg.add_argument("--device", default="cpu")
    cfg.add_argument("-o", "--output", type=Path, required=True)
    scan.add_argument("--gallery", type=Path, help="directory of reference photos")
    scan.add_argument(
        "--reference-audio", type=Path, help="longer recording containing the same sound"
    )
    scan.add_argument("--start", help="known ISO start of reference audio")
    demo = actions.add_parser("demo", help="create and analyze an offline synthetic case")
    demo.add_argument("-o", "--output", type=Path, default=Path("traceclock-demo"))
    actions.add_parser("methods", help="show available analyzers")
    get = actions.add_parser("fetch", help="download a public reference dataset").add_subparsers(
        dest="source", required=True
    )
    for src, desc in [
        ("neso", "Great Britain one-second grid CSV"),
        ("weather", "IEM airport observations"),
        ("tide", "NOAA six-minute tide predictions"),
    ]:
        sub = get.add_parser(src, help=desc)
        if src == "neso":
            sub.add_argument("--month", required=True, metavar="YYYY-MM")
        else:
            sub.add_argument("--station", required=True)
            for name in ["start", "end"]:
                sub.add_argument("--" + name, required=True, metavar="YYYY-MM-DD")
        sub.add_argument("-o", "--output", type=Path, required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.action == "validate":
            from .preflight import validate

            issues = validate(args.case)
            if issues:
                for problem in issues:
                    print(problem, file=sys.stderr)
                return 2
            print("Preflight passed. Media content and hardware have not been tested.")
            return 0
        if args.action == "verify":
            from .integrity import verify

            print("Verified manifest SHA-256", verify(args.report, args.case, args.expected))
            return 0
        if args.action == "index-gallery":
            import json

            from .landmark_model import index_gallery

            info = index_gallery(
                args.gallery,
                args.model_dir,
                args.output,
                device=args.device,
                batch_size=args.batch_size,
            )
            print(json.dumps(info, allow_nan=False, indent=2))
            return 0
        if args.action == "models":
            from .models import MODELS, install, verify

            if args.operation == "list":
                for name, assets in MODELS.items():
                    print(name, sum(a.size for a in assets.values()), "bytes")
                    for asset in assets.values():
                        print(" ", asset.sha256, asset.url)
                return 0
            if args.operation == "fetch":
                install(args.name, args.output)
            verify(args.name, args.output)
            print(f"Verified {args.name} in {args.output}")
            return 0
        if args.action == "calibrate-grid":
            import json

            from .calibration import build

            if args.output.exists():
                raise ValueError("Choose a new calibration file")
            cfg = build(
                args.grid, args.controls, args.nominal, args.width, args.count, device=args.device
            )
            with args.output.open("x", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2, allow_nan=False)
            print(f"{cfg['count']} control peaks saved to {args.output}")
            return 0
        if args.action == "benchmark":
            from .bench import run

            return run(args)
        if args.action == "compile-grid":
            from .grid import compile_grid

            count = compile_grid(args.paths, args.nominal, args.output)
            print(f"{count:,} validated observations saved to {args.output}")
            return 0
        if args.action == "match-grid":
            from .grid import match

            count = match(
                args.paths,
                args.grid,
                args.nominal,
                args.device,
                args.output,
                args.calibration,
                args.review_noisy,
            )
            print(f"{count} of {len(args.paths)} traces matched. See {args.output}")
            return 0
        if args.action == "fetch":
            from .fetch import fetch
            from .runner import digest

            url = fetch(args)
            print(f"{args.output}  SHA-256 {digest(args.output)}\nSource: {url}")
            return 0
        from .runner import METHODS, run_case

        if args.action == "methods":
            print("\n".join(METHODS))
            return 0
        if args.action == "demo":
            from .demo import create

            src = create(args.output)
            output = args.output / "report"
        elif args.action == "scan":
            from .scan import scan

            src = scan(args)
            output = args.output / "report"
        else:
            src = args.case
            output = args.output
        if getattr(args, "strict", False):
            from .preflight import validate

            issues = validate(src)
            if issues:
                raise ValueError("Preflight failed. " + " | ".join(issues))
        report = run_case(src, output)
        for row in report["results"]:
            print(f"{row['id']:<24} {row['status']:<13} {row['summary']}")
        print((output / "index.html").resolve())
        from .runner import digest

        print("Manifest SHA-256", digest(output / "manifest.json"))
        if any(r["status"] == "error" for r in report["results"]):
            return 1
        if getattr(args, "strict", False) and (
            any(r["status"] == "inconclusive" for r in report["results"])
            or any(t["state"] == "conflict" for t in report["timeline"])
        ):
            return 3
        return 0
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, OverflowError) as e:
        print(f"traceclock: {e}", file=sys.stderr)
        return 2
