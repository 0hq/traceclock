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

            count = match(args.paths, args.grid, args.nominal, args.device, args.output)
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
        report = run_case(src, output)
        for row in report["results"]:
            print(f"{row['id']:<24} {row['status']:<13} {row['summary']}")
        print((output / "index.html").resolve())
        return int(any(r["status"] == "error" for r in report["results"]))
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as e:
        print(f"traceclock: {e}", file=sys.stderr)
        return 2
