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
    scan.add_argument("--grid", type=Path, help="one-second ENF reference CSV")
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
