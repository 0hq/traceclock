"""Explicit user-initiated public data imports, separate from the offline runner."""

import io
import json
import re
import shutil
from datetime import date
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import ZipFile

from .ocean import fetch_tide, fetch_weather

CATALOG = "https://api.neso.energy/api/3/action/package_show?id=system-frequency-data"
LIMIT = 160 * 1024 * 1024


def _get(url, limit=LIMIT):
    with urlopen(url, timeout=90) as req:
        blob = req.read(limit + 1)
    if len(blob) > limit:
        raise ValueError("Oversized response")
    return blob


def fetch_neso(month, out):
    year, number = map(int, month.split("-"))
    date(year, number, 1)
    months = "january february march april may june july august september october november december".split()
    key = f"{months[number - 1]} {year}"
    catalog = json.loads(_get(CATALOG, 8 * 1024 * 1024))
    urls = [
        r["url"]
        for r in catalog["result"]["resources"]
        if r["name"].strip().lower().startswith(key) and r.get("url")
    ]
    if len(urls) != 1:
        raise ValueError("Expected exactly one monthly resource. Check NESO catalog coverage.")
    url = urls[0]
    if urlparse(url).scheme != "https" or urlparse(url).hostname not in (
        "api.neso.energy",
        "www.neso.energy",
    ):
        raise ValueError("Expected a NESO download URL")
    data = _get(url)
    if data.startswith(b"PK"):
        with ZipFile(io.BytesIO(data)) as z:
            names = [
                n for n in z.namelist() if n.lower().endswith(".csv") and not n.startswith("__")
            ]
            if len(names) != 1 or z.getinfo(names[0]).file_size > LIMIT:
                raise ValueError("Unexpected NESO archive layout")
            data = z.read(names[0])
    if not re.match(rb'(?:\xef\xbb\xbf)?"?dtm"?,\s*"?f"?\s*[\r\n]', data, re.I):
        raise ValueError("Unknown grid CSV format")
    out.write_bytes(data)
    return url


def fetch(args):
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise ValueError(f"Refusing to replace {out}")
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=out.parent) as folder:
        dest = type(out)(folder) / "raw.csv"
        if args.source == "neso":
            url = fetch_neso(args.month, dest)
        else:
            func = fetch_tide if args.source == "tide" else fetch_weather
            url = func(args.station, args.start, args.end, dest)
        with dest.open("rb") as f, out.open("xb") as target:
            shutil.copyfileobj(f, target)
        return url
