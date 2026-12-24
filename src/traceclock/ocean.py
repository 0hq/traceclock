"""Explicit downloads of station data for local environmental comparisons."""

import csv
import io
import json
import math
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .core import write_csv

_IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
_NOAA = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
_WEATHER = ["cloud_oktas", "base_ft", "visibility_mi", "temp_f", "wind_kt", "wind_deg", "precip_in"]
_COVER = {"SKC": 0, "CLR": 0, "FEW": 1.5, "SCT": 3.5, "BKN": 6, "OVC": 8}
_LAYER = re.compile(r"\b(FEW|SCT|BKN|OVC|SKC|CLR)([0-9]{3}|///)?(?:CB|TCU)?\b")


def _download(url):
    req = Request(url, headers={"User-Agent": "Traceclock/0.1 historical station data"})
    limit = 32 * 1024 * 1024
    with urlopen(req, timeout=45) as response:
        body = response.read(limit + 1)
    if len(body) > limit:
        raise ValueError("Archive response over 32 MiB. Use a shorter date range.")
    return body.decode("utf-8-sig")


def _dates(start, end):
    first = date.fromisoformat(start)
    last = date.fromisoformat(end)
    if last < first or (last - first).days > 365:
        raise ValueError("Request 1 to 366 days, inclusive")
    return first, last


def _time(value):
    # The request fixes both services' response clocks to UTC.
    t = datetime.fromisoformat(value)
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).astimezone(UTC)


def _number(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _clouds(row):
    cover = []
    bases = []
    for i in range(1, 5):
        code = (row.get(f"skyc{i}") or "").strip()
        if code in _COVER:
            cover.append(_COVER[code])
            base = _number(row.get(f"skyl{i}"))
            if base is not None and _COVER[code]:
                bases.append(base)
    # Older reports can have no parsed sky fields at all. Remarks can
    # describe sky elsewhere, so consider only the main observation.
    main = (row.get("metar") or "").split("RMK", 1)[0]
    for code, height in _LAYER.findall(main):
        cover.append(_COVER[code])
        if height.isdigit() and _COVER[code]:
            bases.append(int(height) * 100)
    return max(cover, default=None), min(bases, default=None)


def _save(out, columns, values, first, last):
    entries = [
        [t.strftime("%Y-%m-%dT%H:%M:%SZ"), *record]
        for t, record in sorted(values.items())
        if first <= t.date() <= last and any(x is not None for x in record)
    ]
    if not entries:
        raise ValueError("No usable station data in the requested UTC interval")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, ["timestamp", *columns], entries)


def fetch_weather(station: str, start: str, end: str, out: Path) -> str:
    """Download archival IEM reports, returning the source URL."""
    station = station.strip().upper()
    if not re.fullmatch("[A-Z0-9]{3,4}", station):
        raise ValueError("Use an IEM station ID of three or four alphanumeric characters")
    first, last = _dates(start, end)
    stop = last + timedelta(days=1)
    params = {
        "station": station,
        "data": "all",
        "year1": first.year,
        "month1": first.month,
        "day1": first.day,
        "year2": stop.year,
        "month2": stop.month,
        "day2": stop.day,
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "missing": "M",
        "trace": "T",
        "report_type": [1, 2],
    }
    url = _IEM + "?" + urlencode(params, doseq=True)
    records = csv.DictReader(io.StringIO(_download(url)))
    if not {"station", "valid"}.issubset(records.fieldnames or []):
        raise ValueError("IEM did not return a station CSV. Check station and dates.")
    values = {}
    for row in records:
        # IEM may shorten a US four-letter ICAO identifier in the response.
        if row["station"] not in {
            station,
            station[1:] if len(station) == 4 and station.startswith("K") else station,
        }:
            continue
        t = _time(row["valid"])
        fields = [_number(row.get(k)) for k in ("vsby", "tmpf", "sknt", "drct", "p01i")]
        # Some digitized reports merge mixed fractions, for example
        # "21/2SM". Do not trust an automated conversion to 10.5 miles.
        main = (row.get("metar") or "").split("RMK", 1)[0]
        if re.search(r"\b\d{2,}/\dSM\b", main):
            fields[0] = None
        data = [*_clouds(row), *fields]
        # Retain one intact report per instant, preferring the most complete.
        if t not in values or data.count(None) <= values[t].count(None):
            values[t] = data
    _save(out, _WEATHER, values, first, last)
    return url


def fetch_tide(station: str, start: str, end: str, out: Path) -> str:
    """Download 6-minute NOAA harmonic tide predictions in metres above MLLW."""
    station = station.strip()
    if not re.fullmatch("[0-9]{7}", station):
        raise ValueError("Use a seven-digit NOAA harmonic station ID")
    first, last = _dates(start, end)
    params = {
        "product": "predictions",
        "application": "traceclock",
        "begin_date": first.strftime("%Y%m%d"),
        "end_date": last.strftime("%Y%m%d"),
        "datum": "MLLW",
        "station": station,
        "time_zone": "gmt",
        "units": "metric",
        "interval": "6",
        "format": "json",
    }
    url = _NOAA + "?" + urlencode(params)
    response = json.loads(_download(url))
    if "error" in response:
        raise ValueError(f"NOAA CO-OPS: {str(response['error'])[:300]}")
    values = {_time(row["t"]): [_number(row.get("v"))] for row in response.get("predictions", [])}
    _save(out, ["tide_m"], values, first, last)
    return url
