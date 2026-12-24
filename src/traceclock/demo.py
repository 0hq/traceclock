"""Generate a small deterministic case with an independent held-out answer."""

import json

import numpy as np

from .core import iso, parse_time, write_csv


def create(root):
    root.mkdir(exist_ok=True, parents=True)
    if any(root.iterdir()):
        raise ValueError("Choose a fresh demo folder")
    rng = np.random.default_rng(4242)
    t = parse_time("2020-03-23T20:00:00Z")
    track = rng.normal(size=900)
    write_csv(
        root / "station.csv", ["timestamp", "value"], ((iso(t + i), x) for i, x in enumerate(track))
    )
    write_csv(
        root / "trace.csv",
        ["seconds", "value"],
        enumerate(track[200:320] * 0.4 + rng.normal(0, 0.08, 120)),
    )
    events = [(4, "bell"), (31, "train"), (48, "bell"), (83, "train")]
    write_csv(root / "notes.csv", ["seconds", "label"], events)
    write_csv(
        root / "timetable.csv",
        ["timestamp", "label"],
        [(iso(t + 59), "bell"), (iso(t + 90), "train")]
        + [(iso(t + 200 + i), k) for i, k in events]
        + [(iso(t + 452), "train")],
    )
    write_csv(root / "control.csv", ["seconds", "value"], enumerate(rng.normal(size=120)))
    case = {
        "title": "Harbor archive · synthetic timing trial",
        "notes": "A 120-second instrument trace, a station log and four observed events. The final query is unrelated noise.",
        "analyses": [
            {
                "id": "instrument",
                "subject": "harbor clip",
                "method": "sync",
                "input": "trace.csv",
                "options": {"reference": "station.csv"},
            },
            {
                "id": "schedule",
                "subject": "harbor clip",
                "method": "events",
                "input": "notes.csv",
                "options": {"reference": "timetable.csv", "tolerance_s": 2},
            },
            {
                "id": "negative-control",
                "method": "sync",
                "input": "control.csv",
                "options": {"reference": "station.csv"},
            },
        ],
    }
    src = root / "case.json"
    src.write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
    return src
