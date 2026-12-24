import json

import numpy as np

from traceclock import run_case
from traceclock.core import iso, rows, write_csv


def test_build_grid_and_use_it(tmp_path):
    rng = np.random.default_rng(3)
    target = 60 + rng.normal(0, 0.04, 240)
    for name in ["first", "second"]:
        data = target + rng.normal(0, 0.001, len(target))
        if name == "second":
            data[120:] = rng.permutation(data[120:])
        write_csv(
            tmp_path / (name + ".csv"), ["timestamp", "frequency"], zip(map(iso, range(240)), data)
        )
    write_csv(tmp_path / "clip.csv", ["seconds", "frequency"], enumerate(target[20:100]))
    src = tmp_path / "case.json"
    src.write_text(
        json.dumps(
            {
                "analyses": [
                    dict(
                        id="historical",
                        method="archive",
                        input="first.csv",
                        options=dict(nominal=60, references=["second.csv"]),
                    ),
                    dict(
                        method="sync",
                        input="clip.csv",
                        options=dict(reference="@historical/grid.csv"),
                    ),
                ]
            }
        )
    )
    result = run_case(src, tmp_path / "out")
    assert len(rows(tmp_path / "out/historical/grid.csv")) == 120
    assert result["timeline"][0]["clocks"][0]["time"] == iso(20)
    (tmp_path / "second.csv").write_bytes((tmp_path / "first.csv").read_bytes())
    r = run_case(src, tmp_path / "other")
    assert r["results"][0]["status"] == "inconclusive"
    assert "grid.csv" not in r["results"][0]["artifacts"]
