import json

import cv2
import numpy as np

from traceclock.cloud import run
from traceclock.context import environment, sky
from traceclock.core import iso, write_csv


def test_cloud(tmp_path):
    ref = tmp_path / "gallery"
    ref.mkdir()
    a = np.random.default_rng(0).integers(0, 2, (100, 100), dtype=np.uint8) * 255
    cv2.imwrite(str(ref / "a.png"), a)
    y, x = np.indices((100, 100))
    xx = (50 + (x - 49.5) / 50 * 30).astype(int)
    yy = (50 - (y - 49.5) / 50 * 30).astype(int)
    cv2.imwrite(str(tmp_path / "sky.png"), a[yy, xx])
    d = 1000 / 111320 * 50 / 30
    write_csv(
        ref / "frames.csv",
        ["filename", "west", "south", "east", "north", "timestamp"],
        [["a.png", -d, -d, d, d, iso(500)]],
    )
    report = run(
        tmp_path / "sky.png",
        dict(
            reference=ref, lat=0, lon=0, heading_deg=0, pitch_deg=90, hfov_deg=90, heights_m=[1000]
        ),
        tmp_path,
    )
    assert report["candidates"][0]["score"] > 0.98


def test_environment(tmp_path):
    ref = tmp_path / "env.csv"
    write_csv(
        ref,
        ["timestamp", "level"],
        [[iso(0), 1], [iso(100), 3], [iso(200), None], [iso(300), 2.01]],
    )
    r = environment(
        ref,
        dict(
            observations=[{"field": "level", "value": 2, "sigma": 1}],
            times=[iso(50), iso(200), iso(300)],
            max_gap_s=100,
        ),
        tmp_path,
    )
    assert [c["time"] for c in r["candidates"]] == [iso(50), iso(300)]
    assert r["details"]["covered"] == 2


def test_shadow(tmp_path):
    obs = tmp_path / "sky.json"
    obs.write_text(
        json.dumps(
            {
                "observations": [
                    {"shadow_bearing_deg": 0, "height_m": 1, "shadow_m": 1, "sigma_deg": 3}
                ]
            }
        )
    )
    r = sky(
        obs,
        dict(lat=45, lon=0, start="2020-03-20T10:00:00Z", end="2020-03-20T14:00:00Z", step_s=60),
        tmp_path,
    )
    assert r["candidates"][0]["time"].startswith("2020-03-20T12:0")
    assert r["candidates"][0]["score"] > 0.95
