import csv
import json

import cv2 as cv
import numpy as np
import pytest

from traceclock.vision import run


def _write(path, image):
    assert cv.imwrite(str(path), image)
    return path


def _sample():
    image = np.full((320, 420, 3), 219, np.uint8)
    for row in range(11):
        cv.putText(
            image,
            f"TEST ROW {row:02}  {30000 - 117 * row}",
            (15, 28 + row * 26),
            cv.FONT_HERSHEY_SIMPLEX,
            0.77,
            (34, 35, 36),
            2,
        )
    return image


def test_document(tmp_path):
    base = _sample()
    shifted = cv.warpAffine(base, np.float32([[1, 0, 2], [0, 1, -3]]), (420, 320))
    anchor = _write(tmp_path / "a.png", base)
    b = _write(tmp_path / "b.png", shifted)
    c = _write(tmp_path / "c.png", np.zeros_like(base))
    out = tmp_path / "report"
    result = run(anchor, {"operation": "document", "images": [b, c], "reference": anchor}, out)
    json.dumps(result, allow_nan=False)
    assert result["details"]["used"] == 2
    assert result["details"]["layout_correlation"] > 0.98
    assert (out / "median.png").is_file()
    assert np.mean(cv.absdiff(base, cv.imread(str(out / "median.png")))) < 3


def test_doc_corners(tmp_path):
    base = _sample()
    quad = np.float32([[61, 15], [550, 44], [580, 456], [10, 430]])
    src = np.float32([[0, 0], [419, 0], [419, 319], [0, 319]])
    image = cv.warpPerspective(base, cv.getPerspectiveTransform(src, quad), (600, 470))
    anchor = _write(tmp_path / "a.png", image)
    out = tmp_path / "report"
    result = run(
        anchor,
        {"operation": "document", "corners": quad.tolist(), "size": [420, 320], "mirror": True},
        out,
    )
    assert result["status"] == "measured"
    assert np.mean(cv.absdiff(base[:, ::-1], cv.imread(str(out / "mirrored.png")))) < 8
    with pytest.raises(ValueError):
        run(anchor, {"operation": "document", "corners": [[0, 0]] * 4}, out)


def test_landmark(tmp_path):
    rng = np.random.default_rng(66)
    base = rng.integers(0, 256, (320, 420, 3), dtype=np.uint8)
    anchor = _write(tmp_path / "a.png", base)
    refs = tmp_path / "gallery"
    refs.mkdir()
    _write(refs / "public.png", base[32:-32, 10:-10])
    _write(refs / "other.png", _sample())
    (refs / "locations.csv").write_text("filename,lat,lon\npublic.png,1.0,2.0\n")
    options = {"operation": "landmark", "reference": refs}
    result = run(anchor, options, tmp_path / "report")
    assert result["status"] == "match"
    assert result["candidates"][0]["lat"] == 1
    json.dumps(result, allow_nan=False)
    _write(anchor, np.zeros_like(base))
    assert run(anchor, options, tmp_path / "negative")["status"] == "inconclusive"


def _video(tmp_path):
    file = tmp_path / "move.avi"
    writer = cv.VideoWriter(str(file), cv.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    assert writer.isOpened()
    for i in range(14):
        image = np.zeros((120, 160, 3), np.uint8)
        cv.rectangle(image, (33 + i * 2, 53), (47 + i * 2, 67), (255, 255, 255), -1)
        writer.write(image)
    writer.release()
    return file


def test_motion(tmp_path):
    file = _video(tmp_path)
    settings = {
        "operation": "motion",
        "start": "2000-01-01T00:00:00Z",
        "point": [44, 60],
        "first_frame": 2,
        "calibration_px": [[0, 0], [100, 0], [100, 100], [0, 100]],
        "calibration_m": [[0, 0], [10, 0], [10, 10], [0, 10]],
    }
    result = run(file, settings, tmp_path / "report")
    json.dumps(result, allow_nan=False)
    assert result["status"] == "measured"
    assert result["details"]["median_speed_m_s"] == pytest.approx(2, abs=0.1)
    with (tmp_path / "report" / "track.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    assert rows[0]["utc"] == "2000-01-01T00:00:00.200Z"
    assert float(rows[-1]["x_px"]) == pytest.approx(66, abs=0.3)


def test_frame_document(tmp_path):
    file = _video(tmp_path)
    settings = {"operation": "document", "frames": [0, 1, 2]}
    result = run(file, settings, tmp_path / "report")
    assert result["details"]["used"] == 3


def test_sensor(tmp_path):
    rng = np.random.default_rng(11)
    fixed = rng.normal(0, 2, (120, 160))

    def shot(fixed):
        return np.clip(130 + fixed + rng.normal(0, 1, (120, 160)), 0, 255).astype(np.uint8)

    anchor = _write(tmp_path / "a.png", shot(fixed))
    refs = tmp_path / "gallery"
    refs.mkdir()
    settings = {"operation": "sensor", "reference": refs}
    _write(refs / "duplicate.png", cv.imread(str(anchor)))
    assert run(anchor, settings, tmp_path / "report")["status"] == "inconclusive"
    for i in range(5):
        _write(refs / f"{i}.png", shot(fixed))
    result = run(anchor, settings, tmp_path / "report")
    json.dumps(result, allow_nan=False)
    assert result["details"]["references"] == 5
    assert result["details"]["correlation"] > 0.7
    _write(anchor, shot(0))
    check = run(anchor, settings, tmp_path / "report2")
    assert abs(check["details"]["correlation"]) < 0.10


def test_stabilize(tmp_path):
    file = tmp_path / "pan.avi"
    writer = cv.VideoWriter(str(file), cv.VideoWriter_fourcc(*"MJPG"), 10, (240, 160))
    assert writer.isOpened()
    controls = [[30, 30], [190, 30], [190, 130], [30, 130]]
    for i in range(16):
        frame = np.full((160, 240, 3), 45, np.uint8)
        for x, y in controls:
            cv.circle(frame, (x + i, y), 5, (245, 245, 245), -1)
        cv.circle(frame, (80 + 3 * i, 80), 6, (245, 245, 245), -1)
        writer.write(frame)
    writer.release()
    opts = {
        "operation": "motion",
        "point": [80, 80],
        "calibration_px": controls,
        "calibration_m": [[0, 0], [16, 0], [16, 10], [0, 10]],
        "stabilize_px": controls,
    }
    res = run(file, opts, tmp_path / "report")
    assert res["details"]["frames"] == 16
    assert res["details"]["median_speed_m_s"] == pytest.approx(2, abs=0.1)
    opts.pop("stabilize_px")
    raw = run(file, opts, tmp_path / "raw")
    assert raw["details"]["median_speed_m_s"] == pytest.approx(3, abs=0.1)
