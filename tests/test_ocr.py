"""Text evidence stays inspectable without a network or pretrained dependencies."""

import hashlib
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from traceclock import ocr


def test_ctc_blank_and_repeated_labels():
    labels = ["", "A", "B", " "]
    p = np.eye(4)[[1, 1, 0, 1, 3, 2, 0, 1]]
    text, score, weakest, chars = ocr._decode(p[None], labels)
    assert (text, score, weakest, chars) == ("AA BA", 1, 1, [1] * 5)
    assert ocr._decode(np.eye(4)[[0, 0]][None], labels) == ("", 0, 0, [])
    with pytest.raises(ValueError, match="dimensions"):
        ocr._decode(np.ones((1, 5, 3)), labels)
    with pytest.raises(ValueError, match="probability mass"):
        ocr._decode(np.full((1, 5, 4), 0.99), labels)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"min_score": 0},
        {"min_score": float("nan")},
        {"min_score": 1.01},
        {"long_side": 33},
        {"long_side": 4096},
        {"device": "cuda"},
    ],
)
def test_bad_ocr_options(options, tmp_path):
    with pytest.raises(ValueError):
        ocr.run(tmp_path / "missing.png", options, tmp_path)


def test_models_checked_before_inference(tmp_path):
    f = tmp_path / "input.png"
    Image.new("RGB", (80, 40), "white").save(f)
    d = tmp_path / "weights"
    d.mkdir()
    for name in ["det.onnx", "rec.onnx", "rec.yml"]:
        (d / name).write_bytes(b"unverified data")
    with pytest.raises(ValueError, match="model file"):
        ocr.run(f, {"model_dir": d}, tmp_path)


def test_ocr_withheld_text_and_crops(tmp_path, monkeypatch):
    page = np.arange(160 * 90 * 3, dtype=np.uint8).reshape(90, 160, 3)
    f = tmp_path / "input.png"
    assert cv.imwrite(str(f), page)
    monkeypatch.setattr(ocr, "_load", lambda directory: (None, None, None, "test"))
    quad = np.float32([[11, 15], [125, 15], [125, 43], [11, 43]])
    monkeypatch.setattr(
        ocr, "_detect", lambda *a: [(quad, 0.99), (quad + 20, 0.98), (quad + 40, 0.9)]
    )
    readings = iter(
        [
            ("A", 0.96, 0.96, [0.96]),
            ("A", 0.96, 0.96, [0.96]),
            ("A", 0.96, 0.96, [0.96]),
            ("B", 0.5, 0.5, [0.5]),
            ("C", 0.95, 0.1, [0.1]),
        ]
    )
    monkeypatch.setattr(ocr, "_recognize", lambda *a: next(readings))
    r = ocr.run(f, {"model_dir": "placeholder"}, tmp_path)
    assert r["status"] == "measured"
    assert [c["suggestion"] for c in r["candidates"]] == ["A"]
    assert r["details"]["withheld"] == 2
    records = json.loads((tmp_path / "ocr.json").read_text())
    assert [d["suggestion"] for d in records] == ["A", None, None]
    for d in records:
        x, y, w, h = d["bounds_xywh"]
        np.testing.assert_array_equal(
            cv.imread(str(tmp_path / d["crop"])), page[y : y + h, x : x + w]
        )
    assert all((tmp_path / item).is_file() for item in r["artifacts"])


def test_nonfinite_detector_output_rejected():
    class Net:
        name = "x"

        def get_inputs(self):
            return [self]

        def run(self, *args):
            return [np.array([[[[np.nan]]]])]

    with pytest.raises(ValueError, match="probability"):
        ocr._detect(Net(), np.zeros((200, 200, 3), np.uint8), 512)


def _weights():
    path = os.environ.get("TRACECLOCK_OCR_MODELS")
    if not path:
        pytest.skip("Set TRACECLOCK_OCR_MODELS to run the pinned PP-OCRv5 weights")
    return Path(path).resolve(strict=True)


@pytest.mark.parametrize("condition", ["printed", "skew", "blurred", "blank"])
def test_real_ocr(condition, tmp_path):
    directory = _weights()
    page = Image.new("RGB", (960, 520), "white")
    draw = ImageDraw.Draw(page)
    lines = [
        "ARCHIVE NOTE 1963",
        "Sunday 12 June 1994",
        "Public records office",
        "Flight 825 at 10:30",
        "Room 211 Building D",
    ]
    if condition != "blank":
        for i, text in enumerate(lines):
            draw.text((38, 32 + 95 * i), text, font=ImageFont.load_default(44), fill="black")
    if condition == "skew":
        page = page.rotate(-4, fillcolor="white").filter(ImageFilter.GaussianBlur(1.4))
    if condition == "blurred":
        page = page.filter(ImageFilter.GaussianBlur(13))
    source = tmp_path / "scan.png"
    page.save(source)
    if condition == "printed":
        from traceclock import run_case

        # Exercise the complete document -> OCR chain and model provenance.
        plan = {
            "analyses": [
                {"id": "page", "method": "document", "input": source.name},
                {
                    "method": "ocr",
                    "input": "@page/rectified.png",
                    "options": {"model_dir": str(directory)},
                },
            ]
        }
        case = tmp_path / "case.json"
        case.write_text(json.dumps(plan), encoding="utf-8")
        report = run_case(case, tmp_path / "results")
        assert not report["timeline"]
        assert set(report["inputs_sha256"][str(directory)]) == {"rec.yml", "det.onnx", "rec.onnx"}
        r = report["results"][1]
        assert "ocr.json" in r["artifact_sha256"]
    else:
        r = ocr.run(source, {"model_dir": directory}, tmp_path)
    if condition in ("printed", "skew"):
        assert r["status"] == "measured"
        if condition == "skew":
            # Include only this generated fixture in diagnostics, never user documents.
            print("Skewed raster SHA-256", hashlib.sha256(page.tobytes()).hexdigest())
            # Replay the same two detector outputs on every CPU. A width of
            # 285.31 pixels previously became 286 and destabilized a digit.
            _, rec, labels, _ = ocr._load(directory)
            pixels = ocr._page(source)
            for coords in [
                [
                    [22.233124, 380.22113],
                    [451.81311, 410.3518],
                    [447.17618, 478.54373],
                    [17.59619, 448.41306],
                ],
                [
                    [22.105042, 380.1245],
                    [451.93307, 409.97366],
                    [447.31387, 478.5852],
                    [17.48584, 448.73602],
                ],
            ]:
                text, _, _, _, show, checks = ocr._review(
                    rec, pixels, np.float32(coords), labels, 0.95
                )
                assert text == lines[-1] and show, checks
                assert len(checks) == 3 and min(c["lowest_digit_score"] for c in checks) >= 0.90
            for row in json.loads((tmp_path / "ocr.json").read_text()):
                if row["withheld_reason"]:
                    print("Withheld region", json.dumps(row, sort_keys=True))
        assert [c["suggestion"] for c in r["candidates"]] == lines
    else:
        assert r["status"] == "inconclusive"
        assert not r["candidates"]


def test_crop_instability_overrules_high_score(monkeypatch):
    readings = iter(["Flight 593", "Flight 583", "Flight 593"])
    monkeypatch.setattr(ocr, "_recognize", lambda *a: (next(readings), 0.999, 0.98, []))
    *_, show, checks = ocr._review(None, None, np.zeros((4, 2)), [], 0.95)
    assert not show
    assert [c["agrees"] for c in checks] == [False, True]


@pytest.mark.parametrize("weak_pass", [0, 1, 2, 3, None])
def test_digit_floor_on_every_pass(monkeypatch, weak_pass):
    passes = []

    def read(*args, sharpen=False):
        # A single unreliable digit barely affects this line's mean score.
        text = "Serial number 1001"
        scores = [1.0] * (len(text) - 1) + [0.89 if len(passes) == weak_pass else 0.90]
        passes.append(sharpen)
        return text, np.mean(scores), min(scores), scores

    monkeypatch.setattr(ocr, "_recognize", read)
    *_, show, checks = ocr._review(None, None, np.zeros((4, 2)), [], 0.95)
    assert show == (weak_pass is None)
    assert all(check["agrees"] and check["mean"] > 0.99 for check in checks)
    assert passes == [False] * 3 + ([True] if weak_pass in (3, None) else [])


def test_contrast_can_only_withhold(monkeypatch, tmp_path):
    image = tmp_path / "page.png"
    Image.new("RGB", (160, 90), "white").save(image)
    quad = np.float32([[11, 15], [125, 15], [125, 43], [11, 43]])
    monkeypatch.setattr(ocr, "_load", lambda *a: (None, None, None, "test"))
    monkeypatch.setattr(ocr, "_detect", lambda *a: [(quad, 0.99)])

    def read(*args, sharpen=False):
        text = "Date 1968" if sharpen else "Date 1963"
        return text, 1.0, 1.0, [1.0] * len(text)

    monkeypatch.setattr(ocr, "_recognize", read)
    result = ocr.run(image, {"model_dir": "unused"}, tmp_path)
    assert result["status"] == "inconclusive"
    assert result["candidates"] == []
    assert result["details"]["min_digit_score"] == 0.90
    raw = (tmp_path / "ocr.json").read_text()
    assert "Date" not in raw
    (row,) = json.loads(raw)
    assert row["withheld_reason"] == "contrast disagreement"
    assert row["suggestion"] is None and row["character_scores"] == []
    assert row["lowest_digit_score"] == 1
    assert [c["agrees"] for c in row["crop_checks"]] == [True, True, False]


def _degraded(rng, level):
    page = Image.new("RGB", (960, 520), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(42)
    truth = []
    for i, word in enumerate(["Flight", "Bridge", "Room", "Office", "Ticket"]):
        numbers = rng.integers(100, 1000, 3)
        text = word + " " + " ".join(map(str, numbers))
        truth.append(text)
        draw.text((44, 36 + i * 94), text, fill="black", font=font)
    size = tuple(round(side / (level + 1)) for side in page.size)
    page = page.resize(size, resample=Image.Resampling.BILINEAR)
    page = page.filter(ImageFilter.GaussianBlur(0.45 * level))
    values = np.asarray(page).astype(float)
    data = np.clip(values + rng.normal(size=values.shape) * level * 3, 0, 255).astype("uint8")
    page = Image.fromarray(data).resize((960, 520), resample=Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(page)[:, :, ::-1]), truth


def test_degraded_numbers():
    """Measure selective accuracy including the cost in withheld readings."""
    det, rec, labels, _ = ocr._load(_weights())
    rng = np.random.default_rng(5603)
    # Count all known source lines, including detections that never reached recognition.
    counts = np.zeros((3, 2), dtype=int)
    for level in [2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7]:
        for _ in range(6):
            page, truth = _degraded(rng, level)
            seen = set()
            for poly, _ in ocr._detect(det, page, 960):
                line = int((poly[:, 1].mean() - 8) / 94)
                assert 0 <= line < 5 and line not in seen
                seen.add(line)
                text, score, lowest, _, show, checks = ocr._review(rec, page, poly, labels, 0.95)
                ok = bool(text.strip() and score >= 0.95 and lowest >= 0.35)
                three = (
                    ok
                    and len(checks) >= 2
                    and all(
                        c["agrees"] and c["mean"] >= 0.95 and c["weakest"] >= 0.35
                        for c in checks[:2]
                    )
                )
                assert not show or three
                col = int(text != truth[line])
                counts[0, col] += int(ok)
                counts[1, col] += int(three)
                counts[2, col] += int(show)
    for name, (right, wrong) in zip(("single", "three crops", "digit and contrast"), counts):
        print(f"{name} yielded {right} exact, {wrong} wrong, {210 - right - wrong} withheld")
    assert counts[1, 0] >= 105 and counts[1, 1] < counts[0, 1]
    assert counts[2, 0] >= 105 and counts[2, 1] <= counts[1, 1]
