"""Compare OCR abstention policies on reproducible synthetic printed numbers."""

import argparse
import json
import platform
from pathlib import Path

import cv2 as cv
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from traceclock import ocr

_LEVELS = (2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7)
_POLICIES = ("single", "three_crops", "digit_floor", "digit_and_contrast")


def _page(rng, level, layout):
    if layout == "groups":
        truth = [
            word + " " + " ".join(map(str, rng.integers(100, 1000, 3)))
            for word in ("Flight", "Bridge", "Room", "Office", "Ticket")
        ]
    else:
        n = rng.integers
        truth = [
            f"Date {n(1, 29):02}/{n(1, 13):02}/{n(1900, 2000)}",
            f"Time {n(24):02}:{n(60):02}:{n(60):02}",
            f"Permit {n(10**8):08}",
            f"Serial {n(1000):03}-{n(1000):03}",
            f"Batch {n(1000):03} {n(10) * 111:03}",
        ]
    if layout == "duplex":
        data = np.full((520, 960, 3), 255, np.uint8)
        for i, text in enumerate(truth):
            cv.putText(
                data,
                text,
                (44, 72 + i * 94),
                cv.FONT_HERSHEY_DUPLEX,
                1.35,
                (0, 0, 0),
                2,
                cv.LINE_AA,
            )
        page = Image.fromarray(data)
    else:
        page = Image.new("RGB", (960, 520), "white")
        draw = ImageDraw.Draw(page)
        for i, text in enumerate(truth):
            draw.text((44, 36 + i * 94), text, fill="black", font=ImageFont.load_default(42))
    size = tuple(round(side / (level + 1)) for side in page.size)
    page = page.resize(size, resample=Image.Resampling.BILINEAR)
    values = np.asarray(page.filter(ImageFilter.GaussianBlur(0.45 * level))).astype(float)
    data = np.clip(values + rng.normal(size=values.shape) * level * 3, 0, 255).astype("uint8")
    page = Image.fromarray(data).resize((960, 520), resample=Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(page)[:, :, ::-1]), truth


def _policies(reading):
    text, mean, weak, _, show, checks = reading
    single = bool(text.strip() and mean >= 0.95 and weak >= 0.35)
    three = (
        single
        and len(checks) >= 2
        and all(c["agrees"] and c["mean"] >= 0.95 and c["weakest"] >= 0.35 for c in checks[:2])
    )
    # A contrast check runs only after passing the digit floor. Lines lacking
    # digits skip this check entirely, including any such spurious readings.
    digits = show or any(c["kind"] == "contrast" for c in checks)
    return single, three, digits, show


def _digits(text):
    return "".join(c for c in text if c.isdigit())


def trial(det, rec, labels, seed, layout):
    rng = np.random.default_rng(seed)
    counts = {
        name: dict(exact=0, wrong=0, withheld=0, wrong_with_digit_change=0, wrong_spacing_only=0)
        for name in _POLICIES
    }
    missed = multiple = 0
    for level in _LEVELS:
        for _ in range(6):
            page, truth = _page(rng, level, layout)
            rows = [[] for _ in truth]
            for poly, _ in ocr._detect(det, page, 960):
                # Each synthetic line occupies a known, disjoint horizontal strip.
                index = int((poly[:, 1].mean() - 8) // 94)
                if not 0 <= index < len(rows):
                    raise ValueError("Detection outside the synthetic text strips")
                reading = ocr._review(rec, page, poly, labels, 0.95)
                rows[index].append((reading[0], _policies(reading)))
            for expected, row in zip(truth, rows):
                missed += not row
                multiple += len(row) > 1
                for i, totals in enumerate(counts.values()):
                    suggested = [text for text, accepted in row if accepted[i]]
                    if not suggested:
                        totals["withheld"] += 1
                    elif suggested == [expected]:
                        totals["exact"] += 1
                    else:
                        totals["wrong"] += 1
                        if _digits("".join(suggested)) != _digits(expected):
                            totals["wrong_with_digit_change"] += 1
                        if len(suggested) == 1 and "".join(suggested[0].split()) == "".join(
                            expected.split()
                        ):
                            totals["wrong_spacing_only"] += 1
    return dict(
        seed=seed, layout=layout, lines=210, missed=missed, multiple=multiple, policies=counts
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    det, rec, labels, version = ocr._load(args.model_dir)
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "system": platform.system(),
                "machine": platform.machine(),
                "provider": "CPUExecutionProvider",
                "onnxruntime": version,
                "numpy": np.__version__,
                "pillow": PIL.__version__,
                "opencv": cv.__version__,
                "min_score": 0.95,
                "min_digit_score": ocr._MIN_DIGIT,
                "development": [trial(det, rec, labels, 5603, "groups")],
                "regression": [
                    trial(det, rec, labels, 7109, "groups"),
                    trial(det, rec, labels, 9689, "records"),
                    trial(det, rec, labels, 14591, "duplex"),
                ],
                "held_out": [
                    trial(det, rec, labels, 37231, "groups"),
                    trial(det, rec, labels, 79181, "records"),
                    trial(det, rec, labels, 61961, "duplex"),
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
