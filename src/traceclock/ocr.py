"""Local PP-OCRv5 English text suggestions with review crops and explicit abstention."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

from .core import result

_MAX_LINES = 128
_MAX_CONTOURS = 1000
_MIN_CHAR = 0.35
_MIN_DIGIT = 0.90


def _load(directory):
    from .models import verify

    verify("ocr", directory)
    try:
        import onnxruntime as ort
        import yaml
    except ImportError as exc:
        raise RuntimeError("Install traceclock[ocr] to run offline text recognition") from exc

    config = yaml.safe_load((directory / "rec.yml").read_bytes())
    labels = ["", *config["PostProcess"]["character_dict"], " "]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3

    def session(file):
        return ort.InferenceSession(
            (directory / file).read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    return session("det.onnx"), session("rec.onnx"), labels, ort.__version__


def _page(path):
    with Image.open(path) as im:
        w, h = im.size
        if min(w, h) < 16 or w * h > 20_000_000 or max(w, h) > 20 * min(w, h):
            raise ValueError(
                "OCR needs a page of 16+ pixels per side, up to 20 MP and 20:1 aspect ratio"
            )
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError("OCR requires one page. Export each frame separately")
        rgba = ImageOps.exif_transpose(im).convert("RGBA")
        white = Image.new("RGB", rgba.size, "white")
        white.paste(rgba, mask=rgba.getchannel("A"))
        return cv.cvtColor(np.asarray(white), cv.COLOR_RGB2BGR)


def _infer(net, image):
    x = np.ascontiguousarray(image.transpose(2, 0, 1)[None], np.float32)
    probabilities = net.run(None, {net.get_inputs()[0].name: x})[0]
    if (
        not np.isfinite(probabilities).all()
        or probabilities.min() < 0
        or probabilities.max() > 1.00001
    ):
        raise ValueError("Invalid OCR probability tensor")
    return probabilities


def _detect(net, page, long_side):
    h, w = page.shape[:2]
    scale = long_side / max(h, w)
    size = tuple(32 * max(1, round(axis * scale / 32)) for axis in (w, h))
    image = cv.resize(page, size).astype(np.float32) / 255
    image = (image - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    maps = _infer(net, image)
    if maps.shape != (1, 1, size[1], size[0]):
        raise ValueError("Unexpected detector output dimensions")
    prob = maps[0, 0]
    contours, _ = cv.findContours(np.uint8(prob > 0.30), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if len(contours) > _MAX_CONTOURS:
        raise ValueError("Too many OCR components. Supply a smaller page region")
    boxes = []
    for contour in contours:
        center, (a, b), angle = cv.minAreaRect(contour)
        if min(a, b) < 3:
            continue
        x, y, cw, ch = cv.boundingRect(contour)
        mask = np.zeros((ch, cw), dtype=np.uint8)
        cv.fillPoly(mask, [contour - (x, y)], 1)
        det_score = cv.mean(prob[y : y + ch, x : x + cw], mask=mask)[0]
        if det_score < 0.60:
            continue
        # Expand the shrunken text region by 1.5 times area / perimeter.
        margin = 1.5 * a * b / (2 * (a + b))
        if b > a:
            a, b, angle = b, a, angle + 90
        angle = (angle + 90) % 180 - 90
        # OpenCV returns bottom left, top left, top right, bottom right.
        poly = cv.boxPoints((center, (a + 2 * margin, b + 2 * margin), angle))[[1, 2, 3, 0]]
        poly *= np.array([w, h]) / size
        poly = np.clip(poly, [0, 0], [w - 1, h - 1]).astype(np.float32)
        if cv.isContourConvex(poly) and cv.contourArea(poly) >= 64:
            boxes.append((poly, det_score))
    if len(boxes) > _MAX_LINES:
        raise ValueError(f"Found more than {_MAX_LINES} lines. Supply a smaller page region")
    return sorted(boxes, key=lambda p: (float(p[0][:, 1].min()), float(p[0][:, 0].min())))


def _recognize(net, page, poly, labels, sharpen=False):
    widths = np.linalg.norm(poly - np.roll(poly, -1, axis=0), axis=1)
    w, h = max(widths[::2]), max(widths[1::2])
    # Nearest pixel minimizes aspect-ratio error for each independent crop.
    scaled = int(np.rint(48 * w / max(h, 1)))
    if h < 10 or scaled < 8 or scaled > 3200:
        return "", 0.0, 0.0, []
    dest = np.float32([[0, 0], [scaled - 1, 0], [scaled - 1, 47], [0, 47]])
    transform = cv.getPerspectiveTransform(poly, dest)
    line = cv.warpPerspective(
        page, transform, (scaled, 48), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE
    )
    if sharpen:
        # Test local contrast sensitivity on a bounded copy. Never replace the source crop.
        line = cv.addWeighted(line, 2, cv.GaussianBlur(line, (0, 0), 3), -1, 0)
    padded = np.zeros((48, max(scaled, 320), 3), np.float32)
    padded[:, :scaled] = line.astype(np.float32) / 127.5 - 1
    return _decode(_infer(net, padded), labels)


def _decode(predictions, labels):
    if predictions.ndim != 3 or predictions.shape[0] != 1 or predictions.shape[-1] != len(labels):
        raise ValueError("Unexpected recognizer output dimensions")
    probs = predictions[0]
    if not np.allclose(probs.sum(axis=1), 1.0, rtol=1e-4):
        raise ValueError("Invalid recognizer probability mass")
    indices = np.argmax(probs, axis=1)
    # Greedy CTC decoding. Adjacent repeated characters must have a separating blank.
    keep = (indices != 0) & (indices != np.roll(indices, 1))
    if len(indices):
        keep[0] = indices[0] != 0
    chars = [labels[i] for i in indices[keep]]
    scores = probs[keep, indices[keep]].astype(float).tolist()
    if not chars:
        return "", 0.0, 0.0, []
    return "".join(chars), float(np.mean(scores)), min(scores), scores


def _save(output, name, image):
    if not cv.imwrite(str(output / name), image):
        raise OSError(f"Failed to save {name}")
    return name


def _digit_score(text, scores):
    return min((s for c, s in zip(text, scores) if c.isdigit()), default=None)


def _withheld_reason(checks, digit, threshold):
    if not checks:
        return "low score or empty reading"
    for check in checks:
        if not check["agrees"]:
            return f"{check['kind']} disagreement"
        if check["mean"] < threshold or check["weakest"] < _MIN_CHAR:
            return f"low {check['kind']} score"
    for score in [digit, *(check["lowest_digit_score"] for check in checks)]:
        if score is not None and score < _MIN_DIGIT:
            return "low digit score"
    return None


def _review(rec, page, poly, labels, threshold):
    text, score, weakest, per_char = _recognize(rec, page, poly, labels)
    digit = _digit_score(text, per_char)
    checks = []

    def check(kind, factor, reading):
        other, mean, low, scores = reading
        checks.append(
            dict(
                kind=kind,
                scale=factor,
                agrees=text == other,
                mean=mean,
                weakest=low,
                lowest_digit_score=_digit_score(other, scores),
            )
        )

    if text.strip() and score >= threshold and weakest >= _MIN_CHAR:
        center = (poly + poly[::-1]) * 0.5
        for factor in (0.94, 1.06):
            alt = center + factor * (poly - center)
            check("crop", factor, _recognize(rec, page, alt, labels))
        # Contrast is a veto only. Never substitute the sharpened reading.
        if digit is not None and _withheld_reason(checks, digit, threshold) is None:
            check("contrast", 1.0, _recognize(rec, page, poly, labels, sharpen=True))
    show = _withheld_reason(checks, digit, threshold) is None
    return text, score, weakest, per_char, show, checks


def run(path, options, out):
    """Suggest readings for human review, never an authenticated transcription."""
    if options.get("device", "cpu") != "cpu":
        raise ValueError("PP-OCRv5 uses device cpu only")
    threshold = float(options.get("min_score", 0.95))
    long_side = options.get("long_side", 960)
    if not 0 < threshold <= 1:
        raise ValueError("Choose min_score above zero and at most one")
    if not isinstance(long_side, int) or long_side % 32 or not 512 <= long_side <= 2048:
        raise ValueError("Choose long_side in 32-pixel steps from 512 to 2048")
    if not options.get("model_dir"):
        raise ValueError("Set model_dir to a verified local OCR model directory")
    page = _page(path)
    det, rec, labels, version = _load(Path(options["model_dir"]))
    boxes = _detect(det, page, long_side)
    marked = page.copy()
    rows, candidates, files = [], [], []
    total = 0
    for i, (poly, det_score) in enumerate(boxes, 1):
        text, score, weakest, per_char, show, checks = _review(rec, page, poly, labels, threshold)
        x, y, w, h = cv.boundingRect(poly)
        total += w * h
        if total > 40_000_000:
            raise ValueError("Excessive overlapping OCR regions. Supply a smaller page region")
        file = _save(out, f"crop-{i:03d}.png", page[y : y + h, x : x + w])
        files.append(file)
        digit = _digit_score(text, per_char)
        row = dict(
            region=i,
            crop=file,
            quad_xy=poly.tolist(),
            bounds_xywh=[x, y, w, h],
            detector_score=det_score,
            recognition_score=score,
            crop_checks=checks,
            lowest_character_score=weakest,
            lowest_digit_score=digit,
            withheld_reason=_withheld_reason(checks, digit, threshold),
            suggestion=text if show else None,
            character_scores=per_char if show else [],
        )
        rows.append(row)
        if show:
            candidates.append(dict(region=i, suggestion=text, recognition_score=score, crop=file))
        color = (73, 125, 0) if show else (0, 108, 210)
        cv.polylines(marked, [np.rint(poly).astype(np.int32)], True, color, 2)
        cv.putText(marked, str(i), (x, max(y - 3, 15)), cv.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    (out / "ocr.json").write_text(
        json.dumps(rows, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    files[:0] = [_save(out, "boxes.png", marked), "ocr.json"]
    accepted = len(candidates)
    return result(
        "measured" if accepted else "inconclusive",
        f"{accepted} suggested readings from {len(rows)} regions. Check every crop.",
        candidates,
        files,
        [
            "OCR can substitute or omit characters. Scores are uncalibrated. Verify against the original page."
        ],
        detector="PP-OCRv5_mobile_det",
        recognizer="en_PP-OCRv5_mobile_rec",
        onnxruntime=version,
        provider="CPUExecutionProvider",
        min_score=threshold,
        min_character_score=_MIN_CHAR,
        min_digit_score=_MIN_DIGIT,
        long_side=long_side,
        detected=len(rows),
        suggested=accepted,
        withheld=len(rows) - accepted,
    )
