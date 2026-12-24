"""Local, reproducible visual measurements. All geometry is in displayed pixels."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .core import iso, parse_time, write_csv

_PHOTOS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def _read(path):
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode still image {Path(path).name}")
    return image


def _write(out, name, image):
    if not cv.imwrite(str(out / name), image):
        raise OSError(f"Could not save {name}")
    return name


def _gray(image):
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def _files(options):
    directory = Path(options["reference"])
    if not directory.is_dir():
        raise ValueError("reference must be a local directory")
    files = sorted(
        p
        for p in directory.iterdir()
        if p.suffix.lower() in _PHOTOS and p.is_file() and not p.is_symlink()
    )
    if not files:
        raise ValueError("No reference photographs found")
    return files


def _points(data, count, image=None):
    points = np.asarray(data, dtype=np.float32)
    if points.shape != (count, 2) or not np.isfinite(points).all():
        raise ValueError(f"Expected {count} finite [x,y] points")
    if image is not None and ((points < 0).any() or (points >= image.shape[1::-1]).any()):
        raise ValueError("Point outside image")
    if count == 4 and not cv.isContourConvex(points):
        raise ValueError("Use distinct, non-collinear corners in perimeter order")
    return points


def _photos(path, options):
    if "frames" not in options:
        images = [path, *map(Path, options.get("images", []))]
        if len(images) > 32:
            raise ValueError("Choose at most 32 exposures")
        for p in images:
            yield _read(p)
        return
    indices = options["frames"]
    if options.get("images") or not 1 <= len(indices) <= 32:
        raise ValueError("Use 1–32 frame numbers or still images, not both")
    if any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("Use zero-based nonnegative integer frame numbers")
    if indices != sorted(set(indices)):
        raise ValueError("Use increasing, unique frame numbers")
    from .media import video_file

    video = cv.VideoCapture(str(video_file(path)), cv.CAP_FFMPEG)
    try:
        n = -1
        for target in indices:
            while n < target:
                if not video.grab():
                    raise ValueError(f"Unable to read frame {target}")
                n += 1
            ok, image = video.retrieve()
            if not ok:
                raise ValueError(f"Unable to decode frame {target}")
            yield image
    finally:
        video.release()


def _features(image):
    gray = _gray(image)
    scale = min(1.0, 1600 / max(gray.shape))
    if scale < 1:
        gray = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    kp, desc = cv.SIFT_create(nfeatures=3200).detectAndCompute(gray, None)
    return np.array([k.pt for k in kp], dtype=np.float32) / scale, desc


def _geometry(src, dst):
    """Return transform and one-to-one geometric support, in native coordinates."""
    if src[1] is None or dst[1] is None or len(dst[1]) < 2:
        return None, [], []
    pairs = cv.BFMatcher().knnMatch(src[1], dst[1], k=2)
    good = {}
    for m, other in pairs:
        if m.distance < 0.72 * other.distance and (
            m.trainIdx not in good or good[m.trainIdx].distance > m.distance
        ):
            good[m.trainIdx] = m
    if len(good) < 8:
        return None, [], []
    a = src[0][[m.queryIdx for m in good.values()]]
    b = dst[0][list(good)]
    transform, mask = cv.findHomography(a, b, cv.RANSAC, 4.0)
    if transform is None or not np.isfinite(transform).all():
        return None, [], []
    keep = mask.ravel().astype(bool)
    if keep.sum() < 8 or keep.mean() < 0.35:
        return None, [], []
    return transform, a[keep], b[keep]


def _corr(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    return float(np.sum(a * b) / max(1e-9, np.sqrt(np.sum(a * a) * np.sum(b * b))))


def _ink(photo):
    """Suppress gradual variations in illumination and retain dark local details."""
    gray = _gray(photo).astype(np.float32)
    sigma = max(2, min(gray.shape) / 55)
    return np.maximum(0, cv.GaussianBlur(gray, (0, 0), sigma) - gray)


def _layout(photo):
    # Keep the line structure while reducing sensitivity to individual letters.
    ink = cv.resize(_ink(photo), (48, 96), interpolation=cv.INTER_AREA)
    return cv.GaussianBlur(ink, (3, 3), 0.7)


def _document(path, options, out):
    photos = _photos(path, options)
    first = next(photos)
    h, w = first.shape[:2]
    full = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
    corners = _points(options.get("corners", full), 4, first)
    edges = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    width, height = options.get("size", [round(max(edges[::2])) + 1, round(max(edges[1::2])) + 1])
    if not (16 <= width <= 4096 and 16 <= height <= 4096):
        raise ValueError("Choose size [width,height] with sides between 16 and 4096")
    total = len(options["frames"]) if "frames" in options else 1 + len(options.get("images", []))
    if width * height * total > 40_000_000:
        raise ValueError("Reduce size or number of exposures (40 megapixels total)")
    additional = options.get("other_corners")
    if additional is not None and len(additional) != total - 1:
        raise ValueError("Supply one other_corners entry per extra exposure")
    canvas = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    base = cv.getPerspectiveTransform(corners, canvas)
    warped = cv.warpPerspective(first, base, (width, height))
    stack = [warped]
    warnings = []
    files = [_write(out, "rectified.png", warped)]
    descriptors = None
    stats = [{"exposure": 0, "homography": base.tolist()}]
    target = _ink(warped)
    for i, photo in enumerate(photos, 1):
        if additional is not None:
            H = cv.getPerspectiveTransform(_points(additional[i - 1], 4, photo), canvas)
        else:
            if descriptors is None:
                descriptors = _features(first)
            H, _, _ = _geometry(_features(photo), descriptors)
            if H is None:
                if first.shape != photo.shape:
                    warnings.append(f"Exposure {i} skipped. Insufficient landmarks.")
                    continue
                H = np.eye(3)
            H = base @ H
        aligned = cv.warpPerspective(photo, H, (width, height))
        # Fine-tune subpixel shifts. The final check uses local contrast in the
        # page itself so a model that tracks the background only can fail.
        try:
            _, shift = cv.findTransformECC(
                target,
                _ink(aligned),
                np.eye(2, 3, dtype=np.float32),
                cv.MOTION_TRANSLATION,
                (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, 1e-5),
            )
            correction = np.eye(3)
            correction[:2, 2] = -shift[:, 2]
            H = correction @ H
            aligned = cv.warpPerspective(photo, H, (width, height))
        except cv.error:
            pass
        mask = (
            cv.warpPerspective(np.full(photo.shape[:2], 255, np.uint8), H, (width, height)) == 255
        )
        if mask.mean() < 0.90 or _corr(target[mask], _ink(aligned)[mask]) < 0.55:
            warnings.append(f"Exposure {i} skipped. Low overlap or weak registration.")
            continue
        # Outside the source image, retain the anchor rather than black borders.
        aligned[~mask] = warped[~mask]
        stack.append(aligned)
        stats.append({"exposure": i, "homography": H.tolist(), "overlap": float(mask.mean())})
    result = warped if len(stack) == 1 else np.median(np.stack(stack), axis=0).astype(np.uint8)
    if len(stack) > 1:
        files.append(_write(out, "median.png", result))
    if options.get("mirror", False):
        result = cv.flip(result, 1)
        files.append(_write(out, "mirrored.png", result))
    ink = _ink(result)
    stretch = float(max(1, np.percentile(ink, 99.7)))
    files.append(
        _write(out, "contrast.png", np.clip(255 - ink * (255 / stretch), 0, 255).astype(np.uint8))
    )
    details = {
        "used": len(stack),
        "requested": total,
        "alignments": stats,
        "white_fraction": float((_gray(result) >= 254).mean()),
        "contrast_scale": stretch,
    }
    if details["white_fraction"] > 0.2:
        warnings.append("Many nearly white pixels. Clipped highlights may hide text.")
    if "reference" in options:
        ref = _read(options["reference"])
        a, b = _layout(result), _layout(ref)
        if min(float(a.std()), float(b.std())) < 0.1:
            warnings.append("Insufficient detail for template comparison.")
        else:
            details["layout_correlation"] = _corr(a, b)
            details["row_correlation"] = _corr(a.mean(axis=1), b.mean(axis=1))
    warnings.append(
        "Resampling and contrast can introduce artifacts. Layout similarity does not identify text."
    )
    return _result(
        "measured", f"Rectified {len(stack)} of {total} exposures.", details, files, warnings
    )


def _result(status, summary, details, files, warnings, candidates=None):
    return {
        "status": status,
        "summary": summary,
        "details": details,
        "artifacts": files,
        "warnings": warnings,
        "candidates": candidates or [],
    }


def _locations(directory):
    index = directory / "locations.csv"
    if not index.exists():
        return {}
    result = {}
    with index.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            lat, lon = float(row["lat"]), float(row["lon"])
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError("Invalid coordinates in locations.csv")
            if not row["filename"] or row["filename"] in result:
                raise ValueError("Missing or duplicate filename in locations.csv")
            result[row["filename"]] = {"lat": lat, "lon": lon}
    return result


def _landmark(path, options, out):
    query = _read(path)
    features = _features(query)
    refs = _files(options)
    coords = _locations(refs[0].parent)
    gallery = [p for p in refs if not p.samefile(path)]
    retriever = options.get("retriever", "dinov2" if "model_dir" in options else "sift")
    details = {"gallery_size": len(refs), "retriever": retriever}
    retrieval = {}
    if retriever == "dinov2":
        from .landmark_model import rank

        limit = options.get("top_k")
        if limit is not None and (type(limit) is not int or limit < 2):
            raise ValueError("top_k must be at least 2 to check competing reference images")
        ranking, provenance = rank(query, gallery, options)
        details.update(provenance)
        gallery = [p for p, _ in ranking[:limit]]
        retrieval = {
            p: {
                "reference": p.name,
                "rank": i,
                "cosine": score,
                "geometry": "rejected" if i <= len(gallery) else "unchecked",
            }
            for i, (p, score) in enumerate(ranking, 1)
        }
    elif retriever != "sift" or any(
        k in options for k in ("model_dir", "top_k", "batch_size", "embedding_cache")
    ):
        raise ValueError("Use retriever sift alone or dinov2 with a local model_dir")
    partial = len(retrieval) > len(gallery)
    details.update(geometry_checked=len(gallery), partial_gallery=partial)
    candidates = []
    winner = None
    best = -1
    for ref in gallery:
        image = _read(ref)
        H, a, b = _geometry(features, _features(image))
        if H is None or len(a) < 12:
            continue
        q = cv.contourArea(cv.convexHull(a)) / np.prod(query.shape[:2])
        r = cv.contourArea(cv.convexHull(b)) / np.prod(image.shape[:2])
        if min(q, r) < 0.015:
            continue
        support = len(a) * min(1.0, float(np.sqrt(q * r)) / 0.15)
        score = support / (support + 18)
        candidates.append(
            {
                "reference": ref.name,
                "score": score,
                "inliers": len(a),
                "query_coverage": float(q),
                "reference_coverage": float(r),
                **coords.get(ref.name, {}),
            }
        )
        if np.array_equal(query, image):
            candidates[-1]["query_duplicate"] = True
        if retrieval:
            retrieval[ref].update(geometry="candidate", inliers=len(a), geometric_score=score)
            candidates[-1].update(
                retrieval_rank=retrieval[ref]["rank"], cosine=retrieval[ref]["cosine"]
            )
        if score > best or (score == best and ref.name < winner[0]):
            best = score
            winner = (ref.name, image, a, b)
    candidates.sort(key=lambda c: (-c["score"], c["reference"]))
    warnings = [
        "A shared sign or repeated facade can match in different places. Coordinates refer to the reference."
    ]
    files = []
    if retriever == "dinov2":
        (out / "retrieval.json").write_text(
            json.dumps(list(retrieval.values()), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        files.append("retrieval.json")
        warnings.append(
            "Embedding similarity orders the gallery. Only geometry contributes to the score."
        )
    if partial:
        warnings.append(
            "Unchecked references could hide competing matches. Remove top_k to adjudicate."
        )
    details["geometric_candidates"] = len(candidates)
    ambiguous = False
    if len(candidates) > 1:
        details["geometric_margin"] = best - candidates[1]["score"]
        ambiguous = details["geometric_margin"] < 0.08
        if ambiguous:
            warnings.append("Two geometric candidates score within 0.08. Review both references.")
    duplicate = bool(candidates and candidates[0].get("query_duplicate"))
    if duplicate:
        warnings.append(
            "The leading reference has identical pixels to the query. Check source independence."
        )
    if winner is not None:
        _, image, a, b = winner
        panels = []
        points = []
        for im, xy in ((query, a), (image, b)):
            scale = 520 / max(im.shape[:2])
            thumb = cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
            panels.append(
                cv.copyMakeBorder(thumb, 0, 520 - thumb.shape[0], 0, 0, cv.BORDER_CONSTANT)
            )
            points.append((xy * scale).astype(int))
        overlay = cv.hconcat(panels)
        for p, q in zip(points[0][:50], points[1][:50]):
            cv.line(
                overlay, tuple(p), tuple(q + [panels[0].shape[1], 0]), (80, 255, 255), 1, cv.LINE_AA
            )
        files.append(_write(out, "correspondences.png", overlay))
    strong = not (partial or ambiguous or duplicate) and best >= 0.5
    summary = (
        f"Shared visual landmarks with {candidates[0]['reference']}."
        if strong
        else "No unambiguous visual match."
    )
    if partial:
        summary = "Partial gallery search. Inspect leads and rerun with the full gallery."
    return _result(
        "match" if strong else "inconclusive",
        summary,
        details,
        files,
        warnings,
        candidates[:10],
    )


def _track(prev, curr, xy):
    opts = {"winSize": (21, 21), "maxLevel": 3}
    next_xy, state, _ = cv.calcOpticalFlowPyrLK(prev, curr, xy, None, **opts)
    if not state.all() or not np.isfinite(next_xy).all():
        return None
    back, state, _ = cv.calcOpticalFlowPyrLK(curr, prev, next_xy, None, **opts)
    if not state.all() or not np.all(np.linalg.norm(back - xy, axis=1) <= 1):
        return None
    if (next_xy < 0).any() or (next_xy >= curr.shape[::-1]).any():
        return None
    return next_xy


def _motion(path, options, out):
    start = int(options.get("first_frame", 0))
    limit = int(options.get("max_frames", 300))
    t0 = parse_time(options["start"]) if "start" in options else None
    if start < 0 or not 2 <= limit <= 100000:
        raise ValueError("Use nonnegative first_frame and 2–100000 max_frames")
    from .media import video_file

    video = cv.VideoCapture(str(video_file(path)), cv.CAP_FFMPEG)
    stabilize = "stabilize_px" in options
    warnings = ["Assumes constant frame rate. Check the tracked point on the source."]
    if stabilize:
        warnings.append(
            "Stabilization assumes all reference landmarks are stationary and coplanar."
        )
    else:
        warnings.append("No camera stabilization. Use fixed-camera footage.")
    try:
        fps = float(options.get("fps", video.get(cv.CAP_PROP_FPS)))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Supply a positive fps or decodable video")
        for _ in range(start):
            if not video.grab():
                raise ValueError("first_frame beyond video")
        ok, first = video.read()
        if not ok:
            raise ValueError("Cannot decode start frame")
        H = None
        if "calibration_px" in options or "calibration_m" in options:
            p = _points(options["calibration_px"], 4, first)
            m = _points(options["calibration_m"], 4)
            H = cv.getPerspectiveTransform(p, m)
            warnings.append(
                "Speeds apply only to the calibrated plane. Camera movement and parallax bias them."
            )
        xy = _points([options["point"]], 1, first)
        track = [xy[0]]
        stable = [xy[0]]
        if stabilize:
            anchors = options["stabilize_px"]
            if not 4 <= len(anchors) <= 64:
                raise ValueError("Supply 4–64 stationary stabilization points")
            initial = _points(anchors, len(anchors), first)
            if cv.contourArea(cv.convexHull(initial)) < 0.01 * np.prod(first.shape[:2]):
                raise ValueError("Stabilization points must span at least 1% of the frame")
            xy = np.concatenate((xy, initial))
        gray = _gray(first)
        for i in range(1, limit):
            ok, frame = video.read()
            if not ok:
                break
            nxt = _gray(frame)
            xy = _track(gray, nxt, xy)
            if xy is None:
                warnings.append(f"Track lost at frame {start + i}. Stopped before that frame.")
                break
            if stabilize:
                align, inliers = cv.findHomography(xy[1:], initial, cv.RANSAC, 2.0)
                if align is None or inliers.mean() < 0.8:
                    warnings.append(f"Stabilization lost at frame {start + i}.")
                    break
                point = align @ [*xy[0], 1.0]
                if not np.isfinite(point).all() or abs(point[2]) < 1e-8:
                    warnings.append(f"Unstable projection at frame {start + i}.")
                    break
                stable.append(point[:2] / point[2])
            track.append(xy[0])
            gray = nxt
    finally:
        video.release()

    px = np.asarray(stable if stabilize else track)
    cv.polylines(first, [np.rint(px).astype(np.int32)], False, (50, 220, 255), 2, cv.LINE_AA)
    cv.circle(first, tuple(np.rint(px[0]).astype(int)), 5, (0, 255, 0), -1)
    cv.circle(first, tuple(np.rint(px[-1]).astype(int)), 4, (0, 60, 255), -1)
    files = [_write(out, "path.png", first)]
    details = {"frames": len(track), "fps": fps, "duration_s": (len(track) - 1) / fps}
    fields = ["frame", "seconds", "utc", "x_px", "y_px"]
    details["stabilized"] = stabilize
    if stabilize:
        fields += ["stable_x_px", "stable_y_px"]
    if H is not None:
        fields += ["x_m", "y_m", "speed_m_s"]
        points = _points(options["calibration_px"], 4)
        if any(cv.pointPolygonTest(points, tuple(map(float, pt)), False) < 0 for pt in px):
            warnings.append(
                "Track leaves the calibration region. Distances outside it are extrapolations."
            )
        xyw = np.column_stack([px, np.ones(len(px))]) @ H.T
        if not np.all(np.abs(xyw[:, 2]) > 1e-8) or np.ptp(np.sign(xyw[:, 2])) > 0:
            raise ValueError("Trajectory crosses calibration horizon")
        world = xyw[:, :2] / xyw[:, 2, None]
        speeds = np.linalg.norm(np.diff(world, axis=0), axis=1) * fps
        if len(speeds):
            details["median_speed_m_s"] = float(np.median(speeds))
            details["median_speed_mph"] = float(np.median(speeds) / 0.44704)
            details["distance_m"] = float(speeds.sum() / fps)
    rows = []
    for i, point in enumerate(track):
        seconds = (start + i) / fps
        row = [start + i, seconds, iso(t0 + seconds) if t0 is not None else "", *point]
        if stabilize:
            row.extend(px[i])
        if H is not None:
            row.extend([*world[i], speeds[i - 1] if i else ""])
        rows.append(row)
    write_csv(out / "track.csv", fields, rows)
    files.append("track.csv")
    status = "measured" if len(track) >= 3 else "inconclusive"
    summary = f"Tracked {len(track)} frames."
    if status == "measured" and H is not None:
        summary += f" Median speed {details['median_speed_m_s']:.2f} m/s."
    return _result(status, summary, details, files, warnings)


def _residual(image):
    # Center crop, no resizing. Discard strong gradients and extreme exposures.
    h, w = image.shape[:2]
    y, x = max(0, (h - 1024) // 2), max(0, (w - 1024) // 2)
    gray = _gray(image[y : y + 1024, x : x + 1024]).astype(np.float32)
    blur = cv.GaussianBlur(gray, (5, 5), 1.0)
    dx, dy = np.gradient(blur)
    weight = np.where((gray > 25) & (gray < 235), 1 / (1 + (dx * dx + dy * dy) / 16), 0)
    residual = np.clip(gray - blur, -8, 8)
    residual -= residual.mean(axis=0)
    residual -= residual.mean(axis=1, keepdims=True)
    return residual, blur, weight


def _sensor(path, options, out):
    image = _read(path)
    if min(image.shape[:2]) < 64:
        raise ValueError("Sensor comparison needs images at least 64 px per axis")
    r, signal, weight = _residual(image)
    numer = np.zeros_like(r)
    denom = np.zeros_like(r)
    warnings = [
        "Exploratory noise residuals only. Compression, processing and scene overlap can drive correlations."
    ]
    seen = {hashlib.sha256(image).digest()}
    for p in _files(options):
        ref = _read(p)
        if ref.shape != image.shape:
            warnings.append(f"{p.name} skipped, dimensions differ.")
            continue
        digest = hashlib.sha256(ref).digest()
        if digest in seen:
            warnings.append(f"{p.name} skipped, duplicate image.")
            continue
        seen.add(digest)
        noise, light, reliability = _residual(ref)
        numer += noise * light * reliability
        denom += light**2 * reliability
    template = signal * numer / np.maximum(denom, 1)
    keep = (weight > 0.4) & (denom > 1000)
    n = len(seen) - 1
    details = {"references": n, "usable_pixels": int(keep.sum())}
    if n < 3 or keep.sum() < 2000 or min(r[keep].std(), template[keep].std()) < 1e-5:
        return _result(
            "inconclusive",
            "Insufficient independent frames or noise detail.",
            details,
            [],
            warnings,
        )
    offsets = [0, -24, -16, -8, 8, 16, 24]
    correlations = [
        (x, y, _corr(r[keep], np.roll(template, (y, x), axis=(0, 1))[keep]))
        for x in offsets
        for y in offsets
    ]
    write_csv(out / "offsets.csv", ["x_px", "y_px", "correlation"], correlations)
    details["correlation"] = correlations[0][-1]
    details["max_shifted_correlation"] = max(t[-1] for t in correlations[1:])
    return _result(
        "measured",
        f"Compared noise residuals with {n} distinct reference images.",
        details,
        ["offsets.csv"],
        warnings,
    )


def run(path: Path, options: dict, out: Path) -> dict:
    """Analyze local photographs or a video, preserving the source files."""
    out.mkdir(parents=True, exist_ok=True)
    methods = {"motion": _motion, "landmark": _landmark, "sensor": _sensor, "document": _document}
    return methods[options["operation"]](Path(path), options, out)
