"""Generate a small reproducible case with known geometry, motion and noise."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np


def generate(folder: Path, models: Path | None = None):
    rng = np.random.default_rng(442)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "gallery").mkdir()
    (folder / "flats").mkdir()
    analyses = []

    def save(name, pixels):
        if not cv.imwrite(str(folder / name), np.clip(pixels, 0, 255).astype(np.uint8)):
            raise OSError(f"Unable to write {name}")

    def add(method, source, **options):
        analyses.append({"method": method, "input": source, "options": options})

    # Known layout on slightly tilted paper. Each exposure has a different
    # bright occluder, so robust registration can recover the page beneath.
    paper = np.full((440, 320), 225, np.uint8)
    cv.putText(paper, "FIELD NOTES", (27, 44), cv.FONT_HERSHEY_SIMPLEX, 0.95, 54, 2, cv.LINE_AA)
    cv.line(paper, (28, 56), (290, 56), 121)
    for row in range(11):
        y = 94 + row * 28
        text = f"SAMPLE {row + 1:02d}     {rng.uniform(0, 100):5.2f} m"
        cv.putText(paper, text, (28, y), cv.FONT_HERSHEY_SIMPLEX, 0.56, 149, 1, cv.LINE_AA)
    save("template.png", paper)
    flat = np.float32([[0, 0], [319, 0], [319, 439], [0, 439]])
    corners = np.array([[141, 35], [485, 72], [514, 496], [76, 464]])
    quads = []
    for i in range(3):
        quad = corners + rng.integers(-8, 9, size=(4, 2))
        quads.append(quad.tolist())
        matrix = cv.getPerspectiveTransform(flat, np.float32(quad))
        photo = cv.warpPerspective(paper, matrix, (600, 550), borderValue=75)
        cv.circle(photo, (215, 127 + 109 * i), 30, 255, -1)
        save(f"page-{i}.png", photo + rng.normal(0, 1.7, photo.shape))
    add(
        "document",
        "page-0.png",
        images=["page-1.png", "page-2.png"],
        corners=quads[0],
        other_corners=quads[1:],
        size=[320, 440],
        reference="template.png",
    )

    # A planar mosaic with a known reference, viewed at a slight angle.
    mosaic = np.full((320, 520, 3), (230, 232, 229), dtype=np.uint8)
    for y in range(10, 320, 20):
        for x in range(10, 520, 20):
            color = rng.integers(16, 220, size=3).tolist()
            cv.circle(mosaic, (x, y), int(rng.integers(4, 11)), color, -1, cv.LINE_AA)
    save("gallery/mosaic.png", mosaic)
    save("gallery/page.png", paper)
    save(
        "detail.png", cv.warpAffine(mosaic, cv.getRotationMatrix2D((260, 160), 9, 1.2), (460, 300))
    )
    add("landmark", "detail.png", reference="gallery")

    # A marker moves 3 pixels/frame at 20 fps across a 10 px/m reference.
    writer = cv.VideoWriter(
        str(folder / "marker.avi"), cv.VideoWriter_fourcc(*"MJPG"), 20, (320, 180)
    )
    if not writer.isOpened():
        raise RuntimeError("MJPEG video output unavailable")
    try:
        for i in range(80):
            frame = np.full((180, 320, 3), (60, 50, 42), dtype=np.uint8)
            cv.rectangle(frame, (10, 20), (310, 160), (155, 164, 170), 1)
            cv.rectangle(frame, (28 + i * 3, 83), (42 + i * 3, 97), (130, 235, 190), -1)
            writer.write(frame)
    finally:
        writer.release()
    add(
        "motion",
        "marker.avi",
        point=[35, 90],
        calibration_px=[[10, 20], [310, 20], [310, 160], [10, 160]],
        calibration_m=[[0, 0], [30, 0], [30, 14], [0, 14]],
    )

    # Known shared multiplicative response plus independent noise.
    response = rng.normal(1, 0.012, (240, 320))
    for i in range(8):
        shot = rng.uniform(112, 191) * response + rng.normal(0, 1.7, response.shape)
        save(f"flats/plate-{i}.png" if i else "query.png", shot)
    add("sensor", "query.png", reference="flats")
    if models:
        analyses[1]["options"]["model_dir"] = os.path.relpath(models / "landmark", folder)
        analyses.insert(
            1,
            {
                "id": "read-page",
                "method": "ocr",
                "input": "@document-1/median.png",
                "options": {"model_dir": os.path.relpath(models / "ocr", folder)},
            },
        )
    case = {"title": "Synthetic visual controls", "analyses": analyses}
    (folder / "case.json").write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New folder for generated inputs")
    parser.add_argument(
        "--models", type=Path, help="Parent of verified landmark and ocr directories"
    )
    args = parser.parse_args()
    generate(args.folder, args.models)
