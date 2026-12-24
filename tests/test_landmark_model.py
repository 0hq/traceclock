"""Evidence gates with no mandatory network, GPU or model dependencies."""

import json
import os
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from traceclock import landmark_model, vision


def gallery(tmp_path):
    rng = np.random.default_rng(3241)
    board = np.full((340, 480, 3), (195, 225, 235), dtype=np.uint8)
    for _ in range(190):
        pt = rng.integers([20, 20], [460, 320]).tolist()
        color = rng.integers(0, 176, size=3).tolist()
        cv.circle(board, pt, int(rng.integers(3, 14)), color, -1, cv.LINE_AA)
    query = cv.warpAffine(board, cv.getRotationMatrix2D((240, 170), 7, 1.18), (450, 320))
    root = tmp_path / "gallery"
    root.mkdir()
    source = tmp_path / "rotated.jpg"
    assert cv.imwrite(str(source), query, [cv.IMWRITE_JPEG_QUALITY, 83])
    assert cv.imwrite(str(root / "mosaic.png"), board)
    other = rng.integers(0, 256, size=board.shape, dtype=np.uint8)
    assert cv.imwrite(str(root / "noise.png"), other)
    assert cv.imwrite(str(root / "blank.png"), np.full_like(board, 122))
    return source, {"operation": "landmark", "reference": root}


def unrelated_first(query, refs, options):
    # Force the wrong result to win the embedding stage.
    return [(p, 1.0 if p.name == "blank.png" else 0.2) for p in refs], {"model": "fixture"}


def test_rank_cannot_override_geometry_or_conceal_unchecked_alternatives(tmp_path, monkeypatch):
    path, opts = gallery(tmp_path)
    opts["model_dir"] = tmp_path
    monkeypatch.setattr(landmark_model, "rank", unrelated_first)
    out = tmp_path / "full"
    result = vision.run(path, opts, out)
    assert result["status"] == "match"
    assert result["candidates"][0]["reference"] == "mosaic.png"
    assert result["candidates"][0]["retrieval_rank"] == 2
    audit = json.loads((out / "retrieval.json").read_text())
    assert audit[0]["geometry"] == "rejected" and audit[0]["cosine"] == 1
    result = vision.run(path, dict(opts, top_k=2), tmp_path / "partial")
    assert result["details"]["partial_gallery"]
    assert result["status"] == "inconclusive" and result["candidates"]
    assert result["details"]["geometry_checked"] == 2
    (opts["reference"] / "mosaic.png").unlink()
    result = vision.run(path, opts, tmp_path / "unrelated")
    assert result["status"] == "inconclusive" and not result["candidates"]


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"retriever": "unknown"}, "retriever"),
        ({"retriever": "sift", "model_dir": "."}, "retriever"),
        ({"retriever": "dinov2"}, "model_dir"),
        ({"model_dir": ".", "batch_size": 0}, "batch_size"),
        ({"model_dir": ".", "batch_size": 33}, "batch_size"),
        ({"model_dir": ".", "top_k": 1}, "top_k"),
    ],
)
def test_invalid_options(tmp_path, options, reason):
    path, opts = gallery(tmp_path)
    with pytest.raises(ValueError, match=reason):
        vision.run(path, dict(opts, **options), tmp_path / "out")


def test_reject_conflicting_reference_labels(tmp_path):
    path, opts = gallery(tmp_path)
    (opts["reference"] / "locations.csv").write_text(
        "filename,lat,lon\nmosaic.png,49,-122\nmosaic.png,45,-75\n"
    )
    with pytest.raises(ValueError, match="duplicate"):
        vision.run(path, opts, tmp_path / "out")


def test_reject_unverified_local_checkpoint(tmp_path):
    path, opts = gallery(tmp_path)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "model.safetensors").write_bytes(b"invalid")
    with pytest.raises(ValueError):
        vision.run(path, dict(opts, model_dir=bad), tmp_path / "out")


def test_pinned_dinov2(tmp_path):
    folder = os.environ.get("TRACECLOCK_DINOV2_DIR")
    device = os.environ.get("TRACECLOCK_DINOV2_DEVICE", "cpu")
    if not folder:
        if os.environ.get("TRACECLOCK_DINOV2_DEVICE"):
            pytest.fail("Set TRACECLOCK_DINOV2_DIR for the requested model test")
        pytest.skip("Set TRACECLOCK_DINOV2_DIR for an offline test of the real checkpoint")
    path, opts = gallery(tmp_path)
    opts.update(model_dir=Path(folder), device=device, batch_size=2)
    full = vision.run(path, opts, tmp_path / "full")
    assert full["details"]["backend"]["device"] == ("cpu" if device == "torch-cpu" else device)
    assert len(full["details"]["weights_sha256"]) == 64
    assert len(full["details"]["model_revision"]) == 40
    assert full["status"] == "match" and full["candidates"][0]["reference"] == "mosaic.png"
    rank = json.loads((tmp_path / "full" / "retrieval.json").read_text())
    assert rank[0]["reference"] == "mosaic.png"
    assert len(rank) == 3 and all(-1 <= r["cosine"] <= 1 for r in rank)
    root = opts["reference"]
    duplicate = root / "duplicate.png"
    shutil.copyfile(root / "mosaic.png", duplicate)
    ambiguous = vision.run(path, opts, tmp_path / "ambiguous")
    assert ambiguous["status"] == "inconclusive" and len(ambiguous["candidates"]) == 2
    duplicate.unlink()
    (root / "mosaic.png").unlink()
    negative = vision.run(path, opts, tmp_path / "negative")
    assert negative["status"] == "inconclusive" and not negative["candidates"]
    print(
        json.dumps(
            {
                "model": full["details"]["model"],
                "backend": full["details"]["backend"],
                "rotated_crop": rank,
                "duplicate": ambiguous["status"],
                "unrelated": negative["status"],
            },
            allow_nan=False,
        )
    )
