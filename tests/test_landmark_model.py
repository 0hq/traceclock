"""Evidence gates with no mandatory network, GPU or model dependencies."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from traceclock import landmark_model, models, vision
from traceclock.cli import main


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
        ({"embedding_cache": "cache.tcidx"}, "retriever"),
        ({"retriever": "sift", "embedding_cache": "cache.tcidx"}, "retriever"),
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
    with pytest.raises(ValueError):
        landmark_model.index_gallery(opts["reference"], bad, tmp_path / "index")
    assert not (tmp_path / "index").exists()


def test_identical_pixels_do_not_establish_an_independent_match(tmp_path):
    path, opts = gallery(tmp_path)
    # A copy with different encoding and a confident but unverified location label.
    origin = opts["reference"] / "mosaic.png"
    assert cv.imwrite(str(origin), cv.imread(str(path)))
    (opts["reference"] / "locations.csv").write_text("filename,lat,lon\nmosaic.png,5,6\n")
    result = vision.run(path, opts, tmp_path / "out")
    assert result["status"] == "inconclusive"
    assert result["candidates"][0]["query_duplicate"]
    assert any("identical pixels" in w for w in result["warnings"])


@pytest.fixture
def encoder(monkeypatch):
    # Give every photo a maximal similarity, including the blank reference.
    calls = []

    def encode(images):
        count = sum(1 for _ in images)
        calls.append(count)
        return np.eye(1, 384, dtype=np.float32).repeat(count, axis=0)

    monkeypatch.setattr(landmark_model, "_encoder", lambda *_: (encode, {"device": "cpu"}))
    return calls


def build_cache(tmp_path, **options):
    path, opts = gallery(tmp_path)
    opts.update(model_dir=tmp_path / "model", embedding_cache=tmp_path / "cached.tcidx")
    meta = landmark_model.index_gallery(
        opts["reference"], opts["model_dir"], opts["embedding_cache"], **options
    )
    return path, opts, meta


def test_cache_infers_only_query_and_still_requires_geometry(tmp_path, encoder, monkeypatch):
    path, opts, meta = build_cache(tmp_path, batch_size=2)
    assert encoder == [2, 1]
    cache = opts["embedding_cache"]
    data = cache.read_bytes()
    assert hashlib.sha256(data).hexdigest() == meta["cache_sha256"]
    assert meta["gallery_size"] == 3
    # Moving the gallery and correcting a label do not change the descriptors.
    refs = opts["reference"] = opts["reference"].rename(tmp_path / "moved")
    (refs / "locations.csv").write_text("filename,lat,lon\nmosaic.png,49,-122\n")
    with monkeypatch.context() as m:
        m.setattr(vision, "_read", lambda *_: pytest.fail("Preflight decoded an image"))
        m.setattr(landmark_model, "_encoder", lambda *_: pytest.fail("Preflight loaded a model"))
        assert landmark_model.verify_cache(refs, cache) == meta
    cache.chmod(0o400)
    full = vision.run(path, opts, tmp_path / "full")
    assert encoder == [2, 1, 1]
    assert full["status"] == "match"
    assert full["details"]["embedding_cache"] == meta
    assert full["candidates"][0]["lat"] == 49
    assert full["candidates"][0]["retrieval_rank"] == 2
    result = vision.run(path, dict(opts, top_k=2), tmp_path / "partial")
    assert result["status"] == "inconclusive" and result["candidates"]
    assert encoder == [2, 1, 1, 1]
    rank = json.loads((tmp_path / "partial" / "retrieval.json").read_text())
    assert [row["geometry"] for row in rank] == ["rejected", "candidate", "unchecked"]
    # A gallery member used as the query is excluded before top_k is applied.
    result = vision.run(refs / "blank.png", dict(opts, top_k=2), tmp_path / "self")
    assert result["status"] == "inconclusive" and not result["candidates"]
    assert not result["details"]["partial_gallery"]
    rank = json.loads((tmp_path / "self" / "retrieval.json").read_text())
    assert [row["reference"] for row in rank] == ["mosaic.png", "noise.png"]
    assert cache.read_bytes() == data


@pytest.mark.parametrize("change", ["rename", "remove", "add", "edit", "swap"])
def test_cache_requires_exact_gallery_content(tmp_path, encoder, change):
    path, opts, _ = build_cache(tmp_path)
    root, cache = opts["reference"], opts["embedding_cache"]
    source = root / "mosaic.png"
    if change == "rename":
        source.rename(root / "other.png")
    elif change == "remove":
        source.unlink()
    elif change == "add":
        shutil.copyfile(source, root / "other.png")
    elif change == "swap":
        other = root / "blank.png"
        a, b = source.read_bytes(), other.read_bytes()
        source.write_bytes(b)
        other.write_bytes(a)
    else:
        original = source.stat()
        raw = source.read_bytes()
        source.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
    with pytest.raises(ValueError, match="Stale embedding cache"):
        landmark_model.verify_cache(root, cache)
    with pytest.raises(ValueError, match="Stale embedding cache"):
        vision.run(path, opts, tmp_path / "stale")
    assert not list((tmp_path / "stale").iterdir())


@pytest.mark.parametrize("asset", list(models.MODELS["landmark"]))
def test_cache_requires_pinned_model_and_processor(tmp_path, encoder, asset, monkeypatch):
    _, opts, _ = build_cache(tmp_path)
    current = models.MODELS["landmark"][asset]
    changed = models.Asset(current.source, current.size, "0" * 64)
    monkeypatch.setitem(models.MODELS["landmark"], asset, changed)
    with pytest.raises(ValueError, match="Stale embedding cache"):
        landmark_model.verify_cache(opts["reference"], opts["embedding_cache"])


def test_cache_rejects_corrupt_or_invalid_rows(tmp_path, encoder):
    _, opts, _ = build_cache(tmp_path)
    root, cache = opts["reference"], opts["embedding_cache"]
    raw = cache.read_bytes()
    header, _, data = raw.partition(b"\n")
    for bad in (
        b"invalid",
        b"{" * 100_000,
        raw[:1000],
        raw[:-1],
        raw + b"extra",
        raw.replace(b'"cpu"', b'"gpu"'),
        raw[:-33] + bytes([raw[-33] ^ 1]) + raw[-32:],
    ):
        cache.write_bytes(bad)
        with pytest.raises(ValueError, match="cache"):
            landmark_model.verify_cache(root, cache)
    for invalid in (0, 2, np.nan, np.inf):
        # Recompute the digest to test validation beyond a simple checksum.
        body = header + b"\n" + np.array([invalid], dtype="<f4").tobytes() + data[4:-32]
        cache.write_bytes(body + hashlib.sha256(body).digest())
        with pytest.raises(ValueError, match="descriptor"):
            landmark_model.verify_cache(root, cache)


def test_cache_publication_and_path_safety(tmp_path, encoder, monkeypatch):
    _, opts, _ = build_cache(tmp_path)
    root, model, cache = opts["reference"], opts["model_dir"], opts["embedding_cache"]
    link = tmp_path / "link"
    link.symlink_to(cache)
    for dest in (cache, link, root / "cache", model / "cache"):
        with pytest.raises(ValueError, match="embedding cache"):
            landmark_model.index_gallery(root, model, dest)
    with pytest.raises(ValueError, match="embedding_cache"):
        landmark_model.verify_cache(root, link)
    with pytest.raises(ValueError, match="batch_size"):
        landmark_model.index_gallery(root, model, tmp_path / "bad", batch_size=False)
    (root / "alias.jpg").symlink_to(root / "mosaic.png")
    with pytest.raises(ValueError, match="links"):
        landmark_model.verify_cache(root, cache)
    (root / "alias.jpg").unlink()
    original = vision._read

    def mutate(ref):
        im = original(ref)
        if ref.name == "mosaic.png":
            ref.unlink()
        return im

    monkeypatch.setattr(vision, "_read", mutate)
    with pytest.raises(ValueError, match="changed during indexing"):
        landmark_model.index_gallery(root, model, tmp_path / "staged" / "new")
    assert not list((tmp_path / "staged").iterdir())


@pytest.fixture
def real_model():
    folder = os.environ.get("TRACECLOCK_DINOV2_DIR")
    device = os.environ.get("TRACECLOCK_DINOV2_DEVICE", "cpu")
    if not folder:
        if os.environ.get("TRACECLOCK_DINOV2_DEVICE"):
            pytest.fail("Set TRACECLOCK_DINOV2_DIR for the requested model test")
        pytest.skip("Set TRACECLOCK_DINOV2_DIR for an offline test of the real checkpoint")
    return Path(folder).resolve(), device


def test_indexed_case_cli(tmp_path, real_model, capsys):
    folder, device = real_model
    path, opts = gallery(tmp_path)
    root = opts["reference"]
    cache = tmp_path / "gallery.tcidx"
    output = tmp_path / "review"
    case, report = output / "case.json", output / "report"

    def cli(*args):
        return main([str(arg) for arg in args])

    assert (
        cli(
            "index-gallery",
            root,
            "--model-dir",
            folder,
            "--device",
            device,
            "--batch-size",
            2,
            "-o",
            cache,
        )
        == 0
    )
    metadata = json.loads(capsys.readouterr().out)
    assert metadata["cache_sha256"] == hashlib.sha256(cache.read_bytes()).hexdigest()
    assert (
        cli(
            "scan",
            path,
            "--gallery",
            root,
            "--landmark-model",
            folder,
            "--model-device",
            device,
            "--embedding-cache",
            cache,
            "-o",
            output,
        )
        == 0
    )
    assert cli("validate", case) == 0
    assert cli("verify", report, "--case", case) == 0
    data = json.loads((report / "report.json").read_text())
    options = next(j["options"] for j in data["case"]["analyses"] if j["method"] == "landmark")
    assert (output / options["embedding_cache"]).resolve() == cache.resolve()
    assert data["inputs_sha256"][options["embedding_cache"]] == metadata["cache_sha256"]
    scene = next(r for r in data["results"] if r["method"] == "landmark")
    assert scene["details"]["embedding_cache"] == metadata
    assert scene["status"] == "match" and scene["candidates"][0]["reference"] == "mosaic.png"

    raw = cache.read_bytes()
    cache.write_bytes(raw[:-1])
    assert cli("verify", report, "--case", case) == 2
    assert "Source changed" in capsys.readouterr().err
    cache.write_bytes(raw)
    (root / "mosaic.png").unlink()
    assert cli("validate", case) == 2
    assert "Stale embedding cache" in capsys.readouterr().err
    stale = tmp_path / "stale"
    assert cli("run", case, "-o", stale) == 1
    results = json.loads((stale / "report.json").read_text())["results"]
    failure = next(r for r in results if r["method"] == "landmark")
    assert failure["status"] == "error" and "Stale embedding cache" in failure["summary"]
    assert failure["artifacts"] == [] and failure["candidates"] == []


def test_pinned_dinov2(tmp_path, real_model):
    folder, device = real_model
    path, opts = gallery(tmp_path)
    opts.update(model_dir=folder, device=device, batch_size=2)
    full = vision.run(path, opts, tmp_path / "full")
    assert full["details"]["backend"]["device"] == ("cpu" if device == "torch-cpu" else device)
    assert len(full["details"]["weights_sha256"]) == 64
    assert len(full["details"]["model_revision"]) == 40
    assert full["status"] == "match" and full["candidates"][0]["reference"] == "mosaic.png"
    rank = json.loads((tmp_path / "full" / "retrieval.json").read_text())
    assert rank[0]["reference"] == "mosaic.png"
    assert len(rank) == 3 and all(-1 <= r["cosine"] <= 1 for r in rank)
    root = opts["reference"]
    cache = tmp_path / "index.tcidx"
    landmark_model.index_gallery(root, folder, cache, device=device, batch_size=2)
    cached = vision.run(path, dict(opts, embedding_cache=cache), tmp_path / "cached")
    assert cached["status"] == "match"
    assert cached["candidates"][0]["reference"] == "mosaic.png"
    indexed = json.loads((tmp_path / "cached" / "retrieval.json").read_text())
    assert [r["reference"] for r in indexed] == [r["reference"] for r in rank]
    assert [r["cosine"] for r in indexed] == pytest.approx([r["cosine"] for r in rank], abs=1e-5)
    duplicate = root / "duplicate.png"
    shutil.copyfile(root / "mosaic.png", duplicate)
    ambiguous = vision.run(path, opts, tmp_path / "ambiguous")
    assert ambiguous["status"] == "inconclusive" and len(ambiguous["candidates"]) == 2
    assert ambiguous["details"]["geometric_margin"] == 0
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
