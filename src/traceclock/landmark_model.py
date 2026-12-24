"""Offline DINOv2 gallery ordering. Only geometry can establish a visual match."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .models import MODELS, verify
from .search import check_device

_DIM = 384
_HEADER_LIMIT = 4096
_DTYPE = np.dtype("<f4")


def _load(directory, device):
    """Verify before parsing. Load a fixed architecture and strict safetensors state."""
    verify("landmark", directory)
    try:
        import safetensors
        import torch
        import transformers
        from safetensors.torch import load
        from transformers import BitImageProcessor, Dinov2Config, Dinov2Model
    except ImportError as exc:
        raise RuntimeError("Install traceclock[landmark] to use DINOv2 retrieval") from exc

    backend = check_device(device)
    backend.update(
        torch_version=str(torch.__version__),
        transformers_version=transformers.__version__,
        safetensors_version=safetensors.__version__,
    )
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    settings = json.loads((directory / "preprocessor_config.json").read_text(encoding="utf-8"))
    processor = BitImageProcessor.from_dict(settings)
    # No AutoModel, dynamic modules, pickle, or Hub calls during case execution.
    model = Dinov2Model(Dinov2Config.from_dict(config))
    model.load_state_dict(load((directory / "model.safetensors").read_bytes()), strict=True)
    return processor, model.eval().to(device), backend


def _encoder(directory, device):
    device = "cpu" if device == "torch-cpu" else device
    processor, model, backend = _load(Path(directory), device)
    import torch

    @torch.inference_mode()
    def encode(images):
        # Retain only cropped tensors for batching, not full-size archival scans.
        pixels = torch.cat(
            [
                processor(
                    images=np.ascontiguousarray(im[:, :, ::-1]),
                    input_data_format="channels_last",
                    return_tensors="pt",
                )["pixel_values"]
                for im in images
            ],
            dim=0,
        )
        token = model(pixel_values=pixels.to(device)).last_hidden_state[:, 0].float()
        return (token / torch.linalg.vector_norm(token, dim=1, keepdim=True)).cpu().numpy()

    return encode, backend


def _batch_size(value):
    if type(value) is not int or not 1 <= value <= 32:
        raise ValueError("Use batch_size between 1 and 32")
    return value


def _check_vectors(vectors, count):
    if (
        vectors.shape != (count, _DIM)
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid DINOv2 descriptor")


def _batches(references, encode, batch_size):
    from .vision import _read

    for i in range(0, len(references), batch_size):
        batch = references[i : i + batch_size]
        vectors = encode(_read(p) for p in batch)
        _check_vectors(vectors, len(batch))
        yield batch, vectors


def _identity():
    assets = MODELS["landmark"]
    weights = assets["model.safetensors"]
    return {
        "model": "facebook/dinov2-small",
        "model_revision": weights.source.split("/")[-2],
        "weights_sha256": weights.sha256,
        "config_sha256": assets["config.json"].sha256,
        "preprocessor_sha256": assets["preprocessor_config.json"].sha256,
        "embedding": f"L2-normalized CLS, {_DIM} dimensions",
    }


def _snapshot(gallery):
    from .vision import _files

    folder = Path(gallery)
    if folder.is_symlink() or any(
        p.is_symlink() or not (p.is_file() or p.is_dir()) for p in folder.iterdir()
    ):
        raise ValueError("Use an ordinary gallery without links or special files")
    refs = _files({"reference": folder})
    digest = hashlib.sha256()
    for ref in refs:
        with ref.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        digest.update(json.dumps([ref.name, sha]).encode("ascii"))
    return refs, {
        "format": "traceclock-dinov2-v1",
        "gallery_sha256": digest.hexdigest(),
        "gallery_size": len(refs),
        **_identity(),
    }


def _header(metadata):
    return (json.dumps(metadata, sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def index_gallery(gallery, model_dir, output, *, device="cpu", batch_size=8):
    """Compile a new, portable index. Never alter an existing cache or input."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("Choose a new embedding cache file")
    if any(output.resolve().is_relative_to(Path(p).resolve()) for p in (gallery, model_dir)):
        raise ValueError("Choose an embedding cache outside the gallery and model directories")
    batch_size = _batch_size(batch_size)
    refs, identity = _snapshot(gallery)
    encode, backend = _encoder(model_dir, device)
    metadata = dict(identity, backend=backend, batch_size=batch_size)
    header = _header(metadata)
    if len(header) > _HEADER_LIMIT:
        raise ValueError("Embedding cache metadata too large")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "gallery"
        with staged.open("xb") as stream:
            stream.write(header)
            digest = hashlib.sha256(header)
            for _, vectors in _batches(refs, encode, batch_size):
                data = vectors.astype(_DTYPE, copy=False).tobytes()
                stream.write(data)
                digest.update(data)
            checksum = digest.digest()
            stream.write(checksum)
            digest.update(checksum)
        if _snapshot(gallery)[1] != identity:
            raise ValueError("Gallery changed during indexing")
        # Atomic publication. A concurrent writer cannot be overwritten.
        os.link(staged, output)
    return dict(metadata, cache_sha256=digest.hexdigest())


def _scores(batch, vectors, query):
    # Use the same per-row dot product for live and indexed descriptors.
    values = np.einsum("ij,j->i", vectors, query)
    return zip(batch, np.clip(values, -1, 1).tolist(), strict=True)


def _read_cache(gallery, embedding_cache, query=None):
    """Validate a bounded header and fixed-width rows in live gallery order."""
    path = Path(embedding_cache)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected an ordinary embedding_cache file")
    refs, identity = _snapshot(gallery)
    ranking = []
    with path.open("rb") as stream:
        header = stream.readline(_HEADER_LIMIT)
        try:
            metadata = json.loads(header.decode("ascii"))
            if (
                not isinstance(metadata, dict)
                or not isinstance(metadata.get("backend"), dict)
                or not isinstance(metadata["backend"].get("device"), str)
                or _header(metadata) != header
            ):
                raise ValueError
            _batch_size(metadata["batch_size"])
        except (ValueError, KeyError, RecursionError) as exc:
            raise ValueError("Invalid embedding cache header") from exc
        expected = dict(identity, backend=metadata["backend"], batch_size=metadata["batch_size"])
        if _header(expected) != header:
            raise ValueError("Stale embedding cache. Rebuild for this gallery and model.")
        digest = hashlib.sha256(header)
        # Never use untrusted dimensions to size an allocation or follow stored paths.
        for i in range(0, len(refs), 1024):
            batch = refs[i : i + 1024]
            size = len(batch) * _DIM * _DTYPE.itemsize
            data = stream.read(size)
            if len(data) != size:
                raise ValueError("Truncated embedding cache")
            digest.update(data)
            vectors = np.frombuffer(data, dtype=_DTYPE).reshape(len(batch), _DIM)
            _check_vectors(vectors, len(batch))
            if query is not None:
                ranking.extend(_scores(batch, vectors, query))
        checksum = stream.read(digest.digest_size)
        if checksum != digest.digest() or stream.read(1):
            raise ValueError("Embedding cache checksum or size mismatch")
        digest.update(checksum)
    return dict(metadata, cache_sha256=digest.hexdigest()), ranking


def verify_cache(gallery, embedding_cache):
    """Check gallery contents and the entire cache without model imports or decoding."""
    return _read_cache(gallery, embedding_cache)[0]


def rank(query, references, options):
    """Return all eligible references in descending cosine order with provenance."""
    if not options.get("model_dir"):
        raise ValueError("DINOv2 retrieval requires a local model_dir")
    batch_size = _batch_size(options.get("batch_size", 8))
    encode, backend = _encoder(options["model_dir"], options.get("device", "cpu"))
    descriptor = encode([query])
    _check_vectors(descriptor, 1)
    provenance = dict(_identity(), batch_size=batch_size, backend=backend)
    if "embedding_cache" in options:
        metadata, rows = _read_cache(
            options["reference"], options["embedding_cache"], descriptor[0]
        )
        provenance["embedding_cache"] = metadata
        # A query inside the gallery (or a hard link to it) is in the index,
        # but cannot occupy a rank or consume the geometric shortlist.
        eligible = set(references)
        ranking = [row for row in rows if row[0] in eligible]
        if len(ranking) != len(references):
            raise ValueError("Gallery changed during retrieval")
    else:
        ranking = []
        for batch, vectors in _batches(references, encode, batch_size):
            ranking.extend(_scores(batch, vectors, descriptor[0]))
    ranking.sort(key=lambda item: (-item[1], item[0].name))
    return ranking, provenance
