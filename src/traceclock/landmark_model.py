"""Offline DINOv2 gallery ordering. Only geometry can establish a visual match."""

import json
from pathlib import Path

import numpy as np

from .search import check_device


def _load(directory, device):
    """Verify before parsing. Load a fixed architecture and strict safetensors state."""
    from .models import verify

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


def rank(query, references, options):
    """Return all references in descending cosine order with model provenance."""
    from .models import MODELS
    from .vision import _read

    if not options.get("model_dir"):
        raise ValueError("DINOv2 retrieval requires a local model_dir")
    batch_size = options.get("batch_size", 8)
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError("Use batch_size between 1 and 32")
    device = options.get("device", "cpu")
    if device == "torch-cpu":
        device = "cpu"
    processor, model, backend = _load(Path(options["model_dir"]), device)
    import torch

    def encode(images):
        # Read the same oriented BGR pixels used for SIFT. Convert to RGB for DINOv2.
        # Keep only the cropped tensors for batching. Retaining all decoded
        # originals can exhaust RAM on high-resolution archival scans.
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
        return token / torch.linalg.vector_norm(token, dim=1, keepdim=True)

    ranking = []
    with torch.inference_mode():
        descriptor = encode([query])[0]
        for i in range(0, len(references), batch_size):
            batch = references[i : i + batch_size]
            similarities = (encode(_read(p) for p in batch) @ descriptor).cpu().numpy()
            if not np.isfinite(similarities).all():
                raise RuntimeError("Invalid DINOv2 descriptor")
            ranking.extend(zip(batch, np.clip(similarities, -1, 1).tolist()))
    ranking.sort(key=lambda item: (-item[1], item[0].name))
    weights = MODELS["landmark"]["model.safetensors"]
    return ranking, {
        "model": "facebook/dinov2-small",
        "model_revision": weights.source.split("/")[-2],
        "weights_sha256": weights.sha256,
        "embedding": "L2-normalized CLS, 384 dimensions",
        "batch_size": batch_size,
        "backend": backend,
    }
