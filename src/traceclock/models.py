"""Explicit installation of fixed model artifacts. Analysis never downloads weights."""

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen


@dataclass(frozen=True)
class Asset:
    source: str
    size: int
    sha256: str

    @property
    def url(self):
        return "https://huggingface.co/" + self.source


_DINO = "facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/"
_AST = "MIT/ast-finetuned-audioset-10-10-0.4593/resolve/f826b80d28226b62986cc218e5cec390b1096902/"
_DET = "PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/e6f4fa85f00e168c862bc462aebca69eef9b3d3d/"
_REC = "PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/resolve/3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b/"
MODELS = {
    "landmark": {
        "config.json": Asset(
            _DINO + "config.json",
            547,
            "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
        ),
        "preprocessor_config.json": Asset(
            _DINO + "preprocessor_config.json",
            436,
            "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
        ),
        "model.safetensors": Asset(
            _DINO + "model.safetensors",
            88249960,
            "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
        ),
    },
    "sounds": {
        "config.json": Asset(
            _AST + "config.json",
            26763,
            "a93d525511d77e8ecc933d09674b85099815bbbb417c228a4edd655e252fb9ff",
        ),
        "preprocessor_config.json": Asset(
            _AST + "preprocessor_config.json",
            297,
            "8d04ba5a9c6fca5d39d0de2b1fd05ecf79deb589fbba279728bbebac39934231",
        ),
        "model.safetensors": Asset(
            _AST + "model.safetensors",
            346404948,
            "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d",
        ),
    },
    "ocr": {
        "det.onnx": Asset(
            _DET + "inference.onnx",
            4826518,
            "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
        ),
        "rec.onnx": Asset(
            _REC + "inference.onnx",
            7848423,
            "b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f",
        ),
        "rec.yml": Asset(
            _REC + "inference.yml",
            3964,
            "27e91d0582f40168aa218303c76e184bc78fa7a5d105aad0cfbad8458b441067",
        ),
    },
}


def verify(name, directory):
    assets = MODELS[name]
    folder = Path(directory)
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or {p.name for p in folder.iterdir()} != set(assets)
    ):
        raise ValueError(f"Expected exactly the pinned files for {name} in {folder}")
    for filename, asset in assets.items():
        path = folder / filename
        if path.is_symlink() or not path.is_file() or path.stat().st_size != asset.size:
            raise ValueError(f"Invalid model file or size: {filename}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != asset.sha256:
                raise ValueError(f"Model checksum mismatch: {filename}")


def install(name, directory):
    """Stage in a private sibling and expose files only after complete verification."""
    dest = Path(directory)
    if dest.exists() or dest.is_symlink():
        raise ValueError("Choose a new model directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / name
        staging.mkdir()
        for filename, asset in MODELS[name].items():
            with (
                urlopen(asset.url, timeout=120) as response,
                (staging / filename).open("xb") as out,
            ):
                if not response.geturl().startswith("https://"):
                    raise ValueError("Expected HTTPS model download")
                remaining = asset.size
                while remaining:
                    data = response.read(min(remaining, 1 << 20))
                    if not data:
                        raise ValueError(f"Truncated model download: {filename}")
                    out.write(data)
                    remaining -= len(data)
                if response.read(1):
                    raise ValueError(f"Oversize model download: {filename}")
        verify(name, staging)
        if dest.exists() or dest.is_symlink():
            raise ValueError("Choose a new model directory")
        os.rename(staging, dest)
