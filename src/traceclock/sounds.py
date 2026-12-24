"""Shortlist intervals for review with a local Audio Spectrogram Transformer."""

import json
from pathlib import Path

import numpy as np

from .core import result, write_csv
from .media import audio
from .models import MODELS, verify
from .search import check_device

_RATE = 16000
_SECONDS = 10
AIRCRAFT = (
    "Aircraft",
    "Aircraft engine",
    "Jet engine",
    "Helicopter",
    "Fixed-wing aircraft, airplane",
)
WIND = ("Wind", "Wind noise (microphone)")
# Frozen on ESC-50 folds 1–3. Keep all screen hits for manual review.
AIRCRAFT_SCREEN = 0.01
AIRCRAFT_PRIORITY = 0.07
_LABELS = AIRCRAFT + (
    "Train",
    "Train whistle",
    "Train horn",
    "Church bell",
    "Bell",
    "Clock",
    "Thunder",
    "Thunderstorm",
    "Siren",
    "Speech",
)


def aircraft_decision(score, wind_score, screen=AIRCRAFT_SCREEN):
    """Triage a broad screen hit. Equal competing wind scores count as ambiguous."""
    if score < screen:
        return "below_screen"
    if wind_score >= score:
        return "wind_ambiguous"
    if score < AIRCRAFT_PRIORITY:
        return "weak"
    return "priority"


def aircraft_scores(values, ids):
    """Pair each strongest score with its original AudioSet label."""
    label = max(AIRCRAFT, key=lambda name: values[ids[name]])
    wind = max(WIND, key=lambda name: values[ids[name]])
    return label, float(values[ids[label]]), wind, float(values[ids[wind]])


def validate_scores(scores, batch_size, num_labels):
    if (
        not isinstance(scores, np.ndarray)
        or scores.shape != (batch_size, num_labels)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("Invalid sound model output")


def _probabilities(model, features, individual):
    # CUDA matrix kernels can change reduction order as the batch shrinks.
    # Keep the forward shape identical even in a partially filled last batch.
    if individual:
        import torch

        return torch.cat([model(row).logits.sigmoid() for row in features.split(1)], dim=0)
    return model(features).logits.sigmoid()


def _load(folder, device):
    verify("sounds", folder)
    info = check_device(device)
    try:
        import torch
        import transformers
        from safetensors.torch import load_file
        from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification
    except ImportError as exc:
        raise ValueError("Install traceclock[sounds] for audio event review") from exc
    processor = ASTFeatureExtractor.from_dict(
        json.loads((folder / "preprocessor_config.json").read_text())
    )
    config = ASTConfig.from_dict(json.loads((folder / "config.json").read_text()))
    with torch.device("meta"):
        model = ASTForAudioClassification(config)
    model.load_state_dict(load_file(folder / "model.safetensors"), assign=True, strict=True)
    info.update(
        torch_version=str(torch.__version__),
        transformers=transformers.__version__,
        feature_extractor="numpy" if hasattr(processor, "mel_filters") else "torchaudio",
        weights_sha256=MODELS["sounds"]["model.safetensors"].sha256,
    )
    if hasattr(processor, "mel_filters"):
        info["empty_mel_filters"] = int(
            np.count_nonzero(np.max(processor.mel_filters, axis=0) == 0)
        )
    individual = device.startswith("cuda")
    info["inference_mode"] = "single-window" if individual else "batched"
    model.eval().to(device)

    def infer(batch):
        with torch.inference_mode():
            inputs = processor(batch, sampling_rate=_RATE, return_tensors="pt")
            features = inputs.input_values.to(device)
            return _probabilities(model, features, individual).cpu().numpy()

    return config.label2id, infer, info


def run(path, options, out):
    """Mark promising windows only. Never generate an absolute time or identify a flight."""
    aircraft = options.get("preset") == "aircraft"
    if "preset" in options and (not aircraft or "labels" in options):
        raise ValueError("Use preset aircraft or explicit labels")
    labels = list(AIRCRAFT) if aircraft else options.get("labels", list(_LABELS))
    seconds = 5 if aircraft else _SECONDS
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(x, str) and x for x in labels)
        or len(set(labels)) != len(labels)
        or len(labels) > 32
    ):
        raise ValueError("Supply 1–32 distinct AudioSet labels")
    threshold = float(options.get("min_score", AIRCRAFT_SCREEN if aircraft else 0.3))
    hop = options.get("hop_s", 5)
    size = options.get("batch_size", 4)
    if (
        not 0 < threshold <= 1
        or type(hop) is not int
        or not 1 <= hop <= seconds
        or type(size) is not int
        or not 1 <= size <= 16
    ):
        raise ValueError(f"Use 0 < min_score <= 1, hop_s 1–{seconds} and batch_size 1–16")
    if not options.get("model_dir"):
        raise ValueError("Supply a local sounds model_dir")
    device = options.get("device", "cpu")
    if device == "torch-cpu":
        device = "cpu"
    ids, infer, backend = _load(Path(options["model_dir"]), device)
    required = (*AIRCRAFT, *WIND) if aircraft else labels
    unknown = [s for s in required if s not in ids]
    if unknown:
        raise ValueError(f"Unknown AudioSet labels: {unknown}")
    samples = audio(path, rate=_RATE)
    chunk = _RATE * seconds
    last = max(0, len(samples) - chunk)
    starts = list(range(0, last + 1, hop * _RATE))
    if last and starts[-1] != last:
        starts.append(last)
    active = [
        i for i in starts if len(samples) >= _RATE and np.max(np.abs(samples[i : i + chunk])) > 1e-5
    ]
    rows = []
    for i in range(0, len(active), size):
        indices = active[i : i + size]
        scores = infer([samples[s : s + chunk] for s in indices])
        validate_scores(scores, len(indices), len(ids))
        for s, values in zip(indices, scores):
            interval = [s / _RATE, min(s + chunk, len(samples)) / _RATE]
            if aircraft:
                label, score, wind, wind_score = aircraft_scores(values, ids)
                decision = aircraft_decision(score, wind_score, threshold)
                if decision != "below_screen":
                    rows.append([*interval, label, score, wind_score, wind, decision])
            else:
                for label in labels:
                    score = float(values[ids[label]])
                    if score >= threshold:
                        rows.append([*interval, label, score])
    out.mkdir(exist_ok=True, parents=True)
    fields = ["start_s", "end_s", "label", "score"]
    shortlist = rows
    details = {}
    caution = []
    summary = (
        f"{len(rows)} sound labels above the review threshold in {len(active)} analyzed windows"
    )
    if aircraft:
        fields.extend(["wind_score", "wind_label", "decision"])
        shortlist = [row for row in rows if row[-1] == "priority"]
        ambiguous = sum(row[-1] == "wind_ambiguous" for row in rows)
        weak = len(rows) - len(shortlist) - ambiguous
        details.update(
            priority_min_score=max(threshold, AIRCRAFT_PRIORITY),
            wind_labels=list(WIND),
            wind_rule="wind_score >= score",
            screened_hits=len(rows),
            priority_windows=len(shortlist),
            wind_ambiguous_windows=ambiguous,
            weak_windows=weak,
        )
        summary = (
            f"{len(shortlist)} priority aircraft cues in {len(active)} analyzed windows. "
            f"CSV also includes {ambiguous} wind-ambiguous and {weak} weak cues."
        )
        caution.append(
            "Wind, vacuum cleaners and washing machines can trigger priority aircraft cues. "
            "Listen for local motors. For higher recall, review all hits in sound-windows.csv."
        )
    write_csv(out / "sound-windows.csv", fields, rows)
    flags = [dict(zip(fields, row)) for row in sorted(shortlist, key=lambda x: -x[3])[:10]]
    if backend.get("empty_mel_filters"):
        caution.append(
            f"The reference feature extractor has {backend['empty_mel_filters']} empty mel filters. Compare runs using the same preprocessing backend."
        )
    return result(
        "measured" if shortlist else "inconclusive",
        summary,
        candidates=flags,
        artifacts=["sound-windows.csv"],
        warnings=caution
        + [
            "Overlapping windows share evidence. Scores are uncalibrated classifier outputs. Listen to the source before using any cue.",
            "A suggested aircraft sound does not identify an aircraft, a recording time or a location.",
        ],
        model="MIT/ast-finetuned-audioset-10-10-0.4593",
        backend=backend,
        min_score=threshold,
        hop_s=hop,
        window_s=seconds,
        labels=labels,
        skipped_windows=len(starts) - len(active),
        **details,
    )
