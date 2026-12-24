# Reviewing audio events

The optional `sounds` method uses the [MIT Audio Spectrogram Transformer checkpoint](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/tree/f826b80d28226b62986cc218e5cec390b1096902) to suggest sections worth listening to. It cannot identify a flight or establish a time or location. The model runs locally. Install the `sounds` extra, then fetch the pinned files once.

```sh
python -m pip install -e ".[sounds]"
traceclock models fetch sounds -o models/sounds
traceclock scan recording.mp4 --sounds-model models/sounds --aircraft -o airport
```

Inspect `airport/report/sounds/sound-windows.csv`. The HTML report previews the ten strongest suggestions. The time coordinates are seconds relative to the first decoded audio sample. The final window may overlap its predecessor. Inspect the original and compare an unrelated segment before selecting an interval for a [Doppler search](doppler.md). Do not use the classifier window midpoint as a measured time of closest approach.

## General review

Omit `--aircraft` for ten-second windows, five-second hops and a score threshold of 0.30. The default shortlist includes aircraft, rail, bells, clocks, thunder, sirens and speech. A case can select up to 32 exact AudioSet label names from the verified `config.json`.

```json
{
  "analyses": [{
    "method": "sounds",
    "input": "recording.mp4",
    "options": {
      "model_dir": "models/sounds", "device": "cpu",
      "labels": ["Church bell", "Siren", "Speech"], "hop_s": 5,
      "batch_size": 4, "min_score": 0.3
    }
  }]
}
```

For CUDA, set `device` to `cuda` or `cuda:0` in the step, or use `--model-device cuda` with `scan`. Audio is downmixed to 16 kHz mono. The model produces independent sigmoid scores. These scores are uncalibrated. Near-silent windows and recordings shorter than one second are skipped. The model can miss short events, distant sources and overlapping sounds. The Transformers NumPy preprocessing path can warn about empty mel filters. The report records the backend and filter count. Do not assume equivalence with a different preprocessing stack.

## Aircraft preset

Use `"preset": "aircraft"` instead of a label list. In each five-second window, take the highest of five aircraft-related scores and keep only its label when it reaches 0.01. Include the strongest wind or microphone wind-noise score for review. This deliberately broad screening threshold trades extra listening for fewer missed clips. A wind score is a competing clue and has no automatic veto. The optional `min_score` overrides the preset.

### Measured tradeoff

The [benchmark](../benchmarks/aircraft_review.py) uses eight categories from [Karol Piczak's ESC-50](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6). The dataset's fold assignments keep excerpts from a given source recording together. We used folds 1–3 for choosing a cutoff in 0.01 increments. We maximized recall subject to flagging no more than 5% of negatives on that development split, preferring the higher cutoff on ties. Folds 4 and 5 were then scored separately. No model weights were trained here.

| Five-second clip test | Flagged aircraft | Missed aircraft | Incorrect flags | Rejected negatives |
| --- | ---: | ---: | ---: | ---: |
| Development, selected 0.01 | 47 | 1 | 7 | 137 |
| Held out, selected 0.01 | 30 | 2 | 6 | 90 |
| Held out, 0.30 comparison | 13 | 19 | 0 | 96 |

The 0.01 preset found 16/16 airplane clips and 14/16 helicopter clips. **Six of sixteen wind clips** also triggered it. None of the train, engine, rain, siren or thunderstorm clips did. The held-out false-positive rate of 6.25% exceeded the development target. This sample is small, curated and class-balanced. Performance in long continuous recordings and overlap with foundation-model training material are unknown. The 0.30 comparison uses five-second windows for both policies. It is not a test of ten-second general mode.

Reproduce the [measured counts](../benchmarks/results/v0.3/aircraft.json) using a separate local ESC-50 checkout at the revision above, subject to the dataset's terms. No audio or weights are distributed. The CPU run used Transformers 4.57.6, NumPy preprocessing and PyTorch 2.16.0.

```sh
python benchmarks/aircraft_review.py /path/to/ESC-50 models/sounds
```

### CUDA reproducibility

On a B300 in v0.3.0, a repeated input passed alone and in a pair produced a maximum label difference of 0.0000522. This exceeded the regression tolerance. Starting in v0.3.1, CUDA still groups feature preparation and transfers but runs each window through the classifier separately. The model sees a consistent shape, even at the last partial batch. This favors reproducibility over maximum GPU throughput. CPU inference remains batched. Compare scores on the same hardware and software stack. Cross-device bitwise identity is not guaranteed.
