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

Use `"preset": "aircraft"` instead of a label list. In each five-second window the model scores Aircraft, Aircraft engine, Jet engine, Helicopter and Fixed-wing aircraft, airplane. The broad screen keeps the strongest label if its score reaches 0.01. The CSV also records the stronger of Wind and Wind noise (microphone) as `wind_label` and `wind_score`.

| CSV decision | Rule, evaluated from top to bottom | Where to look |
| --- | --- | --- |
| `wind_ambiguous` | Wind score equals or exceeds the aircraft score | CSV |
| `weak` | Aircraft score is below 0.07 | CSV |
| `priority` | Aircraft score reaches 0.07 and exceeds the wind score | CSV and up to ten top candidates in the report |

**For the highest recall, inspect all CSV rows.** Starting in v0.4, only priority windows enter the report's candidate list. An `inconclusive` result can contain weak or wind-ambiguous cues. The summary and JSON details count each decision before limiting the preview. A custom `min_score` changes the broad screen cutoff. The priority cutoff is the larger of that value and 0.07. The cutoffs apply to the pinned model and preprocessing used below. The scores cannot be read as probabilities of a flyby.

### Measured tradeoff

The [benchmark](../benchmarks/aircraft_review.py) uses five-second clips from [Karol Piczak's ESC-50](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6). Airplane and helicopter are the two positive categories. The original negatives are train, engine, rain, wind, siren and thunderstorm. The benchmark checks that no source recording occurs in multiple folds or categories.

Both cutoffs were selected on folds 1–3 of these eight categories only. We maximized recall in 0.01 increments, preferring the higher cutoff on ties. The development false-positive budgets were 5% for the broad screen and 2% for priority with the wind rule. No model weights were trained. The benchmark reports the refitted cutoffs separately and evaluates the frozen package defaults on every split.

| Clip set and policy | Aircraft flagged | Aircraft missed | False flags | Negatives rejected |
| --- | ---: | ---: | ---: | ---: |
| Development, broad screen | 47 | 1 | 7 | 137 |
| Development, priority | 42 | 6 | 2 | 142 |
| Folds 4–5, broad screen | 30 | 2 | 6 | 90 |
| Folds 4–5, priority | 23 | 9 | 1 | 95 |

Folds 4–5 had [previously been reported](../benchmarks/results/v0.3/aircraft.json). Their wind errors motivated this work, so the comparison reuses known test data. Of 16 wind clips, six passed the broad screen. Two were wind-ambiguous, three were weak and one still reached priority. The priority list also lost two airplane and five helicopter clips compared with the broad screen. Repeated excerpts can skew clip counts. Counting a source recording once if any of its excerpts was flagged, the broad screen found 21/22 aircraft sources and flagged 5/74 negatives. Priority found 19/22 and flagged 1/74.

For a separate negative check, we reserved 160 clips across all five folds from four additional categories before running the frozen policy. These source recordings were excluded from cutoff selection. The broad screen flagged 48/160 and priority flagged 20/160. All 20 false priority flags came from household appliances, far exceeding the 2% development budget. They involved 19 of 104 source recordings. Check whether a vacuum cleaner, washing machine or similar local motor is audible before interpreting any aircraft cue. We kept both cutoffs unchanged.

| Fresh negative category | Clips | Broad screen flags | Priority flags |
| --- | ---: | ---: | ---: |
| Vacuum cleaner | 40 | 29 | 12 |
| Washing machine | 40 | 17 | 8 |
| Chainsaw | 40 | 1 | 0 |
| Sea waves | 40 | 1 | 0 |

This small curated dataset cannot establish a false-alarm rate per hour. Overlap with model pretraining material is unknown. Before changing the cutoffs, collect independently labeled, continuous field recordings with wind and actual flybys together. Hold out entire sites and recorders. Measure missed flybys, wind errors and review time per recorded hour, including cases with no aircraft.

Reproduce the [measured counts and error cases](../benchmarks/results/v0.4/aircraft.json) with a local ESC-50 checkout at the revision linked above, subject to the dataset's terms. No audio or weights are distributed. The CPU run used Transformers 4.57.6, NumPy preprocessing and PyTorch 2.16.0. Each split's audio digest hashes the concatenation of binary SHA-256 file digests in metadata order. Omit `--challenge` to score only the original eight categories.

```sh
OMP_NUM_THREADS=3 python benchmarks/aircraft_review.py /path/to/ESC-50 models/sounds --challenge
```

### CUDA reproducibility

On a B300 in v0.3.0, a repeated input passed alone and in a pair produced a maximum label difference of 0.0000522. This exceeded the regression tolerance. Starting in v0.3.1, CUDA still groups feature preparation and transfers but runs each window through the classifier separately. The model sees a consistent shape, even at the last partial batch. This favors reproducibility over maximum GPU throughput. CPU inference remains batched. Compare scores on the same hardware and software stack. Cross-device bitwise identity is not guaranteed.
