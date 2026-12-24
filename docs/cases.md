# Case guide

Each JSON case is a list of steps executed in order. Paths are relative to the case. Use a new output directory outside your reference galleries.

```json
{
  "title": "Crowd recording and archive broadcast",
  "tolerance_s": 5,
  "analyses": [
    {
      "id": "broadcast",
      "method": "enf",
      "input": "broadcast.wav",
      "options": {"nominal": 60, "reference": "grid.csv"}
    },
    {
      "id": "shared-sound",
      "method": "sync",
      "input": "clip.mp4",
      "anchor": "broadcast",
      "options": {"reference": "broadcast.wav", "feature": "onsets"}
    },
    {
      "id": "flyby",
      "method": "doppler",
      "input": "clip.mp4",
      "options": {
        "reference": "flight.csv", "lat": 38.9, "lon": -77.04,
        "start": "2021-01-06T20:55:00Z", "end": "2021-01-06T21:15:00Z",
        "events": [{"start_s": 0, "end_s": 20, "band_hz": [120, 175]}]
      }
    }
  ]
}
```

Run `traceclock run case.json -o report`. Use times with Z or explicit offsets. Choose each search interval, candidate location and tolerance before inspecting results.

- A step needs `method`, `input` and any required `options`. Give it a unique, simple `id` if another step refers to it. Default IDs are method plus step number, starting at 1. Refer to an earlier output with `@id/filename`.
- An optional `subject` groups results for a common moment. It defaults to the input name. Set `offset_s` if the input begins later than that moment. For a clip starting 15 seconds after the event, Traceclock subtracts 15 from the estimated start before comparison.
- A `group` identifies a common clock and defaults to the method name. Keep sound and light from one grid in the same group. Group rebroadcasts of the same source together. Custom groups are declarations by the analyst.
- A sync step's `anchor` supplies the start time of the same reference file from an earlier accepted match. It inherits the anchor's group. An absent or rejected anchor yields an error. You can also provide `options.start` directly.
- Only the leading candidate of a `match` with a UTC time enters the timeline. A single supplied Doppler time is excluded. Measured contextual curves, metadata, failed and inconclusive runs cannot vote. Within each subject, the maximum spread of adjusted times is compared with `tolerance_s` (default 5). Any excess gives a conflict. Otherwise at least two groups give agreement. This rule neither averages coordinates nor multiplies scores. Check whether the groups really are independent.
- Run the tool only on cases you trust. Each step may read local files, and the report includes the configuration. To repeat a run, keep originals alongside the case, check the SHA-256 manifest and record any preparation steps. Directory manifests cover direct child files.
- Exit 0 means processing completed, including inconclusive evidence. Exit 1 means at least one step errored. Other independent steps still run. Exit 2 indicates a command or case setup error. Check the report for exceptions and warnings.

## Build a provisional grid reference

[Example case](../examples/archive.json) chains two dated ENF exports through `archive` into a search of a third recording. Use this when no utility grid log exists. Supply the first trace as input and 1–11 more paths in `options.references`. All observations must be on UTC whole seconds, one sample per second with gaps allowed.

The method intersects timestamps across every source, splits at gaps and tests consecutive blocks of `block_s` (default 120, minimum 60). It discards tails shorter than 60 seconds. Each pair needs Pearson correlation of at least 0.8 in frequency and 0.55 in four-second changes. Exact duplicate blocks are rejected. `blocks.csv` documents every test. The median of retained frequencies forms `grid.csv`. If no block passes there is no grid output. Dependent searches report missing input.

Supply separate, independently timed sources with long overlap. The algorithm assumes their time axes are correct. Check speed errors, recording sites, grid boundaries, network rebroadcasts and shared equipment. Test on a third known recording before searching an unknown one. Even perfect agreement cannot tell you who operated the equipment.

## Align recordings and traces

`sync` searches for a shorter query wholly inside a reference. It decodes mono audio or reads a CSV with `seconds,value` or `timestamp,value`. The value column may also be named `frequency`. Absolute timestamps on the reference establish the clock. A seconds column can start after zero and is relative to the beginning of that recording.

Use `rate_hz` (positive integer, default 8000 for media, 1 for CSV). Keep numeric samples regularly spaced. In waveform mode, a blank or NaN reference sample excludes every overlapping window. The selected query must be finite. For seismic channels, convert to a uniform sample rate and compatible physical units first. Inspect instrument response and propagation delay. For radio interference, supply corresponding measured traces or the same waveform in independent media.

The default feature is normalized waveform correlation. `"feature": "onsets"` compares spectral changes across 12 bands at about 50 steps per second. It can help when mics sound different. Set `"drift_ppm": [-100, 0, 100]` to test constant clock-rate changes. A positive value stretches the query. No nonlinear speed correction is applied.

Scores are absolute correlations. `polarity` reports sign. The default `min_score` is 0.65, and `min_margin` is 0.08 over the next peak at least `separation_s` away (default half a second or two sample periods, whichever is larger). The reported uncertainty is one sample period, not a confidence interval. `alignment.csv` shows up to 500 standardized samples with the query polarity corrected. `offsets.csv` includes the alternatives. For edited broadcasts, [align intact sections separately](sync-performance.md) using `query_range_s`. The default `min_half_score` of 0.25 tests both halves of the alignment after polarity correction.

## Scheduled events

Use a CSV of `seconds,label` as input and a `timestamp,label` schedule as `options.reference`. Labels are case-sensitive. Use manual observations or the [cue spotter](cues.md). Each compatible pair seeds a possible start. Observations are then aligned in time order to nearby unused schedule entries of that label. Residuals within `tolerance_s` (default 3) receive Gaussian weights. The sum divided by the total number observed gives the score. At least three events, 0.75 total score and a margin above 0.1 against distinct starts are required. Dense or periodic schedules can have many viable alignments.

## Review and verification

Use [preflight](preflight.md) to check configuration before media decoding. With `traceclock run case.json -o review --strict`, validation is automatic. Step outputs are staged and published only when the step completes successfully. The manifest covers the complete report directory. See [how to verify the result](integrity.md).

The clock summary merges groups sharing a byte-identical reference, including transitive dependencies through an anchor. Single-offset comparisons and self-alignment may establish consistency but do not count as independent clocks. Register different encodes of a shared recording in the same group yourself. The [validation plan](validation.md) describes further limitations.
