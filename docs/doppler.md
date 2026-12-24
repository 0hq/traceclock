# Aircraft Doppler curves

Use this analyzer to compare a recorded flyby with archived flight tracks from candidate public places. It assumes a stationary microphone. It does not fetch aircraft positions, detect every plane in a recording, or resolve an arbitrary location from a single pass.

## Set up a comparison

Save a case like this alongside your media and a local CSV. The example coordinates and times illustrate the format.

```json
{
  "analyses": [
    {
      "method": "doppler",
      "input": "airshow.mp4",
      "options": {
        "reference": "tracks.csv",
        "sites": [
          {"lat": 51.150, "lon": -0.190, "alt_m": 60},
          {"lat": 51.160, "lon": -0.210, "alt_m": 60}
        ],
        "start": "2019-05-03T09:40:00Z",
        "end": "2019-05-03T09:41:00Z",
        "step_s": 1,
        "events": [
          {"start_s": 1, "end_s": 23, "band_hz": [280, 510]},
          {"start_s": 45, "end_s": 73, "band_hz": [100, 200]}
        ]
      }
    }
  ]
}
```

Run `traceclock run case.json -o report`. To examine just the recorded tones, remove `reference`. Inspect `doppler_observed.csv` before interpreting a fit.

- **Times.** `start` and `end` bound the UTC start of the entire recording. Omit `end` to test a known start. To compare individual start times, use `times` with an array of timestamps instead. Offsets in `events` are relative to the start of the decoded audio. Check for dubbed sound or a stream offset before comparing to video.
- **Sites.** To test one fixed location, supply `lat`, `lon` and optional `alt_m` directly in `options`. Default altitude is zero. Use decimal degrees and metres with a consistent elevation datum. Uncorrected pressure altitude in feet can spoil a comparison.
- **Events.** Select one sustained tone per distinct aircraft. Mark separate flybys in `events`. Do not mark two harmonics of one engine as independent flybys. With no windows, the analyzer searches for a dominant tone over the entire clip using `band_hz` (default 60–1200 Hz). Each pass needs at least 12 accepted samples over at least 5 seconds, with roughly 4% or more pitch variation and a reasonably smooth curve.
- **Size.** Limit the archive to relevant flights and minutes. The product of sites, start times, events and flights must be at most one million. At most 100,000 start times are allowed.

### Flight track format

Each row is the position of the aircraft **at emission**, with a UTC timestamp or an explicit offset. The following is a header and two sample rows. Supply tracks covering the full events, including time before the first observation for sound propagation.

```csv
flight,time,lat,lon,alt_m
A,2019-05-03T09:39:50Z,51.1490,-0.2190,740
A,2019-05-03T09:39:51Z,51.1490,-0.2178,740
```

Each flight needs distinct timestamps. The optional `flight` column defaults to a single track. Segments separated by more than `max_gap_s` (default 10) cannot be matched across the gap.

### Optional measured input

Replace the media with a CSV of measured tone frequencies at **arrival**. This bypasses the peak picker. Example header and rows follow.

```csv
event,seconds,frequency
1,1.00,436.70
1,1.25,436.20
```

`event` is optional for one pass. Use seconds from the recording start, hertz, and one row per observation. A previous `doppler_observed.csv` works as input.

## Interpretation

1. For audio, half-second Hann windows advance every quarter second. Each contributes its strongest sufficiently prominent peak in the selected band, with sub-bin interpolation. Speech, competing engines, reverberation and switching harmonics can corrupt the curve.
2. Positions are interpolated in Earth-centred coordinates. For distance `r` and sound speed `c`, an emission at `t` arrives at `t + r/c`. Its pitch is multiplied by `1 / (1 + (dr/dt)/c)`. Sound travels at a constant `sound_speed` (default 343 m/s), without wind, stratification or echoes.
3. Fit one constant source pitch per pass by averaging log-frequency residuals. Let `e` denote residual RMS in log Hz after fitting and `s` the standard deviation of observed log Hz. The fit score is `exp(-0.5 * ((e/0.025)^2 + (e/s)^2))`. Engine speed changes, clock drift and track errors can dominate the residual.
4. Each tested site and time gets a maximum-total-score assignment of events to different flights. Flight IDs show one assignment in observed event order. Similar aircraft may be interchangeable. A fit requires mean score at least 0.80 and every assigned event at least 0.65. Compare the observed and fitted curves in `doppler_fit.csv` for the highest ranked candidate.
5. A single pass at multiple proposed sites, or a competing fit within 0.05 at a different site or at least three seconds away, remains inconclusive. Times within three seconds at one site are grouped for display. These thresholds are heuristics. Scores do not give error radii, confidence intervals or probabilities. A single tested hypothesis can show consistency without measuring uniqueness.

The numerical tests in [test_doppler.py](../tests/test_doppler.py) use idealized flight paths, including an independent flat-earth simulation, ambiguous locations, incorrect tracks, silence and noise. Field accuracy depends on recording conditions and the reference archive. Always check unrelated times and known-location recordings before drawing conclusions.
