# Matching electrical network frequency

A powered microphone, appliance, or mains-lit wall can preserve the changing frequency of a power grid. Use a continuous take with two or more minutes of clean signal and a one-second reference from the same synchronous grid. A match suggests a recording or playback time. It does not establish authenticity or a street address.

## Search an archive

For an example using Great Britain's [March 2020 NESO archive](https://www.neso.energy/data-portal/system-frequency-data/march_2020_-_historic_frequency_data), save this as `case.json` alongside your media.

```json
{
  "analyses": [
    {
      "id": "sound",
      "method": "enf",
      "group": "grid",
      "input": "interview.mp4",
      "options": {"mode": "audio", "nominal": 50, "reference": "grid.csv"}
    },
    {
      "id": "light",
      "method": "enf",
      "group": "grid",
      "input": "interview.mp4",
      "options": {
        "mode": "video", "nominal": 50, "reference": "grid.csv",
        "roi": [50, 100, 240, 350]
      }
    }
  ]
}
```

Run `traceclock fetch neso --month 2020-03 -o grid.csv` to get the reference, then `traceclock run case.json -o report`. The two channels share a grid clock. Keep them in the same group. Remove the audio step for a silent clip.

* **Audio** uses the first audio stream, decoded to mono at 2,000 samples per second. The default tests harmonics 1, 2 and 3 and selects one by signal quality before searching the reference. Set `"harmonic": 2` to request 100 Hz on a 50 Hz grid or 120 Hz on a 60 Hz grid. Integer harmonics 1–6 are supported.
* **Six-harmonic audio** is opt-in with `--harmonic-bank` or `"harmonic_bank": true`. Omit `harmonic` for this mode. See the [field results and assumptions](field-enf.md).
* **Video** uses a full frame by default, or a pixel rectangle `[x, y, width, height]` from the top left of the decoded image. Try a stationary, evenly lit patch. The default harmonic is 2. Frame means preserve some aliases, such as a 100 Hz light sampled at 30 frames per second. Aliases close to zero or half the frame rate are ambiguous and rejected.
* **Calibrated rolling shutter** can resolve a 100 Hz light at 25 frames per second, or 120 Hz at 30. Add `"readout_ms": 15.0` only if 15 ms is the measured top-to-bottom scan duration across the entire decoded frame. This differs from exposure time. Use native, unrotated footage with top-to-bottom sensor rows, modest motion and a tall crop. The fit removes fixed texture and a linear row gradient, then projects row means onto sine and cosine patterns at the expected carrier. A crop spanning under 0.65 cycles is rejected.
* **Timing** assumes constant frame rate, an unchanged recording clock and continuous samples. Irregular timestamps cause an error when exposed by the decoder. Duplicated frames, tape-speed drift, automatic exposure, independently timed LEDs, switching supplies and replaced sound can all invalidate results. Account for stream start offsets and edits separately.

## Build a local reference

Use one sample per second in hertz. CSV headers are `timestamp,frequency` or NESO's `dtm,f`. Standard timestamps need UTC or an explicit offset. Bare NESO times are interpreted as UTC. Rows are sorted, duplicates rejected and gaps split the search. No search window bridges a missing reference sample.

```csv
timestamp,frequency
2020-03-01T00:00:00Z,50.071
2020-03-01T00:00:01Z,50.062
2020-03-01T00:00:02Z,50.051
```

For a historical broadcast with an independent start time, omit `reference` and set `start` to export a dated trace. In a second step reference its artifact directly. The dates and filenames below are illustrative.

```json
{
  "analyses": [
    {
      "id": "archive",
      "method": "enf",
      "input": "verified-broadcast.wav",
      "options": {"nominal": 60, "start": "1973-10-01T16:00:00Z"}
    },
    {
      "id": "comparison",
      "method": "enf",
      "input": "unknown-tape.wav",
      "options": {"nominal": 60, "reference": "@archive/enf.csv"}
    }
  ]
}
```

Verify the origin of the broadcast hum with a second simultaneous recording. A tape transfer may introduce its own electrical signature. For erasures or splices, analyze each uninterrupted segment separately. A short or speed-unstable segment may be impossible to date.

## Read the result

The first frequency estimate is centered three seconds after the first sample. Each subsequent estimate advances one second. Without `start`, `enf.csv` contains relative seconds, frequency and local spectral contrast in dB. With `start` it also includes UTC timestamps. Missing estimates are blank. An accepted search produces `enf-match.csv` with the two aligned traces. Its timestamps correspond to window centers. The reported candidate time already accounts for the initial three seconds.

The default estimator uses six-second Hann windows and log-amplitude peak interpolation within ±0.25 Hz of nominal after dividing by the harmonic. It requires at least 14 dB of peak contrast against the local spectral background, 80% valid windows and frequency variation of at least 0.001 Hz standard deviation. Searches need 50 valid windows or more.

The score averages Pearson correlation of the frequencies and correlation of their four-second changes, using a lightly smoothed reference for the changes. A candidate needs a score of at least 0.82, a lead of 0.08 over the best competing window more than six seconds away, and frequency correlation of at least 0.55 in each half. The winner must also pass the same two-half test after limiting outliers. In each half use paired observations only, and clip each series separately to its median plus or minus 3 × 1.4826 times its median absolute deviation. This check can only veto a candidate. See the [field trial](field-enf.md) for the failure that motivated it. These thresholds are experimental. The default three seconds correspond to the half-window, with no statistical coverage guarantee. A wrong grid or incomplete reference may yield an accidental match. Repeat the search on an unused portion of the clip and inspect agreement at the known offset.

## Reproduce an integration check

Use the March 2020 file above. This numerical check assumes perfectly locked clocks and an ideal carrier following actual grid measurements. It exercises the estimator and search, without testing microphone or camera behavior. No media is saved. These are development controls, not estimates of field accuracy.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from traceclock import enf
from traceclock.core import parse_time

segments = enf._reference("grid.csv", 50)
assert len(segments) == 1
ref = segments[0]
assert len(ref) == 2678400

for offset in (1969500, 4672, 33101, 63211, 89401, 1493200):
    hz = ref[offset : offset + 121, 1]
    samples = np.repeat(hz, 2000)[1000:-1000]
    values = np.sin(2 * np.pi * np.cumsum(samples / 2000))
    with TemporaryDirectory() as folder, patch.object(enf, "audio", return_value=values):
        for omit in (False, True):
            data = [ref[:offset], ref[offset + 120 :]] if omit else segments
            with patch.object(enf, "_reference", return_value=data):
                result = enf.run(Path("numeric"), {"reference": "grid.csv"}, Path(folder))
            if omit:
                assert result["status"] == "inconclusive"
            else:
                assert result["status"] == "match"
                assert parse_time(result["candidates"][0]["time"]) == ref[offset, 0]
```
