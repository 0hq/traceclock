# Long-reference synchronization

The [case guide](cases.md#align-recordings-and-traces) describes the basic workflow. The CPU waveform search now calculates sliding Pearson correlations in overlapping blocks with a shared real FFT of the query for each trial speed. A block evaluates up to the larger of 131,072 offsets and one stretched query length. The final query-length overlap ensures complete windows, including offsets on FFT seams. The cue spotter uses the same calculation, checking adjacent samples across block boundaries.

## Search a common excerpt

If two copies have different cuts, set `query_range_s` in `options` to a continuous interval that should fit completely inside the reference. This example searches from second 20 up to, but excluding, second 40 of the query.

```json
{
  "analyses": [
    {
      "method": "sync", "input": "longer-copy.wav",
      "options": {
        "reference": "shorter-copy.wav",
        "start": "2020-03-23T20:00:00Z",
        "query_range_s": [20, 40],
        "drift_ppm": [-100, 0, 100]
      }
    }
  ]
}
```

The bounds refer to the original query clock, including any CSV `seconds` origin. The selected sample times are at or after the beginning and strictly before the end. Bounds are clipped to the available samples. Inspect `details.query_interval_s` for the effective range. The whole input is decoded before selection.

The reported offset and UTC timestamp estimate the start of the **uncropped** recording. If seconds 20–40 line up with seconds 5–25 of the reference at normal speed, the offset is −15 seconds, hence 19:59:45 UTC in this example. With clock drift, the method subtracts the selected start scaled by the winning stretch factor. The alignment CSV keeps original query timestamps. Do not apply another `offset_s` correction for the crop itself. An edit before the interval can invalidate this extrapolation. Test multiple intervals independently.

## Interpreting an alignment

- The search keeps a heap of block winners and revisits promising blocks to find the eight strongest separated offsets. Suppression compares offsets across all tested speeds on the common recording time axis. A broad shoulder beyond the exclusion distance can now compete with a peak. The number of offsets evaluated across distinct drift hypotheses is reported as `tested_offsets`, including positions skipped because of blanks.
- A brief transient can produce a strong correlation between otherwise unrelated recordings. Each half of the winning alignment must also have a signed correlation of at least `min_half_score` (default 0.25) after correcting polarity at the original winning lag and speed. Set it to zero to inspect results without the gate. Both values appear in `half_correlations`. The halves are diagnostic checks on the same evidence.
- `separation_s` must span at least one sample. The score and margin thresholds must be positive and at most 1. The query can be longer than the reference if at least one tested rate compresses it to fit.
- Supply regularly spaced CSV rows. In waveform mode, blanks and NaN values in the reference exclude overlapping windows. Missing query values or missing values for onset analysis give an inconclusive result. Preserve all time rows. Skipping timestamps, repeated timestamps or gradual timebase errors are rejected. Clock drift trials model a relative difference between two regular clocks.
- The FFT workspace is proportional to the size of a single block plus the query. Memory still includes decoded input arrays, one heap entry per block per trial, and retained cue detections. Onset analysis processes the STFT in chunks of 4,096 frames and retains 12 band powers per frame. Large recordings may still need trimming.

## Reproduce the CPU measurement

This trial compares a 12,000-sample numeric trace with a 5,000,000-sample reference. It includes search, scoring, candidate ranking and CSV output. An in-memory reader replaces decoding, and the benchmark excludes file hashing, HTML rendering and network activity. The reference starts as float64. Real media may use different dtypes and take longer to decode. These are host CPU results for one test, with no inference about GPU performance or field accuracy.

| Implementation | Five warm timings (ms) | Median (ms) | Peak process RSS (MiB) |
| --- | --- | ---: | ---: |
| v0.1.0 wheel | 349.82, 379.92, 350.26, 360.85, 356.27 | 356.27 | 578.98 |
| Block search | 137.40, 134.52, 129.44, 117.47, 112.40 | 129.44 | 172.13 |

On an Apple M5 Pro, macOS arm64, Python 3.12.16, NumPy 2.5.5 and SciPy 1.18.1, the median improved by 2.75× and peak process RSS fell by 70%. Both implementations returned 3145.72 seconds, polarity −1 and score 0.99980437653. The benchmark excludes the first iteration from the median. Peak RSS includes interpreter startup and warm-up.

Save the following as `probe.py` outside the checkout. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python probe.py` in a fresh process per version with matching dependencies. For the baseline, install the [v0.1.0 wheel](https://github.com/0hq/traceclock/releases/tag/v0.1.0) in a separate environment or prepend the downloaded wheel file to `PYTHONPATH`. Check the printed import path.

```python
import resource
import statistics
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from traceclock import sync

print(sync.__file__)
rng = np.random.default_rng(42)
ref = rng.standard_normal(5_000_000)
query = -ref[3_145_720:3_157_720] + rng.normal(scale=0.02, size=12_000)


def sample(path, rate):
    return ref if str(path) == "reference" else query


times = []
with TemporaryDirectory() as out, patch.object(sync, "audio", side_effect=sample):
    for _ in range(6):
        t = time.perf_counter()
        r = sync.run(Path("query"), {"reference": "reference", "rate_hz": 1000}, Path(out))
        times.append(time.perf_counter() - t)
        top = r["candidates"][0]
        assert r["status"] == "match" and top["polarity"] == -1 and top["offset_s"] == 3145.72
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(times, statistics.median(times[1:]), rss / (2**20 if sys.platform == "darwin" else 1024), top)
```

The [regression tests](../tests/test_sync_long.py) check every window against direct Pearson calculations, compare multi-rate peak ranks with exhaustive enumeration, place templates on block seams, verify the FFT size bound and exercise missing samples, repeated windows, single transient false positives and clock drift.

## Comparing broadcast copies

We used two non-overlapping intervals of the [Downing Street recording](https://www.youtube.com/watch?v=jK8vjgVlc8A) of the March 2020 UK lockdown address. We compared the AAC stream against three references at 4,000 samples per second with no speed adjustment. The offset is the reference time corresponding to zero in the query. Scores are normalized waveform correlations.

| Reference | Offset from seconds 20–125 | Offset from seconds 220–330 | Scores |
| --- | ---: | ---: | ---: |
| Downing Street, Opus | −0.03625 s | −0.03625 s | 0.9957 / 0.9952 |
| [BBC](https://www.youtube.com/watch?v=vJycNmK7KPk), Opus | +10.498 s | +10.498 s | 0.9586 / 0.9598 |
| [ITV](https://www.youtube.com/watch?v=Haaq59UpINI), AAC | −0.103 s | −0.103 s | 0.9971 / 0.9960 |

For these encodes, second 20 in the query lines up with second 30.498 in the BBC copy. Searching the entire query worked for the BBC but failed for the two shorter references. The separated intervals gave consistent offsets in all three cases. Re-encoding, padding, trims or subsequent edits may change those offsets.

A separate 50 Hz audio ENF check found only 3 usable estimates out of 391 in the BBC file and none out of 377, 370 and 368 in the ITV, Downing Street and LBC files. All four were inconclusive before archive matching. Waveform alignment established relative timing only. These copies share source material, so agreement cannot establish the recording's absolute UTC time.
