# Grid storage and narrowband estimation

For a single investigation, use an ordinary [ENF CSV](enf.md). When searching the same grid repeatedly, keep a compiled copy next to the source. Both accept the same `reference` option.

## File contract

- CSV headers are `timestamp,frequency` or `dtm,f`. Timestamps require an explicit offset, except that a bare `dtm` is interpreted as UTC. Standard NESO rows with whole-second timestamps use a block parser. Quoted values, timezone offsets and other supported layouts fall back to the general CSV reader. A missing time or observation cannot supply a grid sample.
- A compiled `.npy` file is a two-column, float64 NumPy array. Column 0 holds POSIX UTC seconds. Column 1 holds frequency in Hz. Use one observation per second, sorted in ascending time. Preserve gaps by omitting missing observations. Never interpolate across a gap simply to extend coverage.
- Both paths reject duplicate or subsecond-spaced rows, non-finite entries and observations more than 2 Hz from the requested nominal grid. CSV rows may arrive unordered and are sorted before validation. Compiled data must already be ordered. NumPy reads it as a read-only memory map with pickle disabled. Validation still touches every block.
- Each absent second splits the timeline into separate search segments. No candidate can span an omitted observation. A file with no gaps can still have an incorrect date, mislabeled grid or a stopped frequency sensor.

Compile CSVs in any order with `traceclock compile-grid march.csv april.csv --nominal 50 -o spring.npy`. Keep intervals disjoint. Adjacent intervals join into one continuous segment when reopened. The [batch search guide](performance.md) shows how to query the archive.

To compile directly with Python, set the input name and nominal frequency for your dataset. Use a new output file and retain the original data, archive URL and checksum.

```python
import numpy as np
from traceclock.enf_io import reference

parts = reference("grid.csv", 50)
with open("grid.npy", "xb") as target:
    np.save(target, parts[0] if len(parts) == 1 else np.concatenate(parts), allow_pickle=False)
```

To reuse it, run `traceclock scan interview.mp4 --grid grid.npy --nominal 50 -o grid-check`.

## Numerical method

For 2 kHz audio, the six-second Hann analysis needs only 169 frequency bins around a candidate harmonic. A direct FFT would compute 48,000. The optimized path mixes the carrier out, divides each tapered window into groups of 80 samples and expands the small phase variation within each group around its midpoint. The 12 Taylor terms produce 12 short Fourier transforms, each 600 points long. These are recombined at the requested bins. The largest phase magnitude inside a group is less than 0.435 radians at the outermost bin. The omitted exponential remainder per unit input is bounded by 0.435¹² / 12!. Roundoff and windowing still contribute error.

Up to 16 neighboring windows share a batch. Other sample rates and complex rolling-shutter traces retain the full Fourier transform. Both routes use the same peak interpolation and contrast checks. [Numerical regressions](../tests/test_enf_io.py) compare all 169 bins to direct transforms for six carrier frequencies, including a partial final batch.

## Local measurements

These CPU timings use a Mac with an Apple M5 Pro, Python 3.12, NumPy 2.5.5 and SciPy 1.18.1. They exclude media decoding, reference downloads, search, hashing and report writing. They measure throughput, without estimating forensic accuracy.

| Operation | v0.1.0 | Optimized |
| --- | ---: | ---: |
| Read and validate March 2020 NESO CSV | 2.080 s | 0.300 s |
| Read and validate the same data as a memory map | — | 0.012 s |
| Estimate one harmonic in ten minutes of numerical samples | 0.211 s | 0.029 s |

Reference figures are medians of three wall-clock calls with files in the local filesystem cache. Both loaders and the compiled file returned identical arrays for all 2,678,400 rows of [March 2020 Great Britain data](https://www.neso.energy/data-portal/system-frequency-data/march_2020_-_historic_frequency_data).

For the extraction measurement, take the median over four carrier/harmonic pairs, (50,1), (50,2), (60,3) and (60,6). Each call uses a length-1,200,000 numerical vector with t in seconds at 2,000 Hz, a cosine of 2π × (nominal × harmonic × t + 0.1 sin(t)), and 0.3 times a standard-normal vector from NumPy default_rng(25). Across those cases, the largest absolute frequency difference from v0.1.0 was below 10⁻¹³ Hz. Timing depends on CPU, BLAS, concurrent work and cache state.
