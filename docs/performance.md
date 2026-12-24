# Searching a month of grid data

## Prepare and search

Keep the original CSV, its download URL and checksum. A compiled archive speeds up repeated searches. It can span multiple adjacent files, and a missing observation splits the search into separate intervals.

```sh
traceclock fetch neso --month 2020-03 -o march.csv
traceclock compile-grid --nominal 50 march.csv -o march.npy
traceclock scan interview.mp4 --nominal 50 --grid march.npy -o interview-check
```

To search earlier `enf.csv` exports, pass one or more filenames. Each needs a `seconds` and a `frequency` column, with one row per second. Leave the frequency blank for a missing observation. The timestamp refers to the **start of the recording**, accounting for the first sample's offset. Blank result times indicate inconclusive evidence. Inspect the score, runner-up and number of windows searched alongside each decision.

```sh
traceclock match-grid a/enf.csv b/enf.csv --grid march.npy --nominal 50 -o matches.csv
```

The NumPy/SciPy backend runs by default. For the optional tensor backend, install a compatible PyTorch build in the same environment. From a source checkout, use `python -m pip install -e ".[dev,torch]"`. Check `torch.cuda.is_available()` before selecting CUDA. Choose a backend with `--device torch-cpu`, `--device cuda` or `--device cuda:0`. In an ENF case, use `"device": "cuda"` inside `options`. Unsupported requests fail explicitly.

Acceleration covers the ENF peak search. The CPU still handles decoding, signal extraction, other forensic methods and reporting. Equal-length traces share work in batches. The tensor path uses double-precision FFTs, reuses query spectra within a block size, keeps overlap for the analysis window and smoothing filter, and returns a short list of candidate peaks. Missing values change which observations contribute at each offset. Each reference segment is searched separately. See the [file format and estimator](enf-io.md) and [acceptance criteria](enf.md).

## Reproduce the B300 trial

The [hardware test script](../benchmarks/b300.sh) checks the driver-reported model, exercises a small CUDA search, runs the full test suite including mandatory GPU tests, and times CPU and CUDA searches. Use an unused results directory. The optional second argument selects a 50 Hz archive. Without it, the trial uses one day of synthetic frequency data.

```sh
bash benchmarks/b300.sh results march.npy
python benchmarks/withheld.py march.npy --device cuda > withheld.json
```

For other GPUs, omit `--require-b300` from the standalone benchmark. Keep the input and query parameters identical when comparing devices.

```sh
traceclock benchmark --grid march.npy --queries 32 --repeats 5 --device cpu -o cpu.json
traceclock benchmark --grid march.npy --queries 32 --repeats 5 --device cuda --require-b300 -o gpu.json
```

## Search times

Measured on one NVIDIA B300 SXM6 AC with an AMD EPYC 9575F host, Linux x86-64, Python 3.12.3, NumPy 2.5.4, PyTorch 2.15.0+cu132, CUDA 13.2 and driver 595.91.07. The test used three OpenMP threads and one OpenBLAS thread. The [March 2020 Great Britain archive](https://www.neso.energy/data-portal/system-frequency-data/march_2020_-_historic_frequency_data) contained 2,678,400 samples. Each query searched 2,678,286 possible starts. Each timing is a median over five warm runs and includes host/device transfers and synchronization. File I/O, imports, one-time CUDA initialization, extraction and result validation are excluded.

| Queries | CPU | B300 | Speedup | B300 peak allocation |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 123.61 ms | 6.52 ms | 19.0× | 226 MiB |
| 8 | 1,246.60 ms | 28.23 ms | 44.2× | 376 MiB |
| 32 | 4,845.67 ms | 96.07 ms | 50.4× | 364 MiB |

The timed benchmark selects 115 consecutive measured frequency values per query, adds Gaussian noise with standard deviation 0.0005 Hz and masks every seventeenth observation in alternate queries. It checks both separated peaks against the NumPy baseline. The highest peak must recover each planted offset. That test measures ranking, independent of the decision thresholds. The [raw results](../benchmarks/results) include all five measurements, device information, peak PyTorch allocation and the compiled archive checksum.

## Would it accept a wrong day?

A [separate control](../benchmarks/withheld.py) chooses 32 disjoint two-minute intervals in the first 24 hours of the same archive, then samples the 115 central observations with noise and gaps. It applies the decision thresholds twice.

| Search | Exact accepted | Incorrect accepted | Inconclusive |
| --- | ---: | ---: | ---: |
| Full month | 30 | 0 | 2 |
| First day removed | 0 | 0 | 32 |

CPU and GPU agreed on all 64 decisions and on both scores rounded to six decimals. The two inconclusive positives had an alternative within the 0.08 margin. With the day removed, the strongest wrong-day score still reached **0.936**. A high peak alone can mislead. The controls reuse recorded grid observations and model simple measurement errors. They cannot establish accuracy on real microphones, videos or unknown grids. See [a broadcast example](sync-performance.md#comparing-broadcast-copies) where time transfer worked but grid dating was inconclusive.

## Missing observations shared across traces

The v0.4 tensor backend groups identical gap patterns within each batch. Each distinct pattern needs one set of reference means and variances per tile. The lag-four changes have their own masks because a change needs two observations. Every trace retains its own numerator and query power. Tests compare both peaks, including boundary positions, with independent CPU searches.

For a local CPU check, we took 16 consecutive 115-sample slices beginning at indices 0, 200, …, 3000 of the March archive and ran `search_many` with three OpenMP threads and PyTorch 2.16.0. The table shows the median of three warm searches after one warmup. These are development-machine timings, with no dedicated resource reservation.

| Gap pattern | Before | After |
| --- | ---: | ---: |
| Eight blanks starting at row 9 on every trace, zero-based | 1.617 s | 0.690 s |
| Same blanks on alternating traces | 1.681 s | 0.974 s |
| Eight blanks at a different position on every trace | 1.504 s | 1.456 s |
| No blanks | 0.605 s | 0.602 s |

Expect the largest savings when masks repeat. The small differences on dense or unique masks may be timing noise. The [GPU benchmark](../src/traceclock/bench.py) includes a mixture of complete traces and one repeated gap pattern.
