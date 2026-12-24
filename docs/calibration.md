# Testing a grid search against wrong dates

The highest correlation in a month can look impressive even when the recording date is absent. The optional control test measures how strongly traces from an entirely different period match the chosen archive. It can withhold a timestamp that would otherwise pass. It can never turn a weak or ambiguous result into an accepted match.

## Reproduce the experiment

These commands use one-second Great Britain measurements from [NESO](https://www.neso.energy/data-portal/system-frequency-data). The experiment uses February for controls, March as the search target and May for a wrong-month test. The options below reproduce the CPU tensor path. The default NumPy backend also works.

```sh
for m in 02 03 05; do
  traceclock fetch neso --month 2020-$m -o "$m.csv"
  traceclock compile-grid "$m.csv" --nominal 50 -o "$m.npy"
done
traceclock calibrate-grid --grid 03.npy --controls 02.npy --nominal 50 \
  --width 115 --count 256 --device torch-cpu -o controls.json
python benchmarks/grid_controls.py 03.npy 05.npy controls.json --device torch-cpu
```

Use the resulting profile only with the exact grid file and Traceclock version used to make it. The width is the number of rows in the ENF trace, including blank frequency readings, excluding the header. A 120-second clip normally yields 115 rows. Use one batch per width.

```sh
traceclock match-grid a/enf.csv b/enf.csv --nominal 50 --grid 03.npy \
  --calibration controls.json -o matches.csv
traceclock scan interview.mp4 --nominal 50 --grid 03.npy \
  --calibration controls.json -o reviewed
```

In a case, set `options.calibration` for the ENF step. The report records the hash of the profile. Keep the control archive and its source separately. A profile is a trusted input. Its checksum can establish which profile was used, without proving how the person who supplied it selected the controls.

## Decision rule

1. Choose non-overlapping excerpts from the control period using a recorded seed. Reject overlapping calendar coverage between the control and search archives. Preserve gaps.
2. Search each raw excerpt and a five-point smoothed version against the **whole** target. For each, compute the mean of the best score and its margin over the best separated competitor. This equals the best score minus half the runner-up score. A missing competitor contributes zero. Keep the larger statistic per excerpt. The two versions count as a single control.
3. For a case trace with statistic `T`, calculate `(1 + number of controls >= T) / (1 + control count)`. The default control gate requires this fraction to be at most 0.01. With 256 controls, at most one can tie or exceed the query. The basic score, separation and two-half checks still apply.
4. Read the fraction as a diagnostic for that archive, preprocessing and clip length. The procedure does not model all recordings, trial selection across many files, device drift or replay. It gives no posterior probability of a date being correct. Grid samples may remain correlated across excerpts.

## Observed results

Each row below uses 128 excerpts with 115 central samples from a smoothed reference plus independent Gaussian perturbations. Every other trace has eight missing values. The noise levels reuse excerpt locations. The two levels do not constitute 256 independent recordings.

| Source | Noise SD | Standard accepted | With control gate | Wrong acceptances with either rule |
| --- | ---: | ---: | ---: | ---: |
| March within archive | 1.5 mHz | 117 | 115 | 0 |
| March within archive | 8 mHz | 0 | 0 | 0 |
| May outside archive | 1.5 mHz | 0 | 0 | 0 |
| May outside archive | 8 mHz | 0 | 0 | 0 |

All accepted offsets were exact to the second. Two more correct answers were withheld by the gate at low noise. These results offer no evidence that the stricter rule reduced false acceptances in this sample. Keep it optional until field trials justify a default. The development comparison included March positives and April controls. May was reserved for the final negative test. No field recording accuracy follows from this grid-only experiment.

The published profile belongs to v0.3.0. Regenerate it on your installed version using the commands above. The [control values](../benchmarks/results/v0.3/paired.json), [evaluation](../benchmarks/results/v0.3/may.json) and [code](../benchmarks/grid_controls.py) include archive hashes and backend details. Re-run after any reference, width, model, scoring or filter change.

## Second-pass review of noisy traces

In v0.4, newly built profiles save a second array of control scores. For each control this array takes the maximum over the original, smoothed and twice-smoothed excerpts. The ordinary control gate still compares only the original pair. Rebuild earlier profiles with the installed version.

```sh
traceclock match-grid a/enf.csv b/enf.csv --nominal 50 --grid 03.npy \
  --calibration controls.json --review-noisy -o reviewed.csv
traceclock scan interview.mp4 --nominal 50 --grid 03.npy \
  --calibration controls.json --review-noisy -o review
```

Use `"review_noisy": true` alongside `calibration` in a case. An ordinary match is left alone. For an inconclusive trace, a raw score of at least 0.75 and margin of at least 0.08 permit a second search. Each continuous run is filtered separately with weights 0.05, 0.2, 0.5, 0.2, 0.05. Gaps stay blank. Both searches need a separated competitor. Their first-place offsets must agree exactly. The filtered trace must pass the usual decision rule with the expanded control maximum, and both raw halves must pass the 0.55 check.

A surviving lead stays **inconclusive**. Look for `review_only_time` in batch results or `details.noisy_review.lead_time` in JSON. A lead never fills the accepted time, enters the timeline, supplies an anchor or satisfies strict mode. The raw and filtered searches use the same measurements and cannot corroborate one another.

### New draw and June controls

Use the February and March files above, then run the following commands.

```sh
traceclock fetch neso --month 2020-06 -o 06.csv
traceclock compile-grid 06.csv --nominal 50 -o 06.npy
python benchmarks/grid_review.py 03.npy 06.npy controls.json --device torch-cpu
```

The [experiment](../benchmarks/grid_review.py) draws 128 positive windows outside both earlier March draws and 128 negatives from June. Each row reuses these locations. Alternating traces have eight blanks. The last condition uses Gaussian autoregressive noise with lag-one correlation 0.8. Ground truth is exact to the second. A one-second miss counts as an error.

| March perturbation | Exact accepted | Wrong accepted | Extra exact review leads | Wrong review leads | No time offered |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.5 mHz | 114 | 0 | 1 | 0 | 13 |
| 4 mHz | 16 | 0 | 39 | 2 | 71 |
| 8 mHz | 0 | 0 | 2 | 0 | 126 |
| 4 mHz correlated | 27 | 0 | 4 | 0 | 97 |

Both review errors were one second from the planted offset. Every June trace was withheld under every perturbation. These results apply to numerical traces. They do not measure the microphone estimator or establish a general false alarm rate. Compare the [profile](../benchmarks/results/v0.4/paired.json) and [full results](../benchmarks/results/v0.4/june.json) with the separate [field trial](field-enf.md).
