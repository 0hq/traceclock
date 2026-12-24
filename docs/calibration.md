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
