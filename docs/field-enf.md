# Field test of electrical hum in recordings

**Use the default tracker for two-minute clips.** For longer audio, the optional six-harmonic tracker can recover much more of the changing grid signal. A second run on the same audio is a sensitivity check. Both runs share one source and one grid clock.

```sh
traceclock scan original.wav --nominal 50 --grid reference.npy -o standard
traceclock scan original.wav --nominal 50 --grid reference.npy --harmonic-bank -o pooled
```

A case can set `"harmonic_bank": true` in its audio ENF options. Omit `harmonic`. On an audiovisual scan the flag affects only audio. A fixed-harmonic search or a video-only ENF step cannot use this option.

## How the tracker works

The [implementation](../src/traceclock/harmonics.py) works from audio alone before seeing the grid reference. Each second, it measures a six-second window around the first six harmonics and estimates the local spectral background separately for each. It projects the six spectra onto a shared axis extending 180 mHz either side of the nominal frequency at 2 mHz spacing.

For each harmonic, subtract the greater of 5 dB and the strongest local support minus 22 dB. Raise positive differences to the power 1.35 and add them across harmonics. Subtracting a common floor preserves the shape of strong peaks. The 22 dB limit bounds the contribution of a loud competing tone. Support propagates in both directions with an 8 mHz Gaussian kernel and a bounded penalty. Processing uses blocks of 1,024 estimates with 48 seconds of context on each side when available.

A row needs at least 9 dB of local support from one harmonic at the selected frequency. The band endpoints are rejected. Missing observations stay blank. The 80% coverage, 1 mHz variation, score, separation and consistency checks still apply. These thresholds are experimental. The five-second timing allowance for a pooled match follows the evaluation tolerance. It is not a statistical interval. A motor, clock drift or playback can still give misleading evidence.

## Measured results

We used the [ENF-WHU dataset and the authors' reference alignment instructions](https://github.com/ghua-ac/ENF-WHU-Dataset/tree/78ed7f3784949f769f291fc1cb94acd10da6322f). The recordings include phone and voice-recorder audio, plus separately recorded mains signals. Each search is within one supplied daily power record. The result is a relative lag. The dataset does not supply a verified UTC date for this experiment.

We developed the tracker on recordings 001–042, covering 19 daily references. The remaining 88 recordings, 043–130, share nine other daily references. These are repeated conditions on the same recordings. Never add the rows to estimate independent sample size.

| Microphone input | Default within 5 s | Six harmonics within 5 s | Default withheld | Six harmonics withheld |
| --- | ---: | ---: | ---: | ---: |
| Full development recordings | 0/42 | 17/42 | 42 | 25 |
| Full test recordings, 268–696 s | 22/88 | 47/88 | 66 | 41 |
| First 120 s of test recordings | 17/88 | 10/88 | 71 | 78 |
| Last 120 s of test recordings | 22/88 | 5/88 | 66 | 83 |

The full-length experiment ran before the two-minute checks. The first 120 seconds of recording 074 exposed a false match 21,582 seconds early with a score of 0.967802. Two coincident jumps dominated the correlation in one half. We added the [robust check](enf.md) and replayed the complete experiment. The new rule withheld that result and one correct full-length hit, reducing the latter count from 48 to 47. The remaining 47 included every full-length hit from the default tracker. **The first-120-second comparison is now a regression test.** The final 120 seconds were checked after fixing the rule. These windows share sources and recording conditions with earlier tests.

No retained match fell outside five seconds in the replay. Both trackers rejected the alternate-day controls and the ten original H0 recordings without captured grid signal. This sample cannot establish a general false-match rate. Five test pairs had uncertain power-reference alignment. Both trackers abstained on them in all three conditions. The denominators include those five.

### What was compared

1. Demodulate the daily and short 400 Hz mains waveforms at 50 Hz using 100 ms blocks. Convert phase changes into one frequency estimate per second. The search uses the resulting daily trace.
2. Establish the expected offset independently of microphone audio by correlating the short and daily **frequency** traces. Clip them to 50 ± 0.08 Hz for this alignment step only to limit phase discontinuities. A reference needs at least 0.90 correlation and a 0.05 margin over offsets more than 60 seconds away. The earlier idea of matching raw phase gave inconsistent offsets on several development pairs and was abandoned before microphone evaluation on the test split.
3. Run each audio estimator against the full corresponding day with default acceptance checks. A retained hit counts as correct within five seconds of the reference lag, adjusted for the excerpt start. Alternate-day checks search the exported trace against the next sorted daily reference, wrapping at the end. Withheld extractions stay withheld. Each original H0 negative uses one of the first ten daily references.
4. No external calibration profile is used. This test does not measure silent video, a 60 Hz grid, an archive of many months, recording authenticity, or a comparison against another package.

## Reproduce

Use a local copy of the pinned dataset. The benchmark reads WAVs and emits numeric observations. No recordings are redistributed with Traceclock.

```sh
python benchmarks/whu.py ENF-WHU-Dataset --split development > development.json
python benchmarks/whu.py ENF-WHU-Dataset --split test > full.json
python benchmarks/whu.py ENF-WHU-Dataset --split test --first120 > first.json
python benchmarks/whu.py ENF-WHU-Dataset --split test --last120 > last.json
```

The [benchmark](../benchmarks/whu.py) writes progress to standard error. Inspect per-recording errors, withholding, reference alignment and wrong-day outcomes in the [development](../benchmarks/results/v0.4/whu-development.json), [full](../benchmarks/results/v0.4/whu-test.json), [first](../benchmarks/results/v0.4/whu-first120.json) and [last](../benchmarks/results/v0.4/whu-last120.json) results.
